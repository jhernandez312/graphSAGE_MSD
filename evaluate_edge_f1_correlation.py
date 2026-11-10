import argparse
import json
import pathlib
import sys

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from scipy.optimize import quadratic_assignment
from scipy.stats import pearsonr, spearmanr
from torch_geometric.loader import DataLoader

from evaluate_connection_impact import altered_graph, data_to_graph, rebuild_data
from msd_dataset import MSDFloorplanGraphDataset
from visualize_inference import load_model


GRAPH_RNN_DIR = pathlib.Path(__file__).parent / "ablation_GraphRNN" / "graph-rnn"
sys.path.insert(0, str(GRAPH_RNN_DIR))
import generate as graph_rnn_generate  # noqa: E402


def edge_scores(reference_adjacency, generated_adjacency):
    reference_edges = np.triu(reference_adjacency.astype(bool), 1)
    generated_edges = np.triu(generated_adjacency.astype(bool), 1)
    true_positive = int(np.logical_and(reference_edges, generated_edges).sum())
    false_positive = int(np.logical_and(~reference_edges, generated_edges).sum())
    false_negative = int(np.logical_and(reference_edges, ~generated_edges).sum())
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = true_positive + false_positive + false_negative
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "normalized_edit_distance": (false_positive + false_negative) / union if union else 0.0,
    }


def best_aligned_edge_scores(reference_graph, generated_graph, restarts, seed):
    reference = nx.to_numpy_array(reference_graph, dtype=np.float64)
    generated_raw = nx.to_numpy_array(generated_graph, dtype=np.float64)
    generated = np.zeros_like(reference)
    retained = min(reference.shape[0], generated_raw.shape[0])
    generated[:retained, :retained] = generated_raw[:retained, :retained]

    best = None
    for restart in range(max(restarts, 1)):
        options = {"maximize": True, "rng": seed + restart}
        if restart > 0:
            options["P0"] = "randomized"
        result = quadratic_assignment(reference, generated, method="faq", options=options)
        permutations = [result.col_ind, np.argsort(result.col_ind)]
        for permutation in permutations:
            aligned = generated[np.ix_(permutation, permutation)]
            scores = edge_scores(reference, aligned)
            if best is None or scores["f1"] > best["f1"]:
                best = scores | {"permutation": permutation.tolist()}
    best["generated_nodes_before_padding"] = generated_graph.number_of_nodes()
    return best


@torch.no_grad()
def graph_accuracies(model, data_list, batch_size, device):
    loader = DataLoader(data_list, batch_size=batch_size, shuffle=False)
    values = []
    model.eval()
    for batch in loader:
        batch = batch.to(device)
        prediction = model(batch.x, batch.edge_index).argmax(dim=1)
        for graph_index in range(batch.num_graphs):
            mask = batch.batch == graph_index
            values.append((prediction[mask] == batch.y[mask]).float().mean().item())
    return values


def correlation(x, y):
    pearson = pearsonr(x, y)
    spearman = spearmanr(x, y)
    return {
        "count": len(x),
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
    }


def direct_edge_f1(reference_graph, altered):
    return edge_scores(
        nx.to_numpy_array(reference_graph, nodelist=range(reference_graph.number_of_nodes())),
        nx.to_numpy_array(altered, nodelist=range(reference_graph.number_of_nodes())),
    )["f1"]


def save_plot(report, path):
    graph_rnn = report["graph_rnn_best_aligned"]["per_graph"]
    controlled = report["controlled_edge_degradation"]["per_graph"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    x = np.array([item["edge_f1"] for item in graph_rnn])
    y = np.array([item["room_accuracy"] for item in graph_rnn])
    axes[0].scatter(x, y, alpha=0.35, s=18)
    if np.ptp(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        line_x = np.linspace(x.min(), x.max(), 100)
        axes[0].plot(line_x, slope * line_x + intercept, color="tab:red")
    axes[0].set_title("Best-aligned GraphRNN edges")
    axes[0].set_xlabel("Best-aligned edge F1")
    axes[0].set_ylabel("GraphSAGE room accuracy")
    axes[0].grid(alpha=0.25)

    condition_colors = {
        "original": "tab:blue",
        "drop_0.25": "tab:green",
        "drop_0.5": "tab:orange",
        "drop_0.75": "tab:red",
        "no_edges": "black",
        "random_same_edge_count": "tab:purple",
    }
    for condition, color in condition_colors.items():
        points = [item for item in controlled if item["condition"] == condition]
        axes[1].scatter(
            [item["edge_f1"] for item in points],
            [item["room_accuracy"] for item in points],
            alpha=0.2,
            s=12,
            label=condition,
            color=color,
        )
    axes[1].set_title("Controlled degradation with fixed node identity")
    axes[1].set_xlabel("Direct edge F1")
    axes[1].set_ylabel("GraphSAGE room accuracy")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    output_path = pathlib.Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Correlate edge F1 with GraphSAGE room-label accuracy."
    )
    parser.add_argument("--graphsage-model", required=True)
    parser.add_argument("--graphrnn-checkpoint", required=True)
    parser.add_argument("--graph-in-dir", required=True)
    parser.add_argument("--graph-out-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--alignment-restarts", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-plot")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(args.graphsage_model, device)
    dataset = MSDFloorplanGraphDataset(
        graph_in_dir=args.graph_in_dir,
        graph_out_dir=args.graph_out_dir,
        keep_non_rooms=checkpoint.get("keep_non_rooms", False),
        feature_mode=checkpoint.get("feature_mode", "structural"),
        semantic_features=checkpoint.get("semantic_features", "none"),
        use_output_semantics=False,
        split_components=checkpoint.get("split_components", False),
    )
    source_data = [dataset[index] for index in range(len(dataset))]
    baseline_accuracy = graph_accuracies(model, source_data, args.batch_size, device)
    graph_rnn_models = graph_rnn_generate.load_model_from_config(args.graphrnn_checkpoint)

    graph_rnn_records = []
    reference_graphs = []
    for index, graph_id in enumerate(dataset.sample_graph_ids):
        reference = data_to_graph(source_data[index])
        reference_graphs.append(reference)
        adjacency = graph_rnn_generate.generate(reference.number_of_nodes(), *graph_rnn_models)
        generated = nx.from_numpy_array(adjacency)
        scores = best_aligned_edge_scores(
            reference, generated, args.alignment_restarts, args.seed + index * 17
        )
        graph_rnn_records.append(
            {
                "graph_id": int(graph_id),
                "component_id": int(source_data[index].component_id.item()),
                "nodes": reference.number_of_nodes(),
                "reference_edges": reference.number_of_edges(),
                "generated_edges": generated.number_of_edges(),
                "edge_precision": scores["precision"],
                "edge_recall": scores["recall"],
                "edge_f1": scores["f1"],
                "normalized_edit_distance": scores["normalized_edit_distance"],
                "room_accuracy": baseline_accuracy[index],
            }
        )
        if (index + 1) % 100 == 0 or index + 1 == len(dataset):
            print(f"Aligned {index + 1}/{len(dataset)} GraphRNN graphs")

    graph_rnn_correlation = correlation(
        [item["edge_f1"] for item in graph_rnn_records],
        [item["room_accuracy"] for item in graph_rnn_records],
    )

    conditions = [
        "original",
        "drop_0.25",
        "drop_0.5",
        "drop_0.75",
        "no_edges",
        "random_same_edge_count",
    ]
    controlled_records = []
    for condition_index, condition in enumerate(conditions):
        rng = np.random.default_rng(args.seed + condition_index * 1009)
        altered_data = []
        altered_graphs = []
        for data, reference in zip(source_data, reference_graphs):
            altered = altered_graph(data_to_graph(data), condition, rng)
            altered_graphs.append(altered)
            altered_data.append(
                rebuild_data(
                    data,
                    altered,
                    checkpoint.get("base_feature_dim", 6),
                    checkpoint.get("semantic_feature_dim", 0),
                )
            )
        accuracies = graph_accuracies(model, altered_data, args.batch_size, device)
        for graph_id, reference, altered, room_accuracy in zip(
            dataset.sample_graph_ids, reference_graphs, altered_graphs, accuracies
        ):
            controlled_records.append(
                {
                    "graph_id": int(graph_id),
                    "condition": condition,
                    "edge_f1": direct_edge_f1(reference, altered),
                    "room_accuracy": room_accuracy,
                }
            )

    controlled_correlation = correlation(
        [item["edge_f1"] for item in controlled_records],
        [item["room_accuracy"] for item in controlled_records],
    )
    report = {
        "seed": args.seed,
        "graphs": len(dataset),
        "graph_rnn_best_aligned": {
            "interpretation": "Optimistic structural similarity after reference-assisted node alignment.",
            "mean_edge_precision": float(np.mean([item["edge_precision"] for item in graph_rnn_records])),
            "mean_edge_recall": float(np.mean([item["edge_recall"] for item in graph_rnn_records])),
            "mean_edge_f1": float(np.mean([item["edge_f1"] for item in graph_rnn_records])),
            "mean_normalized_edit_distance": float(
                np.mean([item["normalized_edit_distance"] for item in graph_rnn_records])
            ),
            "correlation_with_room_accuracy": graph_rnn_correlation,
            "per_graph": graph_rnn_records,
        },
        "controlled_edge_degradation": {
            "interpretation": "Direct same-node edge F1; supports connection sensitivity, not GraphRNN reconstruction accuracy.",
            "correlation_with_room_accuracy": controlled_correlation,
            "per_graph": controlled_records,
        },
    }

    output_path = pathlib.Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.output_plot:
        save_plot(report, args.output_plot)

    print(
        f"Mean best-aligned GraphRNN edge F1: "
        f"{report['graph_rnn_best_aligned']['mean_edge_f1']:.6f}"
    )
    print(
        "GraphRNN edge-F1/room-accuracy Pearson r: "
        f"{graph_rnn_correlation['pearson_r']:.6f} "
        f"(p={graph_rnn_correlation['pearson_p']:.6g})"
    )
    print(
        "Controlled edge-F1/room-accuracy Pearson r: "
        f"{controlled_correlation['pearson_r']:.6f} "
        f"(p={controlled_correlation['pearson_p']:.6g})"
    )
    print(f"Saved edge-F1 correlation report to {output_path}")


if __name__ == "__main__":
    main()
