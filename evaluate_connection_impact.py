import argparse
import json
import pathlib

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from msd_dataset import MSDFloorplanGraphDataset, build_structural_features
from utils import classification_metrics
from visualize_inference import load_model


def data_to_graph(data):
    graph = nx.Graph()
    graph.add_nodes_from(range(data.num_nodes))
    edges = data.edge_index.cpu().t().tolist()
    graph.add_edges_from((int(u), int(v)) for u, v in edges if u != v)
    return graph


def graph_to_edge_index(graph):
    edges = []
    for u, v in graph.edges():
        edges.extend([(u, v), (v, u)])
    if not edges:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def altered_graph(graph, condition, rng):
    if condition == "original":
        return graph.copy()
    if condition == "no_edges":
        return nx.empty_graph(graph.number_of_nodes())
    if condition == "random_same_edge_count":
        return nx.gnm_random_graph(
            graph.number_of_nodes(), graph.number_of_edges(), seed=int(rng.integers(2**31))
        )
    if condition.startswith("drop_"):
        drop_fraction = float(condition.split("_", 1)[1])
        altered = graph.copy()
        edges = list(altered.edges())
        drop_count = int(round(len(edges) * drop_fraction))
        if drop_count:
            selected = rng.choice(len(edges), size=drop_count, replace=False)
            altered.remove_edges_from([edges[index] for index in selected])
        return altered
    raise ValueError(f"Unsupported condition: {condition}")


def rebuild_data(data, graph, base_feature_dim, semantic_feature_dim):
    structural = build_structural_features(graph)
    if base_feature_dim != structural.shape[1]:
        raise ValueError("Connection-impact evaluation currently requires structural features.")
    if semantic_feature_dim:
        semantic = torch.zeros((graph.number_of_nodes(), semantic_feature_dim), dtype=torch.float)
        x = torch.cat([structural, semantic], dim=1)
    else:
        x = structural
    rebuilt = Data(x=x, edge_index=graph_to_edge_index(graph), y=data.y.clone())
    rebuilt.parent_graph_id = data.parent_graph_id.clone()
    rebuilt.component_id = data.component_id.clone()
    return rebuilt


def evaluate_condition(
    source_data,
    model,
    condition,
    seed,
    batch_size,
    num_classes,
    base_feature_dim,
    semantic_feature_dim,
):
    rng = np.random.default_rng(seed)
    altered_data = []
    for data in source_data:
        graph = altered_graph(data_to_graph(data), condition, rng)
        altered_data.append(
            rebuild_data(data, graph, base_feature_dim, semantic_feature_dim)
        )
    loader = DataLoader(altered_data, batch_size=batch_size, shuffle=False)
    return classification_metrics(model, loader, num_classes)


def save_plot(report, path):
    labels = [
        "Original",
        "Drop 25%",
        "Drop 50%",
        "Drop 75%",
        "No edges",
        "Random edges\n(same count)",
    ]
    condition_names = [
        "original",
        "drop_0.25",
        "drop_0.5",
        "drop_0.75",
        "no_edges",
        "random_same_edge_count",
    ]
    node_accuracy = [
        report["conditions"][condition]["node_accuracy"] for condition in condition_names
    ]
    macro_f1 = [
        report["conditions"][condition]["macro_f1"] for condition in condition_names
    ]
    positions = np.arange(len(labels))
    width = 0.38
    fig, axis = plt.subplots(figsize=(11, 5.5))
    axis.bar(positions - width / 2, node_accuracy, width, label="Node accuracy")
    axis.bar(positions + width / 2, macro_f1, width, label="Macro-F1")
    axis.set_xticks(positions, labels)
    axis.set_ylim(0.0, 0.65)
    axis.set_ylabel("Score")
    axis.set_title("Effect of connection degradation on GraphSAGE classification")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    fig.tight_layout()
    output_path = pathlib.Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Measure how graph-connection degradation changes GraphSAGE accuracy."
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--graph-in-dir", required=True)
    parser.add_argument("--graph-out-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-plot")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(args.model_path, device)
    if checkpoint.get("feature_mode", "structural") != "structural":
        raise ValueError("Connection-impact evaluation requires a structural-feature checkpoint.")
    dataset = MSDFloorplanGraphDataset(
        graph_in_dir=args.graph_in_dir,
        graph_out_dir=args.graph_out_dir,
        keep_non_rooms=checkpoint.get("keep_non_rooms", False),
        feature_mode="structural",
        semantic_features=checkpoint.get("semantic_features", "none"),
        use_output_semantics=False,
        split_components=checkpoint.get("split_components", False),
    )
    source_data = [dataset[index] for index in range(len(dataset))]
    conditions = ["original", "drop_0.25", "drop_0.5", "drop_0.75", "no_edges", "random_same_edge_count"]
    report = {"seed": args.seed, "graphs": len(source_data), "conditions": {}}
    for condition in conditions:
        metrics = evaluate_condition(
            source_data,
            model,
            condition,
            args.seed,
            args.batch_size,
            checkpoint["out_channels"],
            checkpoint.get("base_feature_dim", 6),
            checkpoint.get("semantic_feature_dim", 0),
        )
        report["conditions"][condition] = {
            key: metrics[key]
            for key in ("node_accuracy", "mean_graph_accuracy", "macro_f1")
        }
        print(
            f"{condition}: node_accuracy={metrics['node_accuracy']:.6f}, "
            f"mean_graph_accuracy={metrics['mean_graph_accuracy']:.6f}, "
            f"macro_f1={metrics['macro_f1']:.6f}"
        )

    baseline = report["conditions"]["original"]
    for condition, metrics in report["conditions"].items():
        metrics["node_accuracy_change"] = metrics["node_accuracy"] - baseline["node_accuracy"]
        metrics["macro_f1_change"] = metrics["macro_f1"] - baseline["macro_f1"]

    output_path = pathlib.Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved connection-impact report to {output_path}")
    if args.output_plot:
        save_plot(report, args.output_plot)
        print(f"Saved connection-impact plot to {args.output_plot}")


if __name__ == "__main__":
    main()
