"""End-to-end topology-to-room evaluation for GraphRNN followed by GraphSAGE.

GraphRNN is unconditioned and emits no node identities or geometry. Generated
nodes are therefore aligned to each reference using topology only. Results are
useful diagnostics, but optimistic and not reconstruction accuracy.
"""

import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import networkx as nx
import numpy as np
import torch
from scipy.optimize import quadratic_assignment
from scipy.spatial.distance import jensenshannon
from scipy.stats import pearsonr, spearmanr
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from evaluate_connection_impact import data_to_graph, graph_to_edge_index
from evaluate_edge_f1_correlation import edge_scores
from msd_dataset import MSDFloorplanGraphDataset, ROOM_NAMES, build_structural_features
from visualize_inference import load_model


GRAPH_RNN_DIR = pathlib.Path(__file__).parent / "ablation_GraphRNN" / "graph-rnn"
sys.path.insert(0, str(GRAPH_RNN_DIR))
import generate as graph_rnn_generate  # noqa: E402


def generated_data(graph, base_feature_dim, semantic_feature_dim):
    structural = build_structural_features(graph)
    if structural.shape[1] != base_feature_dim:
        raise ValueError("Generated-graph evaluation requires structural base features.")
    if semantic_feature_dim:
        semantic = torch.zeros((graph.number_of_nodes(), semantic_feature_dim), dtype=torch.float)
        features = torch.cat([structural, semantic], dim=1)
    else:
        features = structural
    return Data(x=features, edge_index=graph_to_edge_index(graph))


@torch.no_grad()
def predict_generated(model, data_list, batch_size, device):
    loader = DataLoader(data_list, batch_size=batch_size, shuffle=False)
    predictions = []
    model.eval()
    for batch in loader:
        batch = batch.to(device)
        output = model(batch.x, batch.edge_index)
        prediction = output.argmax(dim=1).cpu()
        for graph_index in range(batch.num_graphs):
            predictions.append(prediction[batch.batch.cpu() == graph_index].numpy())
    return predictions


def topology_alignment(reference_graph, generated_graph, restarts, seed):
    reference = nx.to_numpy_array(reference_graph, dtype=np.float64)
    generated_raw = nx.to_numpy_array(generated_graph, dtype=np.float64)
    generated = np.zeros_like(reference)
    retained = min(len(reference), len(generated_raw))
    generated[:retained, :retained] = generated_raw[:retained, :retained]
    best = None
    for restart in range(max(1, restarts)):
        options = {"maximize": True, "rng": seed + restart}
        if restart:
            options["P0"] = "randomized"
        result = quadratic_assignment(reference, generated, method="faq", options=options)
        for permutation in (result.col_ind, np.argsort(result.col_ind)):
            aligned = generated[np.ix_(permutation, permutation)]
            scores = edge_scores(reference, aligned)
            if best is None or scores["f1"] > best["scores"]["f1"]:
                best = {
                    "scores": scores,
                    "permutation": permutation.copy(),
                    "aligned_adjacency": aligned,
                    "generated_nodes": retained,
                }
    return best


def classification_summary(confusion, graph_accuracies):
    num_classes = confusion.shape[0]
    true_positive = np.diag(confusion[:, :num_classes]).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion[:, :num_classes].sum(axis=0).astype(np.float64)
    precision = np.divide(true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0)
    recall = np.divide(true_positive, support, out=np.zeros_like(true_positive), where=support > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=precision + recall > 0,
    )
    present = support > 0
    return {
        "node_accuracy": float(true_positive.sum() / support.sum()),
        "mean_floorplan_accuracy": float(np.mean(graph_accuracies)),
        "macro_precision": float(precision[present].mean()),
        "macro_recall": float(recall[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.astype(int).tolist(),
        "confusion_matrix_with_missing_column": confusion.tolist(),
    }


def safe_correlation(x, y):
    pearson = pearsonr(x, y)
    spearman = spearmanr(x, y)
    return {
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
    }


def joint_labeled_edge_scores(reference_adjacency, generated_adjacency, target, prediction):
    reference_edges = np.triu(reference_adjacency.astype(bool), 1)
    generated_edges = np.triu(generated_adjacency.astype(bool), 1)
    labels_correct = prediction == target
    endpoint_labels_correct = labels_correct[:, None] & labels_correct[None, :]
    correct = reference_edges & generated_edges & endpoint_labels_correct
    true_positive = int(correct.sum())
    generated_count = int(generated_edges.sum())
    reference_count = int(reference_edges.sum())
    precision = true_positive / generated_count if generated_count else 0.0
    recall = true_positive / reference_count if reference_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return true_positive, generated_count, reference_count, precision, recall, f1


def room_pair_histogram(adjacency, labels, num_classes):
    histogram = np.zeros((num_classes, num_classes), dtype=np.float64)
    for u, v in zip(*np.where(np.triu(adjacency.astype(bool), 1))):
        if labels[u] < 0 or labels[v] < 0:
            continue
        first, second = sorted((int(labels[u]), int(labels[v])))
        histogram[first, second] += 1
    flattened = histogram[np.triu_indices(num_classes)]
    return flattened


def save_overview(report, path, reference_metrics):
    names = ROOM_NAMES[: report["num_classes"]]
    generated = report["topology_aligned_room_classification"]
    confusion = np.array(generated["confusion_matrix_with_missing_column"])
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    positions = np.arange(len(names))
    width = 0.38
    axes[0, 0].bar(positions - width / 2, reference_metrics["f1"], width, label="Reference graph")
    axes[0, 0].bar(positions + width / 2, generated["f1"], width, label="Generated graph")
    axes[0, 0].set_xticks(positions, names, rotation=40, ha="right")
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set_ylabel("F1")
    axes[0, 0].set_title("Room classification by class")
    axes[0, 0].legend()

    image = axes[0, 1].imshow(confusion, cmap="Blues", aspect="auto")
    axes[0, 1].set_xticks(range(len(names) + 1), names + ["Missing"], rotation=40, ha="right")
    axes[0, 1].set_yticks(range(len(names)), names)
    axes[0, 1].set_xlabel("Predicted after topology alignment")
    axes[0, 1].set_ylabel("True room")
    axes[0, 1].set_title("Generated-graph confusion matrix")
    fig.colorbar(image, ax=axes[0, 1], fraction=0.046, pad=0.04)

    per_graph = report["per_graph"]
    edge_f1 = np.array([item["edge_f1"] for item in per_graph])
    room_accuracy = np.array([item["room_accuracy"] for item in per_graph])
    axes[1, 0].scatter(edge_f1, room_accuracy, s=15, alpha=0.3)
    if np.ptp(edge_f1) > 0:
        slope, intercept = np.polyfit(edge_f1, room_accuracy, 1)
        line = np.linspace(edge_f1.min(), edge_f1.max(), 100)
        axes[1, 0].plot(line, slope * line + intercept, color="tab:red")
    axes[1, 0].set_xlabel("Best-aligned edge F1")
    axes[1, 0].set_ylabel("Generated-graph room accuracy")
    axes[1, 0].set_title(
        "End-to-end relationship "
        f"(r={report['edge_f1_room_accuracy_correlation']['pearson_r']:.3f})"
    )

    count_mae = report["room_count_evaluation"]["per_class_mae"]
    axes[1, 1].bar(positions, count_mae)
    axes[1, 1].set_xticks(positions, names, rotation=40, ha="right")
    axes[1, 1].set_ylabel("Rooms per floorplan (MAE)")
    axes[1, 1].set_title("Room-count error by class")
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    fig.suptitle("GraphRNN → GraphSAGE end-to-end evaluation", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output = pathlib.Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_examples(records, path, seed):
    ordered = sorted(records, key=lambda item: item["edge_f1"])
    selected = [ordered[0], ordered[len(ordered) // 2], ordered[-1]]
    titles = ["Lowest edge F1", "Median edge F1", "Highest edge F1"]
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(3, 2, figsize=(13, 17))
    for row, (record, label) in enumerate(zip(selected, titles)):
        reference = nx.from_numpy_array(np.array(record["reference_adjacency"]))
        generated = nx.from_numpy_array(np.array(record["aligned_generated_adjacency"]))
        position = nx.spring_layout(reference, seed=seed)
        target = np.array(record["target"])
        prediction = np.array(record["aligned_prediction"])
        nx.draw_networkx(
            reference,
            pos=position,
            ax=axes[row, 0],
            node_color=[colors[int(value) % len(colors)] for value in target],
            node_size=180,
            font_size=7,
        )
        existing = [node for node, value in enumerate(prediction) if value >= 0]
        missing = [node for node, value in enumerate(prediction) if value < 0]
        nx.draw_networkx_edges(generated, pos=position, ax=axes[row, 1], alpha=0.65)
        nx.draw_networkx_nodes(
            generated,
            pos=position,
            nodelist=existing,
            ax=axes[row, 1],
            node_color=[colors[int(prediction[node]) % len(colors)] for node in existing],
            node_size=180,
        )
        if missing:
            nx.draw_networkx_nodes(
                generated,
                pos=position,
                nodelist=missing,
                ax=axes[row, 1],
                node_color="lightgray",
                node_shape="x",
                node_size=180,
            )
        nx.draw_networkx_labels(generated, pos=position, ax=axes[row, 1], font_size=7)
        axes[row, 0].set_title(f"{label}: reference #{record['graph_id']}")
        axes[row, 1].set_title(
            f"Aligned generation: edge F1={record['edge_f1']:.2f}, "
            f"room accuracy={record['room_accuracy']:.2f}"
        )
        axes[row, 0].axis("off")
        axes[row, 1].axis("off")
    legend = [
        Patch(facecolor=colors[index % len(colors)], label=ROOM_NAMES[index])
        for index in range(9)
    ]
    legend.append(Patch(facecolor="lightgray", label="Missing generated node"))
    fig.legend(handles=legend, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Reference and topology-aligned generated examples", fontsize=16)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    output = pathlib.Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate GraphRNN → GraphSAGE end to end.")
    parser.add_argument("--graphsage-model", required=True)
    parser.add_argument("--graphrnn-checkpoint", required=True)
    parser.add_argument("--graph-in-dir", required=True)
    parser.add_argument("--graph-out-dir", required=True)
    parser.add_argument("--reference-metrics", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--alignment-restarts", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-plot")
    parser.add_argument("--output-examples")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(args.graphsage_model, device)
    if checkpoint.get("feature_mode", "structural") != "structural":
        raise ValueError("End-to-end evaluation currently requires structural base features.")
    dataset = MSDFloorplanGraphDataset(
        graph_in_dir=args.graph_in_dir,
        graph_out_dir=args.graph_out_dir,
        keep_non_rooms=checkpoint.get("keep_non_rooms", False),
        feature_mode="structural",
        semantic_features=checkpoint.get("semantic_features", "none"),
        use_output_semantics=False,
        split_components=checkpoint.get("split_components", False),
    )
    reference_data = [dataset[index] for index in range(len(dataset))]
    reference_graphs = [data_to_graph(data) for data in reference_data]
    graph_rnn_models = graph_rnn_generate.load_model_from_config(args.graphrnn_checkpoint)

    generated_graphs = []
    generated_inputs = []
    for index, reference in enumerate(reference_graphs, start=1):
        adjacency = graph_rnn_generate.generate(reference.number_of_nodes(), *graph_rnn_models)
        graph = nx.from_numpy_array(adjacency)
        generated_graphs.append(graph)
        generated_inputs.append(
            generated_data(
                graph,
                checkpoint.get("base_feature_dim", 6),
                checkpoint.get("semantic_feature_dim", 0),
            )
        )
        if index % 100 == 0 or index == len(reference_graphs):
            print(f"Generated {index}/{len(reference_graphs)} graphs", flush=True)
    generated_predictions = predict_generated(model, generated_inputs, args.batch_size, device)

    num_classes = checkpoint["out_channels"]
    missing_class = num_classes
    confusion = np.zeros((num_classes, num_classes + 1), dtype=np.int64)
    graph_accuracies = []
    room_count_errors = []
    reference_room_counts = np.zeros(num_classes, dtype=np.int64)
    generated_room_counts = np.zeros(num_classes, dtype=np.int64)
    reference_pair_histogram = np.zeros(num_classes * (num_classes + 1) // 2)
    generated_pair_histogram = np.zeros_like(reference_pair_histogram)
    joint_totals = np.zeros(3, dtype=np.int64)
    records = []

    for index, (graph_id, reference, generated, prediction, data) in enumerate(
        zip(dataset.sample_graph_ids, reference_graphs, generated_graphs, generated_predictions, reference_data)
    ):
        alignment = topology_alignment(
            reference, generated, args.alignment_restarts, args.seed + index * 17
        )
        permutation = alignment["permutation"]
        padded_prediction = np.full(reference.number_of_nodes(), -1, dtype=np.int64)
        padded_prediction[: len(prediction)] = prediction
        aligned_prediction = padded_prediction[permutation]
        target = data.y.numpy()
        encoded_prediction = np.where(aligned_prediction >= 0, aligned_prediction, missing_class)
        np.add.at(confusion, (target, encoded_prediction), 1)
        room_accuracy = float(np.mean(aligned_prediction == target))
        graph_accuracies.append(room_accuracy)

        reference_counts = np.bincount(target, minlength=num_classes)
        generated_counts = np.bincount(prediction, minlength=num_classes)
        reference_room_counts += reference_counts
        generated_room_counts += generated_counts
        room_count_errors.append(np.abs(generated_counts - reference_counts))

        reference_adjacency = nx.to_numpy_array(reference, dtype=np.int8)
        aligned_adjacency = alignment["aligned_adjacency"].astype(np.int8)
        joint = joint_labeled_edge_scores(
            reference_adjacency, aligned_adjacency, target, aligned_prediction
        )
        joint_totals += np.array(joint[:3])
        reference_pair_histogram += room_pair_histogram(reference_adjacency, target, num_classes)
        generated_pair_histogram += room_pair_histogram(
            aligned_adjacency, aligned_prediction, num_classes
        )
        records.append(
            {
                "graph_id": int(graph_id),
                "component_id": int(data.component_id.item()),
                "reference_nodes": reference.number_of_nodes(),
                "generated_nodes": generated.number_of_nodes(),
                "edge_precision": alignment["scores"]["precision"],
                "edge_recall": alignment["scores"]["recall"],
                "edge_f1": alignment["scores"]["f1"],
                "room_accuracy": room_accuracy,
                "joint_labeled_edge_f1": joint[-1],
                "target": target.tolist(),
                "aligned_prediction": aligned_prediction.tolist(),
                "reference_adjacency": reference_adjacency.tolist(),
                "aligned_generated_adjacency": aligned_adjacency.tolist(),
            }
        )
        if (index + 1) % 100 == 0 or index + 1 == len(reference_graphs):
            print(f"Aligned and scored {index + 1}/{len(reference_graphs)} graphs", flush=True)

    classification = classification_summary(confusion, graph_accuracies)
    missing_nodes = int(confusion[:, missing_class].sum())
    classified_nodes = int(confusion[:, :num_classes].sum())
    correctly_classified_nodes = int(np.diag(confusion[:, :num_classes]).sum())
    count_errors = np.stack(room_count_errors)
    pair_js = float(
        jensenshannon(
            reference_pair_histogram / reference_pair_histogram.sum(),
            generated_pair_histogram / generated_pair_histogram.sum(),
            base=2.0,
        )
        ** 2
    )
    joint_tp, joint_generated, joint_reference = joint_totals.tolist()
    joint_precision = joint_tp / joint_generated if joint_generated else 0.0
    joint_recall = joint_tp / joint_reference if joint_reference else 0.0
    joint_f1 = (
        2 * joint_precision * joint_recall / (joint_precision + joint_recall)
        if joint_precision + joint_recall
        else 0.0
    )
    report = {
        "scope": "GraphRNN topology generation followed by GraphSAGE room classification.",
        "critical_limitations": [
            "GraphRNN is unconditioned, so it does not reconstruct the paired reference floorplan.",
            "Generated nodes have no identities; topology-only reference-assisted matching is optimistic.",
            "GraphRNN generates no polygon geometry, so geometric similarity cannot be scored.",
            "Generated graphs have zero-filled shape features; GraphSAGE uses topology-derived features only.",
        ],
        "graphs": len(records),
        "num_classes": num_classes,
        "room_names": ROOM_NAMES[:num_classes],
        "topology_aligned_room_classification": classification,
        "node_generation": {
            "reference_nodes": int(confusion.sum()),
            "generated_nodes": classified_nodes,
            "missing_nodes": missing_nodes,
            "missing_node_fraction": float(missing_nodes / confusion.sum()),
            "exact_node_count_graph_fraction": float(
                np.mean([item["reference_nodes"] == item["generated_nodes"] for item in records])
            ),
            "room_accuracy_among_generated_nodes_only": float(
                correctly_classified_nodes / classified_nodes
            ),
        },
        "room_count_evaluation": {
            "mean_absolute_error_per_class_per_floorplan": float(count_errors.mean()),
            "per_class_mae": count_errors.mean(axis=0).tolist(),
            "reference_total_counts": reference_room_counts.tolist(),
            "generated_total_counts": generated_room_counts.tolist(),
            "aggregate_room_distribution_js_divergence_bits": float(
                jensenshannon(
                    reference_room_counts / reference_room_counts.sum(),
                    generated_room_counts / generated_room_counts.sum(),
                    base=2.0,
                )
                ** 2
            ),
        },
        "joint_room_and_connection_evaluation": {
            "definition": (
                "An edge is correct only when the aligned reference edge exists and both endpoint "
                "room labels are correct."
            ),
            "precision": joint_precision,
            "recall": joint_recall,
            "f1": joint_f1,
            "room_pair_distribution_js_divergence_bits": pair_js,
        },
        "edge_f1_room_accuracy_correlation": safe_correlation(
            [item["edge_f1"] for item in records],
            [item["room_accuracy"] for item in records],
        ),
        "exact_reconstruction": {
            "exact_topology_graphs": int(
                sum(np.array_equal(item["reference_adjacency"], item["aligned_generated_adjacency"]) for item in records)
            ),
            "exact_labeled_topology_graphs": int(
                sum(
                    np.array_equal(item["reference_adjacency"], item["aligned_generated_adjacency"])
                    and item["target"] == item["aligned_prediction"]
                    for item in records
                )
            ),
        },
        "geometry_evaluation": {
            "available": False,
            "reason": "The current GraphRNN checkpoint emits adjacency only and no room polygons.",
        },
        "per_graph": [
            {
                key: value
                for key, value in item.items()
                if key
                not in {
                    "target",
                    "aligned_prediction",
                    "reference_adjacency",
                    "aligned_generated_adjacency",
                }
            }
            for item in records
        ],
    }

    output = pathlib.Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    reference_metrics = json.loads(pathlib.Path(args.reference_metrics).read_text())
    if args.output_plot:
        save_overview(report, args.output_plot, reference_metrics)
    if args.output_examples:
        save_examples(records, args.output_examples, args.seed)
    print(f"Generated-graph room accuracy: {classification['node_accuracy']:.6f}")
    print(f"Generated-graph macro F1: {classification['macro_f1']:.6f}")
    print(f"Joint labeled-edge F1: {joint_f1:.6f}")
    print(
        "Edge-F1/generated-room-accuracy Pearson r: "
        f"{report['edge_f1_room_accuracy_correlation']['pearson_r']:.6f}"
    )
    print(f"Saved end-to-end report to {output}")


if __name__ == "__main__":
    main()
