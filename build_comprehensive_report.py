"""Build a consolidated report from the independently reproducible evaluations."""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def percent(value):
    return f"{100 * value:.2f}%"


def save_summary_plot(reference, topology, impact, correlation, end_to_end, path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    score_labels = ["Reference\nroom accuracy", "Generated\nroom accuracy", "Aligned\nedge F1", "Joint labeled-\nedge F1"]
    score_values = [
        reference["node_accuracy"],
        end_to_end["topology_aligned_room_classification"]["node_accuracy"],
        topology["paired_reference_assisted_diagnostics"]["mean_best_aligned_edge_f1"],
        end_to_end["joint_room_and_connection_evaluation"]["f1"],
    ]
    bars = axes[0, 0].bar(np.arange(4), score_values)
    axes[0, 0].set_xticks(np.arange(4), score_labels)
    axes[0, 0].set_ylim(0, 0.85)
    axes[0, 0].set_ylabel("Score")
    axes[0, 0].set_title("Pipeline evaluation scores")
    axes[0, 0].bar_label(bars, fmt="%.3f")

    divergence_names = ["Degree", "Clustering", "Shortest path", "Spectrum"]
    divergence_keys = ["degree", "clustering", "shortest_path", "normalized_laplacian_spectrum"]
    divergences = [
        topology["pooled_distribution_divergences"][key]["jensen_shannon_divergence_bits"]
        for key in divergence_keys
    ]
    bars = axes[0, 1].bar(np.arange(4), divergences)
    axes[0, 1].set_xticks(np.arange(4), divergence_names, rotation=25, ha="right")
    axes[0, 1].set_ylabel("JS divergence (bits; lower is better)")
    axes[0, 1].set_title("GraphRNN topology distributions")
    axes[0, 1].bar_label(bars, fmt="%.3f")

    condition_keys = ["original", "drop_0.25", "drop_0.5", "drop_0.75", "no_edges", "random_same_edge_count"]
    condition_labels = ["Original", "Drop 25%", "Drop 50%", "Drop 75%", "No edges", "Random"]
    accuracy = [impact["conditions"][key]["node_accuracy"] for key in condition_keys]
    macro_f1 = [impact["conditions"][key]["macro_f1"] for key in condition_keys]
    positions = np.arange(len(condition_keys))
    axes[1, 0].plot(positions, accuracy, marker="o", label="Accuracy")
    axes[1, 0].plot(positions, macro_f1, marker="s", label="Macro-F1")
    axes[1, 0].set_xticks(positions, condition_labels, rotation=25, ha="right")
    axes[1, 0].set_ylim(0, 0.65)
    axes[1, 0].set_ylabel("Score")
    axes[1, 0].set_title("GraphSAGE sensitivity to connection damage")
    axes[1, 0].legend()

    correlation_labels = ["Indirect\nreference graph", "Controlled\nedge damage", "End-to-end\ngenerated graph"]
    correlation_values = [
        correlation["graph_rnn_best_aligned"]["correlation_with_room_accuracy"]["pearson_r"],
        correlation["controlled_edge_degradation"]["correlation_with_room_accuracy"]["pearson_r"],
        end_to_end["edge_f1_room_accuracy_correlation"]["pearson_r"],
    ]
    bars = axes[1, 1].bar(np.arange(3), correlation_values)
    axes[1, 1].set_xticks(np.arange(3), correlation_labels)
    axes[1, 1].set_ylim(0, 0.9)
    axes[1, 1].set_ylabel("Pearson correlation")
    axes[1, 1].set_title("Edge quality versus room accuracy")
    axes[1, 1].bar_label(bars, fmt="%.3f")

    for axis in axes.flat:
        axis.grid(alpha=0.2)
    fig.suptitle("Floorplan generation evaluation summary", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output = pathlib.Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_markdown(reference, topology, impact, correlation, end_to_end):
    classification = end_to_end["topology_aligned_room_classification"]
    nodes = end_to_end["node_generation"]
    room_counts = end_to_end["room_count_evaluation"]
    joint = end_to_end["joint_room_and_connection_evaluation"]
    paired = topology["paired_reference_assisted_diagnostics"]
    connectivity = topology["connectivity"]
    diversity = topology["diversity_and_novelty"]
    pooled = topology["pooled_distribution_divergences"]
    end_correlation = end_to_end["edge_f1_room_accuracy_correlation"]
    lines = [
        "# Comprehensive floorplan-generation evaluation",
        "",
        "## Scope and validity",
        "",
        "The evaluation covers GraphRNN topology generation, GraphSAGE room labeling, their end-to-end interaction, and the current geometry capability. GraphRNN is unconditioned: it samples a plausible graph rather than reconstructing a particular input. Generated nodes have no identities, so paired results use reference-assisted topology alignment and are optimistic. GraphRNN emits no polygons, so geometric similarity cannot yet be scored.",
        "",
        "## Main result",
        "",
        f"GraphSAGE reaches **{percent(reference['node_accuracy'])}** room accuracy on reference topology but only **{percent(classification['node_accuracy'])}** after GraphRNN generation and topology-only node alignment. Macro-F1 falls from **{percent(reference['macro_f1'])}** to **{percent(classification['macro_f1'])}**. The strict joint labeled-edge F1 is **{percent(joint['f1'])}**.",
        "",
        "| Evaluation | Result | Meaning |",
        "|---|---:|---|",
        f"| Reference-graph room accuracy | {percent(reference['node_accuracy'])} | GraphSAGE classification ceiling in this test setup |",
        f"| Generated-graph room accuracy | {percent(classification['node_accuracy'])} | End-to-end topology-aligned diagnostic |",
        f"| Generated-graph macro-F1 | {percent(classification['macro_f1'])} | Equal weighting across room classes |",
        f"| Best-aligned edge F1 | {percent(paired['mean_best_aligned_edge_f1'])} | Optimistic topology overlap |",
        f"| Joint labeled-edge F1 | {percent(joint['f1'])} | Correct edge and both endpoint room labels |",
        f"| Missing generated nodes | {percent(nodes['missing_node_fraction'])} | GraphRNN early termination/removal of isolates |",
        f"| Exact topology reconstructions | {end_to_end['exact_reconstruction']['exact_topology_graphs']} / {end_to_end['graphs']} | Exact adjacency after alignment |",
        "",
        "## 1. Node generation",
        "",
        f"The references contain {nodes['reference_nodes']:,} nodes and GraphRNN produced {nodes['generated_nodes']:,}, leaving {nodes['missing_nodes']:,} unmatched ({percent(nodes['missing_node_fraction'])}). Node counts match exactly for {percent(nodes['exact_node_count_graph_fraction'])} of floorplans. Paired node-count MAE is {paired['node_count_mae']:.3f}.",
        "",
        "## 2. Connections and topology",
        "",
        f"Best-aligned edge precision is {percent(paired['mean_best_aligned_edge_precision'])}, recall is {percent(paired['mean_best_aligned_edge_recall'])}, and F1 is {percent(paired['mean_best_aligned_edge_f1'])}. The mean normalized edit distance is {percent(paired['mean_best_aligned_normalized_edit_distance'])}. These are optimistic because alignment uses the reference adjacency.",
        "",
        f"Local statistics match relatively well: degree JS divergence is {pooled['degree']['jensen_shannon_divergence_bits']:.5f}, clustering is {pooled['clustering']['jensen_shannon_divergence_bits']:.5f}, and spectral divergence is {pooled['normalized_laplacian_spectrum']['jensen_shannon_divergence_bits']:.5f}. Global paths differ more: shortest-path divergence is {pooled['shortest_path']['jensen_shannon_divergence_bits']:.5f}.",
        "",
        f"The largest structural failure is connectivity: {percent(connectivity['generated_connected_fraction'])} of generated graphs are connected versus {percent(connectivity['reference_connected_fraction'])} of references.",
        "",
        "## 3. Room labels on generated graphs",
        "",
        f"After GraphSAGE labels the generated topology, overall aligned room accuracy is {percent(classification['node_accuracy'])}, mean floorplan accuracy is {percent(classification['mean_floorplan_accuracy'])}, and macro-F1 is {percent(classification['macro_f1'])}. Accuracy among nodes that GraphRNN actually produced is {percent(nodes['room_accuracy_among_generated_nodes_only'])}.",
        "",
        f"Mean room-count error is {room_counts['mean_absolute_error_per_class_per_floorplan']:.3f} rooms per class per floorplan, and aggregate room-distribution JS divergence is {room_counts['aggregate_room_distribution_js_divergence_bits']:.5f} bits.",
        "",
        "GraphSAGE predicts no Dining or Storeroom nodes on the generated graphs. Bedroom and Corridor are over-produced, while Livingroom and Kitchen are under-produced.",
        "",
        "## 4. Joint semantic connections",
        "",
        f"When an edge counts as correct only if the reference edge exists and both endpoint room labels are correct, precision is {percent(joint['precision'])}, recall is {percent(joint['recall'])}, and F1 is {percent(joint['f1'])}. Room-pair connection-distribution divergence is {joint['room_pair_distribution_js_divergence_bits']:.5f} bits.",
        "",
        "## 5. Does edge quality affect room accuracy?",
        "",
        f"In the actual generated-graph pipeline, edge F1 and room accuracy have Pearson r={end_correlation['pearson_r']:.3f} and Spearman rho={end_correlation['spearman_rho']:.3f}, a moderate positive relationship. In the controlled damage experiment, Pearson r={correlation['controlled_edge_degradation']['correlation_with_room_accuracy']['pearson_r']:.3f}, confirming that GraphSAGE strongly depends on correct edges when node identity is held fixed.",
        "",
        "| GraphSAGE input | Node accuracy | Macro-F1 |",
        "|---|---:|---:|",
    ]
    labels = {
        "original": "Original reference edges",
        "drop_0.25": "25% edges removed",
        "drop_0.5": "50% edges removed",
        "drop_0.75": "75% edges removed",
        "no_edges": "No edges",
        "random_same_edge_count": "Random edges, same count",
    }
    for key, label in labels.items():
        metrics = impact["conditions"][key]
        lines.append(f"| {label} | {percent(metrics['node_accuracy'])} | {percent(metrics['macro_f1'])} |")
    lines.extend(
        [
            "",
            "## 6. Diversity and exact reconstruction",
            "",
            f"WL-hash uniqueness is {percent(diversity['unique_generated_fraction'])}, and approximate novelty is {percent(diversity['novel_generated_fraction'])}. High novelty means the model is not simply copying training-style topologies; it does not mean the samples are correct. No evaluated graph exactly reconstructed its aligned reference topology, and none reconstructed both topology and room labels.",
            "",
            "## 7. Geometry",
            "",
            "Geometry evaluation is unavailable because this GraphRNN produces adjacency matrices only. Polygon IoU, area error, centroid distance, width error, and length error require a geometry-generating stage. A spring-layout drawing is only a visualization of topology and must not be treated as floorplan geometry.",
            "",
            "## Conclusion",
            "",
            "The current system generates diverse graphs with plausible local degree and clustering patterns, but it is not an accurate reconstruction system. Its strongest failures are global connectivity, room-type balance, semantic edge correctness, and the complete absence of generated geometry. The end-to-end room-label score is substantially lower than GraphSAGE's reference-topology score, and no exact reconstruction occurred.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--topology", required=True)
    parser.add_argument("--impact", required=True)
    parser.add_argument("--correlation", required=True)
    parser.add_argument("--end-to-end", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-markdown", required=True)
    parser.add_argument("--output-plot", required=True)
    args = parser.parse_args()

    def load(path):
        return json.loads(pathlib.Path(path).read_text())

    reference = load(args.reference)
    topology = load(args.topology)
    impact = load(args.impact)
    correlation = load(args.correlation)
    end_to_end = load(args.end_to_end)
    summary = {
        "reference_room_accuracy": reference["node_accuracy"],
        "reference_macro_f1": reference["macro_f1"],
        "generated_room_accuracy": end_to_end["topology_aligned_room_classification"]["node_accuracy"],
        "generated_macro_f1": end_to_end["topology_aligned_room_classification"]["macro_f1"],
        "best_aligned_edge_f1": topology["paired_reference_assisted_diagnostics"]["mean_best_aligned_edge_f1"],
        "joint_labeled_edge_f1": end_to_end["joint_room_and_connection_evaluation"]["f1"],
        "end_to_end_edge_accuracy_correlation": end_to_end["edge_f1_room_accuracy_correlation"],
        "geometry_available": end_to_end["geometry_evaluation"]["available"],
    }
    output_json = pathlib.Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2) + "\n")
    pathlib.Path(args.output_markdown).write_text(
        build_markdown(reference, topology, impact, correlation, end_to_end)
    )
    save_summary_plot(reference, topology, impact, correlation, end_to_end, args.output_plot)


if __name__ == "__main__":
    main()
