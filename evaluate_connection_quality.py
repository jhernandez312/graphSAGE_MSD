"""Comprehensive topology evaluation for the unconditioned GraphRNN generator.

There is no single target graph for an unconditioned generator, so distribution
metrics are primary. Reference-assisted node alignment is reported separately
as an explicitly optimistic diagnostic.
"""

import argparse
import json
import pathlib
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from scipy.optimize import quadratic_assignment
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance


GRAPH_RNN_DIR = pathlib.Path(__file__).parent / "ablation_GraphRNN" / "graph-rnn"
sys.path.insert(0, str(GRAPH_RNN_DIR))
import generate as graph_rnn_generate  # noqa: E402


def load_graphs(graph_dir, limit, seed, split_components=False):
    paths = sorted(pathlib.Path(graph_dir).glob("*.pickle"), key=lambda path: int(path.stem))
    if limit is not None and limit < len(paths):
        rng = np.random.default_rng(seed)
        indices = sorted(rng.choice(len(paths), size=limit, replace=False).tolist())
        paths = [paths[index] for index in indices]
    graphs = []
    graph_ids = []
    for path in paths:
        with path.open("rb") as stream:
            graph = nx.Graph(pickle.load(stream))
        graph.remove_edges_from(nx.selfloop_edges(graph))
        groups = (sorted(nx.connected_components(graph), key=lambda nodes: min(nodes))
                  if split_components else [set(graph.nodes)])
        for component_id, nodes in enumerate(groups):
            component = nx.convert_node_labels_to_integers(graph.subgraph(nodes).copy())
            component.graph.update(parent_graph_id=int(path.stem), component_id=component_id)
            graphs.append(component)
            graph_ids.append(int(path.stem))
    if not graphs:
        raise ValueError(f"No .pickle graphs found in {graph_dir}")
    return graph_ids, graphs


def largest_component_subgraph(graph):
    if graph.number_of_nodes() == 0:
        return graph.copy()
    nodes = max(nx.connected_components(graph), key=len)
    return graph.subgraph(nodes).copy()


def four_cycle_count(graph):
    """Count undirected 4-cycles (not necessarily induced)."""
    if graph.number_of_nodes() < 4:
        return 0.0
    adjacency = nx.to_numpy_array(graph, dtype=np.float64)
    trace_a4 = float(np.trace(adjacency @ adjacency @ adjacency @ adjacency))
    degree_pairs = sum(degree * (degree - 1) / 2 for _, degree in graph.degree())
    return float(max(0.0, round((trace_a4 - 2 * graph.number_of_edges() - 4 * degree_pairs) / 8)))


def normalized_laplacian_eigenvalues(graph):
    if graph.number_of_nodes() == 0:
        return np.array([], dtype=np.float64)
    adjacency = nx.to_numpy_array(graph, dtype=np.float64)
    degree = adjacency.sum(axis=1)
    inv_sqrt = np.zeros_like(degree)
    positive = degree > 0
    inv_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
    laplacian = np.eye(len(degree)) - inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
    laplacian[~positive, ~positive] = 0.0
    return np.linalg.eigvalsh(laplacian)


def graph_statistics(graph):
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()
    components = nx.number_connected_components(graph) if node_count else 0
    largest = largest_component_subgraph(graph)
    largest_nodes = largest.number_of_nodes()
    degrees = np.array([degree for _, degree in graph.degree()], dtype=np.float64)
    triangles = sum(nx.triangles(graph).values()) / 3 if node_count else 0.0
    eigenvalues = normalized_laplacian_eigenvalues(graph)
    spectral_gap = float(eigenvalues[1]) if len(eigenvalues) > 1 else 0.0
    assortativity = nx.degree_assortativity_coefficient(graph) if edge_count else np.nan
    return {
        "node_count": float(node_count),
        "edge_count": float(edge_count),
        "average_degree": float(degrees.mean()) if node_count else 0.0,
        "density": float(nx.density(graph)) if node_count > 1 else 0.0,
        "average_clustering": float(nx.average_clustering(graph)) if node_count else 0.0,
        "transitivity": float(nx.transitivity(graph)) if node_count else 0.0,
        "components": float(components),
        "largest_component_ratio": float(largest_nodes / node_count) if node_count else 0.0,
        "isolated_node_ratio": float(np.mean(degrees == 0)) if node_count else 0.0,
        "leaf_node_ratio": float(np.mean(degrees == 1)) if node_count else 0.0,
        "cycle_rank_per_node": float((edge_count - node_count + components) / node_count) if node_count else 0.0,
        "triangles_per_node": float(triangles / node_count) if node_count else 0.0,
        "four_cycles_per_node": float(four_cycle_count(graph) / node_count) if node_count else 0.0,
        "largest_component_average_path_length": (
            float(nx.average_shortest_path_length(largest)) if largest_nodes > 1 else 0.0
        ),
        "largest_component_diameter": float(nx.diameter(largest)) if largest_nodes > 1 else 0.0,
        "normalized_laplacian_spectral_gap": spectral_gap,
        "degree_assortativity": float(assortativity),
    }


def finite_values(stats, metric):
    return np.array([item[metric] for item in stats if np.isfinite(item[metric])], dtype=np.float64)


def bootstrap_mean_difference(reference, generated, seed, samples=2000):
    rng = np.random.default_rng(seed)
    reference_indices = rng.integers(0, len(reference), size=(samples, len(reference)))
    generated_indices = rng.integers(0, len(generated), size=(samples, len(generated)))
    means = (
        generated[generated_indices].mean(axis=1)
        - reference[reference_indices].mean(axis=1)
    )
    low, high = np.quantile(means, [0.025, 0.975])
    return [float(low), float(high)]


def scalar_distribution_summary(reference_stats, generated_stats, seed):
    summaries = {}
    for metric_index, metric in enumerate(reference_stats[0]):
        reference = finite_values(reference_stats, metric)
        generated = finite_values(generated_stats, metric)
        ks = ks_2samp(reference, generated)
        reference_scale = max(float(reference.std()), 1e-12)
        summaries[metric] = {
            "reference_mean": float(reference.mean()),
            "reference_std": float(reference.std()),
            "generated_mean": float(generated.mean()),
            "generated_std": float(generated.std()),
            "mean_difference_generated_minus_reference": float(generated.mean() - reference.mean()),
            "bootstrap_95pct_ci_for_mean_difference": bootstrap_mean_difference(
                reference, generated, seed + metric_index
            ),
            "wasserstein_distance": float(wasserstein_distance(reference, generated)),
            "wasserstein_over_reference_std": float(
                wasserstein_distance(reference, generated) / reference_scale
            ),
            "kolmogorov_smirnov_statistic": float(ks.statistic),
            "kolmogorov_smirnov_p": float(ks.pvalue),
            "reference_defined_fraction": float(len(reference) / len(reference_stats)),
            "generated_defined_fraction": float(len(generated) / len(generated_stats)),
        }
    return summaries


def normalized_histogram(values, bins):
    histogram, _ = np.histogram(values, bins=bins)
    histogram = histogram.astype(np.float64)
    if histogram.sum() == 0:
        histogram[0] = 1.0
    return histogram / histogram.sum()


def integer_histogram(values, maximum):
    histogram = np.bincount(np.asarray(values, dtype=np.int64), minlength=maximum + 1).astype(np.float64)
    return histogram / max(histogram.sum(), 1.0)


def pooled_distributions(graphs, limits):
    degrees = [degree for graph in graphs for _, degree in graph.degree()]
    clustering = [value for graph in graphs for value in nx.clustering(graph).values()]
    path_lengths = []
    eigenvalues = []
    for graph in graphs:
        for component in nx.connected_components(graph):
            subgraph = graph.subgraph(component)
            for source, lengths in nx.all_pairs_shortest_path_length(subgraph):
                path_lengths.extend(distance for target, distance in lengths.items() if source < target)
        eigenvalues.extend(normalized_laplacian_eigenvalues(graph).tolist())
    return {
        "degree": integer_histogram(degrees, limits["degree"]),
        "clustering": normalized_histogram(clustering, np.linspace(0.0, 1.0, 21)),
        "shortest_path": integer_histogram(path_lengths, limits["shortest_path"]),
        "normalized_laplacian_spectrum": normalized_histogram(
            eigenvalues, np.linspace(0.0, 2.0 + 1e-9, 21)
        ),
    }


def distribution_divergences(reference_graphs, generated_graphs):
    max_degree = max(
        (degree for graph in reference_graphs + generated_graphs for _, degree in graph.degree()),
        default=0,
    )
    max_path = 1
    for graph in reference_graphs + generated_graphs:
        for component in nx.connected_components(graph):
            subgraph = graph.subgraph(component)
            if subgraph.number_of_nodes() > 1:
                max_path = max(max_path, nx.diameter(subgraph))
    limits = {"degree": max(max_degree, 1), "shortest_path": max_path}
    reference = pooled_distributions(reference_graphs, limits)
    generated = pooled_distributions(generated_graphs, limits)
    result = {}
    for name in reference:
        result[name] = {
            "jensen_shannon_divergence_bits": float(
                jensenshannon(reference[name], generated[name], base=2.0) ** 2
            ),
            "reference_histogram": reference[name].tolist(),
            "generated_histogram": generated[name].tolist(),
        }
    return result


def per_graph_histograms(graphs, limits):
    features = {name: [] for name in ("degree", "clustering", "shortest_path", "spectrum")}
    for graph in graphs:
        degree = integer_histogram([value for _, value in graph.degree()], limits["degree"])
        clustering = normalized_histogram(
            list(nx.clustering(graph).values()), np.linspace(0.0, 1.0, 21)
        )
        paths = []
        for component in nx.connected_components(graph):
            subgraph = graph.subgraph(component)
            for source, lengths in nx.all_pairs_shortest_path_length(subgraph):
                paths.extend(distance for target, distance in lengths.items() if source < target)
        shortest_path = integer_histogram(paths, limits["shortest_path"])
        spectrum = normalized_histogram(
            normalized_laplacian_eigenvalues(graph), np.linspace(0.0, 2.0 + 1e-9, 21)
        )
        for name, values in (
            ("degree", degree),
            ("clustering", clustering),
            ("shortest_path", shortest_path),
            ("spectrum", spectrum),
        ):
            features[name].append(values)
    return {name: np.stack(values) for name, values in features.items()}


def squared_distances(first, second):
    distances = (
        np.sum(first * first, axis=1)[:, None]
        + np.sum(second * second, axis=1)[None, :]
        - 2.0 * first @ second.T
    )
    return np.maximum(distances, 0.0)


def rbf_mmd(reference, generated):
    """Biased RBF-kernel MMD squared with a data-driven median bandwidth."""
    combined = np.concatenate([reference, generated], axis=0)
    all_distances = squared_distances(combined, combined)
    positive = all_distances[all_distances > 1e-15]
    bandwidth_squared = float(np.median(positive)) if len(positive) else 1.0
    denominator = max(2.0 * bandwidth_squared, 1e-15)
    kernel_rr = np.exp(-squared_distances(reference, reference) / denominator)
    kernel_gg = np.exp(-squared_distances(generated, generated) / denominator)
    kernel_rg = np.exp(-squared_distances(reference, generated) / denominator)
    value = float(kernel_rr.mean() + kernel_gg.mean() - 2.0 * kernel_rg.mean())
    return {
        "mmd_squared": max(value, 0.0),
        "kernel": "RBF on per-graph normalized histograms",
        "bandwidth_squared_median_heuristic": bandwidth_squared,
    }


def graph_level_mmd(reference_graphs, generated_graphs):
    max_degree = max(
        (degree for graph in reference_graphs + generated_graphs for _, degree in graph.degree()),
        default=1,
    )
    max_path = 1
    for graph in reference_graphs + generated_graphs:
        for component in nx.connected_components(graph):
            subgraph = graph.subgraph(component)
            if subgraph.number_of_nodes() > 1:
                max_path = max(max_path, nx.diameter(subgraph))
    limits = {"degree": max_degree, "shortest_path": max_path}
    reference = per_graph_histograms(reference_graphs, limits)
    generated = per_graph_histograms(generated_graphs, limits)
    return {name: rbf_mmd(reference[name], generated[name]) for name in reference}


def wl_diversity(reference_graphs, generated_graphs):
    reference_hashes = {nx.weisfeiler_lehman_graph_hash(graph) for graph in reference_graphs}
    generated_hashes = [nx.weisfeiler_lehman_graph_hash(graph) for graph in generated_graphs]
    unique_generated = set(generated_hashes)
    return {
        "method": "Weisfeiler-Lehman graph hashes; label-invariant but rare hash collisions are possible.",
        "unique_generated_fraction": float(len(unique_generated) / len(generated_hashes)),
        "novel_generated_fraction": float(
            np.mean([graph_hash not in reference_hashes for graph_hash in generated_hashes])
        ),
        "unique_generated_topology_hashes": len(unique_generated),
        "unique_reference_topology_hashes": len(reference_hashes),
    }


def edge_scores(reference, generated):
    reference_edges = np.triu(reference.astype(bool), 1)
    generated_edges = np.triu(generated.astype(bool), 1)
    true_positive = int(np.logical_and(reference_edges, generated_edges).sum())
    false_positive = int(np.logical_and(~reference_edges, generated_edges).sum())
    false_negative = int(np.logical_and(reference_edges, ~generated_edges).sum())
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = true_positive + false_positive + false_negative
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "normalized_edit_distance": (false_positive + false_negative) / union if union else 0.0,
    }


def best_aligned_edge_scores(reference_graph, generated_graph, restarts, seed):
    reference = nx.to_numpy_array(reference_graph, dtype=np.float64)
    raw_generated = nx.to_numpy_array(generated_graph, dtype=np.float64)
    generated = np.zeros_like(reference)
    retained = min(len(reference), len(raw_generated))
    generated[:retained, :retained] = raw_generated[:retained, :retained]
    best = None
    for restart in range(max(restarts, 1)):
        options = {"maximize": True, "rng": seed + restart}
        if restart:
            options["P0"] = "randomized"
        result = quadratic_assignment(reference, generated, method="faq", options=options)
        for permutation in (result.col_ind, np.argsort(result.col_ind)):
            scores = edge_scores(reference, generated[np.ix_(permutation, permutation)])
            if best is None or scores["f1"] > best["f1"]:
                best = scores
    return best


def paired_diagnostics(reference_graphs, generated_graphs, alignment_restarts, seed):
    records = []
    for index, (reference, generated) in enumerate(zip(reference_graphs, generated_graphs)):
        aligned = best_aligned_edge_scores(
            reference, generated, alignment_restarts, seed + index * 17
        )
        records.append(
            {
                "node_count_absolute_error": abs(reference.number_of_nodes() - generated.number_of_nodes()),
                "edge_count_absolute_error": abs(reference.number_of_edges() - generated.number_of_edges()),
                **{f"best_aligned_edge_{key}": value for key, value in aligned.items()},
            }
        )
    return {
        "interpretation": (
            "Secondary optimistic diagnostic. GraphRNN is unconditioned and the node permutation "
            "is selected with access to the reference graph, so this is not reconstruction accuracy."
        ),
        "node_count_mae": float(np.mean([item["node_count_absolute_error"] for item in records])),
        "edge_count_mae": float(np.mean([item["edge_count_absolute_error"] for item in records])),
        "mean_best_aligned_edge_precision": float(
            np.mean([item["best_aligned_edge_precision"] for item in records])
        ),
        "mean_best_aligned_edge_recall": float(
            np.mean([item["best_aligned_edge_recall"] for item in records])
        ),
        "mean_best_aligned_edge_f1": float(
            np.mean([item["best_aligned_edge_f1"] for item in records])
        ),
        "mean_best_aligned_normalized_edit_distance": float(
            np.mean([item["best_aligned_edge_normalized_edit_distance"] for item in records])
        ),
        "per_graph": records,
    }


def save_plot(report, output_path):
    reference = report["per_graph"]["reference"]
    generated = report["per_graph"]["generated"]
    panels = [
        ("node_count", "Nodes"),
        ("edge_count", "Edges"),
        ("density", "Density"),
        ("average_clustering", "Average clustering"),
        ("components", "Connected components"),
        ("largest_component_average_path_length", "Largest-component path length"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for axis, (metric, title) in zip(axes.flat, panels):
        reference_values = finite_values(reference, metric)
        generated_values = finite_values(generated, metric)
        combined = np.concatenate([reference_values, generated_values])
        bins = np.histogram_bin_edges(combined, bins="auto")
        if len(bins) < 3:
            bins = 10
        axis.hist(reference_values, bins=bins, density=True, alpha=0.55, label="Reference")
        axis.hist(generated_values, bins=bins, density=True, alpha=0.55, label="GraphRNN")
        axis.set_title(title)
        axis.grid(alpha=0.2)
    axes[0, 0].legend()
    edge_f1 = report["paired_reference_assisted_diagnostics"]["mean_best_aligned_edge_f1"]
    degree_js = report["pooled_distribution_divergences"]["degree"]["jensen_shannon_divergence_bits"]
    fig.suptitle(
        f"GraphRNN topology evaluation ({report['graph_count']} graphs)\n"
        f"Degree JS={degree_js:.4f}; optimistic aligned edge F1={edge_f1:.4f}",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def json_safe(value):
    """Replace undefined floating-point metrics with JSON null."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive topology evaluation for an unconditioned GraphRNN generator."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference-graph-dir", required=True)
    parser.add_argument("--split-components", action="store_true",
                        help="Evaluate generated graphs against independent reference components")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alignment-restarts", type=int, default=3)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-plot")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    graph_ids, reference_graphs = load_graphs(args.reference_graph_dir, args.limit, args.seed, args.split_components)
    models = graph_rnn_generate.load_model_from_config(args.checkpoint)
    generated_graphs = []
    for index, reference in enumerate(reference_graphs, start=1):
        adjacency = graph_rnn_generate.generate(reference.number_of_nodes(), *models)
        generated_graphs.append(nx.from_numpy_array(adjacency))
        if index % 100 == 0 or index == len(reference_graphs):
            print(f"Generated {index}/{len(reference_graphs)} graphs", flush=True)

    print("Calculating topology statistics and distribution distances...", flush=True)
    reference_stats = [graph_statistics(graph) for graph in reference_graphs]
    generated_stats = [graph_statistics(graph) for graph in generated_graphs]
    scalar_metrics = scalar_distribution_summary(reference_stats, generated_stats, args.seed)
    pooled = distribution_divergences(reference_graphs, generated_graphs)
    distribution_mmd = graph_level_mmd(reference_graphs, generated_graphs)
    diversity = wl_diversity(reference_graphs, generated_graphs)

    print("Calculating optimistic reference-assisted edge alignment...", flush=True)
    paired = paired_diagnostics(
        reference_graphs, generated_graphs, args.alignment_restarts, args.seed
    )
    for graph_id, graph, reference_record, generated_record, paired_record in zip(
        graph_ids, reference_graphs, reference_stats, generated_stats, paired["per_graph"]
    ):
        reference_record["graph_id"] = graph_id
        generated_record["requested_reference_graph_id"] = graph_id
        paired_record["reference_graph_id"] = graph_id
        for record in (reference_record, generated_record, paired_record):
            record["component_id"] = graph.graph["component_id"] if args.split_components else -1

    report = {
        "evaluation_scope": (
            "Topology only: nodes, edges, connectivity, paths, motifs, spectrum, and diversity. "
            "Room labels and polygon geometry are outside GraphRNN's current output."
        ),
        "primary_interpretation": (
            "Distribution-level metrics are primary because this GraphRNN is unconditioned and does "
            "not reconstruct a particular reference floorplan. Lower distances/divergences are better."
        ),
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "graph_count": len(reference_graphs),
        "split_components": args.split_components,
        "parent_graph_count": len(set(graph_ids)),
        "scalar_graph_metric_distributions": scalar_metrics,
        "pooled_distribution_divergences": pooled,
        "graph_level_distribution_mmd": distribution_mmd,
        "diversity_and_novelty": diversity,
        "connectivity": {
            "reference_connected_fraction": float(np.mean([nx.is_connected(g) for g in reference_graphs])),
            "generated_connected_fraction": float(np.mean([nx.is_connected(g) for g in generated_graphs])),
        },
        "paired_reference_assisted_diagnostics": paired,
        "per_graph": {"reference": reference_stats, "generated": generated_stats},
    }

    output_path = pathlib.Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if args.output_plot:
        save_plot(report, args.output_plot)

    print(f"Graphs evaluated: {report['graph_count']}")
    print(f"Degree JS divergence: {pooled['degree']['jensen_shannon_divergence_bits']:.6f}")
    print(f"Clustering JS divergence: {pooled['clustering']['jensen_shannon_divergence_bits']:.6f}")
    print(f"Shortest-path JS divergence: {pooled['shortest_path']['jensen_shannon_divergence_bits']:.6f}")
    print(f"Spectral JS divergence: {pooled['normalized_laplacian_spectrum']['jensen_shannon_divergence_bits']:.6f}")
    print(
        "Graph-level degree/clustering/path/spectrum MMD squared: "
        + ", ".join(f"{distribution_mmd[name]['mmd_squared']:.6f}" for name in distribution_mmd)
    )
    print(f"Best-aligned edge F1 (optimistic): {paired['mean_best_aligned_edge_f1']:.6f}")
    print(f"Saved comprehensive report to {output_path}")


if __name__ == "__main__":
    main()
