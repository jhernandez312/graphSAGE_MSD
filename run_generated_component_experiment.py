"""Evaluate fixed GraphRNN/GraphSAGE checkpoints on shared reference components.

Generated graphs are unpaired samples. Topology-only matching to a reference is
an optimistic diagnostic, not a supervised target or reconstruction accuracy.
"""
import argparse
import json
import pathlib
import time

import networkx as nx
import numpy as np
import torch

from evaluate_connection_impact import data_to_graph
from evaluate_generated_floorplans import (graph_rnn_generate, generated_data,
    predict_generated, topology_alignment, classification_summary, joint_labeled_edge_scores)
from msd_dataset import MSDFloorplanGraphDataset
from visualize_inference import load_model


@torch.no_grad()
def generate_batch(node_count, models, count, rng):
    """Same undirected Bernoulli sampler as generate.py, batched across graphs.

    Sampling uniforms depend only on requested size, position, and seed, so
    generator comparisons use common randomness. Stopped samples consume draws
    but are ignored; there is no resampling or test-based sample selection.
    """
    node, edge, width, _, mode = models
    if mode != "undirected":
        raise ValueError("This experiment supports undirected GraphRNN only")
    if node_count == 1:
        return [np.zeros((1, 1)) for _ in range(count)]
    node.eval(); edge.eval(); node.reset_hidden()
    previous = torch.ones(count, 1, width, 1)
    active = np.ones(count, dtype=bool)
    rows = [[] for _ in range(count)]
    for index in range(1, node_count):
        h = node(previous)
        edge.set_first_layer_hidden(h)
        x = torch.ones(count, 1, 1)
        current = torch.zeros(count, 1, width, 1)
        for predecessor in range(min(index, width)):
            probs = edge(x)[:, 0, 0].numpy()
            values = (rng.random(count) < probs).astype(np.float32)
            x = torch.from_numpy(values).reshape(count, 1, 1)
            current[:, 0, predecessor, 0] = x[:, 0, 0]
        values = current[:, 0, :, 0].numpy()
        for sample in np.flatnonzero(active):
            rows[sample].append(values[sample].copy())
        active &= np.any(values != 0, axis=1)
        previous = current
        if not np.any(active):
            break
    results = []
    for sample_rows in rows:
        adjacency = graph_rnn_generate.m_seq_to_adj_mat(np.array(sample_rows), width)
        adjacency += adjacency.T
        keep = np.any(adjacency != 0, axis=1)
        results.append(adjacency[np.ix_(keep, keep)])
    return results


def generate_references(references, models, seed):
    by_size = {}
    for index, graph in enumerate(references):
        by_size.setdefault(len(graph), []).append(index)
    result = [None] * len(references)
    for size, indices in sorted(by_size.items()):
        for start in range(0, len(indices), 128):
            # Independent chunk streams prevent early stopping in one model
            # from shifting another chunk's paired sampling uniforms.
            rng = np.random.default_rng(np.random.SeedSequence([seed, size, start]))
            chunk = indices[start:start+128]
            graphs = generate_batch(size, models, len(chunk), rng)
            for index, adjacency in zip(chunk, graphs):
                result[index] = nx.from_numpy_array(adjacency)
    return result


def summarize_records(records, confusion, joints):
    summary = classification_summary(confusion, [record["room_accuracy"] for record in records])
    summary["mean_component_accuracy"] = summary.pop("mean_floorplan_accuracy")
    tp, generated_edges, reference_edges = joints
    parents = {}
    for record in records:
        totals = parents.setdefault(record["parent_graph_id"], [0, 0])
        totals[0] += record["correct_nodes"]; totals[1] += record["reference_nodes"]
    summary["mean_parent_accuracy"] = float(np.mean([c/n for c, n in parents.values()]))
    summary["edge_f1_mean"] = float(np.mean([r["edge_f1"] for r in records]))
    summary["joint_labeled_edge_f1"] = float(2*tp/(generated_edges+reference_edges)) if generated_edges+reference_edges else 0.0
    summary["missing_node_fraction"] = float(confusion[:, -1].sum() / confusion.sum())
    summary["num_reference_nodes"] = int(confusion.sum())
    summary["parents"] = len(parents)
    summary["components"] = len(records)
    return summary


def score_graphs(model, config, references, reference_data, generated, alignments):
    inputs = [generated_data(g, config.get("base_feature_dim", 6), config.get("semantic_feature_dim", 0))
              for g in generated]
    predictions = predict_generated(model, inputs, 128, torch.device("cpu"))
    classes = config["out_channels"]
    confusion = np.zeros((classes, classes+1), dtype=np.int64)
    records = []; joints = np.zeros(3, dtype=np.int64)
    for data, reference, graph, pred, alignment in zip(reference_data, references, generated, predictions, alignments):
        padded = np.full(len(reference), -1, dtype=np.int64)
        padded[:min(len(pred), len(reference))] = pred[:len(reference)]
        aligned = padded[alignment["permutation"]]
        target = data.y.numpy()
        np.add.at(confusion, (target, np.where(aligned >= 0, aligned, classes)), 1)
        joints += np.array(joint_labeled_edge_scores(nx.to_numpy_array(reference),
                          alignment["aligned_adjacency"], target, aligned)[:3])
        correct = int(np.sum(aligned == target))
        records.append({"parent_graph_id": int(data.graph_id.item()), "component_id": int(data.component_id.item()),
                        "reference_nodes": len(reference), "generated_nodes": len(graph), "correct_nodes": correct,
                        "room_accuracy": correct/len(reference), "edge_f1": alignment["scores"]["f1"]})
    return summarize_records(records, confusion, joints), records


def write_comparison(report, out):
    conditions = {}
    for run in report["runs"]:
        name = run["generator"] + "/" + run["classifier"]
        conditions.setdefault(name, []).append(run)
    summary = {}
    for name, runs in conditions.items():
        summary[name] = {metric: {"mean": float(np.mean([r["metrics"][metric] for r in runs])),
                                   "std": float(np.std([r["metrics"][metric] for r in runs], ddof=1)) if len(runs)>1 else None}
                         for metric in ["node_accuracy", "macro_f1", "joint_labeled_edge_f1", "edge_f1_mean", "missing_node_fraction"]}
    report["summary"] = summary
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/generated_component_experiment"))
    parser.add_argument("--sampling-seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--classifier-seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--reference-mode", choices=["components", "whole_graphs"], default="components")
    parser.add_argument("--classifier-modes", nargs="+", choices=["original", "whole_graphs", "components"],
                        default=["original", "whole_graphs", "components"])
    parser.add_argument("--generators", nargs="+", choices=["original", "whole_graphs", "components"], default=["original", "whole_graphs", "components"])
    parser.add_argument("--alignment-restarts", type=int, default=3)
    parser.add_argument("--fresh", action="store_true", help="Recompute evaluations, preserving trained checkpoints")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds = MSDFloorplanGraphDataset(str(args.data_root / "test/graph_in"), str(args.data_root / "test/graph_out"),
                                 split_components=args.reference_mode == "components", use_output_semantics=False)
    reference_data = list(ds)
    references = [data_to_graph(data) for data in reference_data]
    classifiers = ([("original", 42, pathlib.Path("results/best_model.pt"))]
                   if "original" in args.classifier_modes else [])
    for mode in ["whole_graphs", "components"]:
        if mode not in args.classifier_modes:
            continue
        classifiers += [(mode, seed, pathlib.Path(f"results/component_comparison/{mode}_seed_{seed}.pt"))
                        for seed in args.classifier_seeds]
    loaded_classifiers = [(mode, seed, *load_model(path, torch.device("cpu"))) for mode, seed, path in classifiers]
    report = {"protocol": "All conditions use the same reference inputs and labeled nodes; supplied node counts; topology-only reference-assisted alignment; paired sampling seeds.",
              "input_ordering_version":ds.input_ordering_version,
              "reference_mode": args.reference_mode,
              "reference_parents": len(ds.graph_ids), "reference_components": len(ds),
              "reference_nodes": sum(len(g) for g in references),
              "reference_singletons": sum(len(g)==1 for g in references),
              "test_components_over_training_max_size": sum(len(g)>36 for g in references),
              "sampling_seeds": args.sampling_seeds, "classifier_seeds": args.classifier_seeds,
              "generator_training_seeds": [42], "alignment_restarts": args.alignment_restarts, "runs": []}
    existing_path = args.out_dir / "comparison.json"
    if existing_path.exists() and not args.fresh:
        existing = json.loads(existing_path.read_text())
        for key in ["input_ordering_version", "reference_mode", "reference_parents", "reference_components", "reference_nodes", "sampling_seeds", "classifier_seeds", "alignment_restarts"]:
            fallback = 1 if key == "input_ordering_version" else "components"
            if existing.get(key, fallback) != report[key]:
                raise ValueError(f"Existing experiment differs in {key}; choose a new output directory")
        report = existing
    report.setdefault("generator_checkpoints", {})
    started = time.monotonic()
    for generator in args.generators:
        path = (pathlib.Path("ablation_GraphRNN/graph-rnn/configs/checkpoints/checkpoint-96000.pth")
                if generator == "original" else args.out_dir / f"generator_{generator}_seed_42/best.pt")
        models = graph_rnn_generate.load_model_from_config(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        report["generator_checkpoints"][generator] = {"path": str(path), "step": checkpoint.get("global_step"),
                                                       "config": checkpoint["config"], "validation_nll": checkpoint.get("validation_nll")}
        for sampling_seed in args.sampling_seeds:
            complete = {(r["classifier"], r["classifier_seed"]) for r in report["runs"]
                        if r["generator"] == generator and r["sampling_seed"] == sampling_seed}
            if all((mode, seed) in complete for mode, seed, _, _ in loaded_classifiers):
                continue
            print(f"Generating {generator}, sampling seed {sampling_seed}", flush=True)
            graphs = generate_references(references, models, sampling_seed)
            cache_path = args.out_dir / f"samples_{generator}_{sampling_seed}.pt"
            torch.save({"adjacencies": [torch.from_numpy(nx.to_numpy_array(g, dtype=np.int8)) for g in graphs],
                        "parent_ids": ds.sample_graph_ids,
                        "component_ids": [int(d.component_id.item()) for d in reference_data],
                        "generator_checkpoint": str(path), "sampling_seed": sampling_seed}, cache_path)
            alignments = [topology_alignment(reference, graph, args.alignment_restarts, 100000+sampling_seed+i*17)
                          for i, (reference, graph) in enumerate(zip(references, graphs))]
            for mode, classifier_seed, model, config in loaded_classifiers:
                if (mode, classifier_seed) in complete:
                    continue
                metrics, records = score_graphs(model, config, references, reference_data, graphs, alignments)
                run = {"generator": generator, "classifier": mode, "classifier_seed": classifier_seed,
                       "sampling_seed": sampling_seed, "metrics": metrics, "per_component": records}
                report["runs"].append(run)
                write_comparison(report, args.out_dir)
                print(f"{generator}/{mode} classifier seed {classifier_seed} sample seed {sampling_seed}: accuracy={metrics['node_accuracy']:.5f} macro-F1={metrics['macro_f1']:.5f} joint-F1={metrics['joint_labeled_edge_f1']:.5f} elapsed={time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
