"""Evaluate the validation-selected topology-robust classifier on fixed graphs."""
import argparse
import json
import pathlib
import shutil

import networkx as nx
import numpy as np
import torch
from torch_geometric.loader import DataLoader

from evaluate_generated_floorplans import topology_alignment
from msd_dataset import MSDFloorplanGraphDataset
from run_generated_component_experiment import score_graphs
from summarize_generated_component_experiment import paired_interval, parent_correctness
from topology_augmentation import corruption_views, data_graph
from utils import classification_metrics
from visualize_inference import load_model


def export_selected_checkpoints(selection, out):
    """Export the validation-selected policy, without choosing seeds by test score."""
    paths = {}
    for seed in selection["seeds"]:
        source = (pathlib.Path(selection.get("baseline_dir", "results/component_comparison")) / f"components_seed_{seed}.pt"
                  if selection["selected_profile"] == "baseline" else pathlib.Path(next(
                      r["checkpoint"] for r in selection["runs"]
                      if r["profile"] == selection["selected_profile"] and r["seed"] == seed)))
        target = out / f"selected_seed_{seed}.pt"
        shutil.copy2(source, target)
        paths[str(seed)] = str(target.resolve())
    selection["selected_checkpoints"] = paths
    (out / "validation_selection.json").write_text(json.dumps(selection, indent=2)+"\n")


def summarize(report):
    summary = {}
    for generator in ["original", "whole_graphs", "components"]:
        for classifier in ["baseline", "robust"]:
            rows = [r for r in report["runs"] if r["generator"] == generator and r["classifier"] == classifier]
            if rows:
                summary[f"{generator}/{classifier}"] = {
                    metric: float(np.mean([row["metrics"][metric] for row in rows]))
                    for metric in ["node_accuracy", "macro_f1", "joint_labeled_edge_f1", "edge_f1_mean", "missing_node_fraction"]}
    report["summary"] = summary
    for generator in ["original", "whole_graphs", "components"]:
        rows = [r for r in report["runs"] if r["generator"] == generator]
        if len(rows) == 18:
            report.setdefault("paired_comparisons", {})[generator] = paired_interval(
                parent_correctness(report, generator, "baseline"), parent_correctness(report, generator, "robust"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/topology_robustness"))
    parser.add_argument("--generated-dir", type=pathlib.Path, default=pathlib.Path("results/generated_component_experiment"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    selection = json.loads((args.out_dir / "validation_selection.json").read_text())
    if "selected_profile" not in selection:
        raise ValueError("Training and validation selection must finish before loading test data")
    export_selected_checkpoints(selection, args.out_dir)
    profile = selection["highest_scoring_robust_profile"]
    seeds = selection["seeds"]
    if seeds != [42, 43, 44]:
        raise ValueError("This comparison expects the three existing paired baseline seeds")
    loaded = []
    for classifier in ["baseline", "robust"]:
        for seed in seeds:
            path = (pathlib.Path(selection.get("baseline_dir", "results/component_comparison")) / f"components_seed_{seed}.pt" if classifier == "baseline"
                    else pathlib.Path(next(r["checkpoint"] for r in selection["runs"]
                                           if r["profile"] == profile and r["seed"] == seed)))
            model, config = load_model(path, torch.device("cpu"))
            loaded.append((classifier, seed, model, config))
    ds = MSDFloorplanGraphDataset(str(args.data_root / "test/graph_in"), str(args.data_root / "test/graph_out"),
                                 split_components=True, use_output_semantics=False, semantic_features="none")
    items = list(ds)
    references = [data_graph(data) for data in items]
    report = {"protocol": "Validation-selected topology-only augmentation; same cached generated adjacencies and reference-assisted topology alignments for baseline and robust classifiers; no generator retraining.",
              "input_ordering_version":ds.input_ordering_version,
              "candidate_profile": profile, "selected_profile": selection["selected_profile"],
              "validation_selection": {"rule": selection["selection_rule"], "runs": [
                  {k:v for k,v in run.items() if k != "history"} for run in selection["runs"]]},
              "reference_nodes": sum(d.num_nodes for d in items), "reference_parents": len(ds.graph_ids),
              "reference_components": len(items), "classifier_seeds": seeds, "sampling_seeds": [42,43,44],
              "runs": [], "reference_test": [], "test_data_used_for_selection": False,
              "uncertainty_scope": "Paired parent bootstrap conditional on existing generator weights and fixed sampling/classifier seeds; test set has been used in prior development."}
    old = json.loads((args.generated_dir / "comparison.json").read_text())
    report["historical_baseline_input_ordering_version"] = old.get("input_ordering_version",1)
    for generator in ["original", "whole_graphs", "components"]:
        for sampling_seed in [42,43,44]:
            cache = torch.load(args.generated_dir / f"samples_{generator}_{sampling_seed}.pt", map_location="cpu", weights_only=True)
            assert cache["parent_ids"] == ds.sample_graph_ids
            assert cache["component_ids"] == [int(d.component_id.item()) for d in items]
            graphs = [nx.from_numpy_array(adj.numpy()) for adj in cache["adjacencies"]]
            alignments = [topology_alignment(reference, graph, 3, 100000+sampling_seed+i*17)
                          for i,(reference,graph) in enumerate(zip(references,graphs))]
            for classifier, seed, model, config in loaded:
                metrics, records = score_graphs(model, config, references, items, graphs, alignments)
                if classifier == "baseline":
                    previous = next(r for r in old["runs"] if r["generator"] == generator and r["classifier"] == "components"
                                    and r["classifier_seed"] == seed and r["sampling_seed"] == sampling_seed)
                    if old.get("input_ordering_version",1) == ds.input_ordering_version:
                        assert abs(previous["metrics"]["node_accuracy"]-metrics["node_accuracy"]) < 1e-12
                report["runs"].append({"generator": generator, "classifier": classifier, "classifier_seed": seed,
                                       "sampling_seed": sampling_seed, "metrics": metrics, "per_component": records})
                print(f"{generator}/{classifier} classifier seed={seed} sampling seed={sampling_seed}: accuracy={metrics['node_accuracy']:.5f}, macro-F1={metrics['macro_f1']:.5f}", flush=True)
            summarize(report)
            (args.out_dir / "evaluation.json").write_text(json.dumps(report, indent=2)+"\n")
    test_banks = corruption_views(items, ["drop","add","rewire"], [0.05,0.1,0.2], seed=20261024)
    conditions = [("clean", items)] + [(f"{b['kind']}_{b['rate']}",b["items"]) for b in test_banks]
    for condition, examples in conditions:
        loader = DataLoader(examples, batch_size=1024)
        for classifier, seed, model, config in loaded:
            metrics = classification_metrics(model, loader, 9)
            report["reference_test"].append({"condition": condition, "classifier": classifier,
                                              "classifier_seed": seed, "metrics": metrics})
        print(f"Evaluated labeled test condition {condition}", flush=True)
    (args.out_dir / "evaluation.json").write_text(json.dumps(report, indent=2)+"\n")
    write_results(report, selection, args.out_dir)


def write_results(report, selection, out):
    lines = ["# Topology-only robustness experiment", "", "Date: October 22, 2026.", "",
             f"Validation selected **{selection['selected_profile']}**. The strongest eligible robustness profile was **{report['candidate_profile']}**. Test results below were computed after that selection was frozen.", "",
             "## GraphSAGE accuracy on the same cached GraphRNN outputs", "",
             "| Generator | Baseline room accuracy | Robust room accuracy | Change, points | Baseline macro-F1 | Robust macro-F1 |",
             "|---|---:|---:|---:|---:|---:|"]
    for generator in ["original", "whole_graphs", "components"]:
        a = report["summary"][generator+"/baseline"]; b = report["summary"][generator+"/robust"]
        lines.append(f"| {generator} | {100*a['node_accuracy']:.2f}% | {100*b['node_accuracy']:.2f}% | {100*(b['node_accuracy']-a['node_accuracy']):+.2f} | {100*a['macro_f1']:.2f}% | {100*b['macro_f1']:.2f}% |")
    lines += ["", "## Paired uncertainty", "", "| Generator | Accuracy change, points | Conditional 95% interval |", "|---|---:|---:|"]
    for generator, values in report["paired_comparisons"].items():
        low, high = values["parent_bootstrap_95_percent_interval_pp"]
        lines.append(f"| {generator} | {values['delta_percentage_points']:+.2f} | [{low:+.2f}, {high:+.2f}] |")
    lines += ["", "## Clean and controlled-corruption test accuracy", "",
              "| Input condition | Baseline | Robust | Change, points |", "|---|---:|---:|---:|"]
    for condition in dict.fromkeys(r["condition"] for r in report["reference_test"]):
        values = {classifier: float(np.mean([r["metrics"]["node_accuracy"] for r in report["reference_test"]
                                             if r["condition"] == condition and r["classifier"] == classifier]))
                  for classifier in ["baseline", "robust"]}
        lines.append(f"| {condition} | {100*values['baseline']:.2f}% | {100*values['robust']:.2f}% | {100*(values['robust']-values['baseline']):+.2f} |")
    lines += ["", "## Validation-only ablation", "",
              "| Profile | Mean clean validation accuracy | Mean noisy validation accuracy | Mean selection score | Eligible in every seed |",
              "|---|---:|---:|---:|---|"]
    baseline = selection["baseline"]
    lines.append(f"| baseline | {100*np.mean([r['clean_validation_accuracy'] for r in baseline]):.2f}% | {100*np.mean([r['noisy_validation_accuracy'] for r in baseline]):.2f}% | {100*np.mean([r['selection_score'] for r in baseline]):.2f}% | yes |")
    for profile in dict.fromkeys(r["profile"] for r in selection["runs"]):
        rows = [r for r in selection["runs"] if r["profile"] == profile]
        values = [np.mean([r["selected_validation"][key] for r in rows]) for key in
                  ["clean_validation_accuracy","noisy_validation_accuracy","selection_score"]]
        lines.append(f"| {profile} | {100*values[0]:.2f}% | {100*values[1]:.2f}% | {100*values[2]:.2f}% | {all(r['clean_guardrail_met'] for r in rows)} |")
    lines += ["", "## What changed", "",
              "- Training mixes clean examples with corrupted examples: the light profile corrupts 25% of examples and the other profiles corrupt 50%. Each corrupted example deletes, adds, or replaces edges at the specified rate. Replacement preserves edge count where feasible but is not degree-preserving rewiring. Node IDs, room labels, and parent splits stay unchanged.",
              "- All six structural features are recomputed from the corrupted graph. Corruption may fragment a component; it is not split or relabeled afterward. No clean-topology features are carried into corrupted examples.",
              "- Five robustness profiles were tested with three training seeds each: light noise (25% corrupted examples at 5/10% edge rates), mild noise (50% at 5/10%), mixed noise (50% at 5/10/20%), mixed noise plus 20% input-feature dropout, and mixed noise using only degree, normalized degree, clustering, and leaf status. The light profile was added after early validation runs showed a clean-accuracy tradeoff, before any new test evaluation. Feature masks are persisted in checkpoint metadata and applied automatically by the model loader.",
              "- Augmentation uses a reproducible nine-view bank per training component (one view per kind/rate), with independently sampled clean/noisy/view choices each epoch. This finite bank is not unlimited fresh corruption every epoch. Training and validation use separate random seeds.",
              "- Checkpoints maximize the average of clean validation accuracy and pooled corrupted validation accuracy, subject to clean validation accuracy staying within one percentage point of its same-seed baseline. The profile is chosen by its three-seed mean, with eligibility required in every seed. Test graphs and generated-test labels never enter this selection.",
              "- Architecture and optimization match the baseline: two GraphSAGE layers, width 16, 100 epochs, batch size 128, Adam LR 0.004, StepLR every 10 epochs with gamma 0.8. No geometry, zoning, door types, or output-derived semantic features are used.",
              "- Evaluation reuses the exact previously saved generated graphs for all three generators and three sampling seeds. Historical baseline equality is asserted only when input-ordering versions match; otherwise baselines are recomputed under the corrected ordering. Both classifiers share topology-only alignments with three restarts.",
              "", "## Limits", "",
              "Generated graphs remain unconditioned samples, so room-label accuracy after reference-assisted alignment is an optimistic diagnostic rather than ground-truth reconstruction accuracy. Noise on labeled reference graphs preserves trustworthy node correspondence; labels are not fabricated for unpaired generated graphs.", "",
              "This experiment changes GraphSAGE training, not GraphRNN weights. GraphRNN edge F1 and missing-node rates are therefore unchanged. Conditional 95% intervals use 5,000 paired parent-floorplan resamples with fixed generator/classifier/sampling seeds; they do not include uncertainty over new generator training runs or independent buildings. The test set has been used in previous development.", "",
              "Artifacts: `validation_selection.json` stores every training/validation history and the frozen choice. `evaluation.json` stores generated-graph and controlled-corruption metrics and paired bootstrap results. Profile checkpoints are saved separately; historical checkpoints remain untouched."]
    lines += ["", "## Selected checkpoints", "",
              "All three seeds are exported from the validation-selected policy; none was chosen using test accuracy.", ""]
    for seed, path in selection.get("selected_checkpoints", {}).items():
        lines.append(f"- [Seed {seed}]({path})")
    (out / "RESULTS.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(report["paired_comparisons"], indent=2), flush=True)


if __name__ == "__main__":
    main()
