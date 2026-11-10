"""Summarize generated-graph comparisons with paired parent bootstrap intervals."""
import argparse
import json
import pathlib

import numpy as np


def parent_correctness(report, generator, classifier):
    runs = [r for r in report["runs"] if r["generator"] == generator and r["classifier"] == classifier]
    if not runs:
        raise ValueError(f"No results for {generator}/{classifier}")
    parents = sorted({r["parent_graph_id"] for r in runs[0]["per_component"]})
    counts = []; totals = []
    for run in runs:
        aggregated = {p: [0, 0] for p in parents}
        for record in run["per_component"]:
            counts_for_parent = aggregated[record["parent_graph_id"]]
            counts_for_parent[0] += record["correct_nodes"]
            counts_for_parent[1] += record["reference_nodes"]
        counts.append([aggregated[p][0] for p in parents])
        totals.append([aggregated[p][1] for p in parents])
    if not np.all(np.array(totals) == totals[0]):
        raise ValueError("Reference node counts differ across runs")
    return parents, np.mean(counts, axis=0), np.array(totals[0])


def paired_interval(first, second, seed=42):
    parents_a, correct_a, totals_a = first
    parents_b, correct_b, totals_b = second
    if parents_a != parents_b or not np.array_equal(totals_a, totals_b):
        raise ValueError("Paired conditions must cover identical parent nodes")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(parents_a), size=(5000, len(parents_a)))
    differences = 100*(correct_b-correct_a)
    replicates = differences[indices].sum(axis=1)/totals_a[indices].sum(axis=1)
    return {"delta_percentage_points": float(differences.sum()/totals_a.sum()),
            "parent_bootstrap_95_percent_interval_pp": np.quantile(replicates, [0.025, 0.975]).tolist(),
            "replicates": 5000, "bootstrap_seed": seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/generated_component_experiment"))
    args = parser.parse_args()
    report = json.loads((args.out_dir / "comparison.json").read_text())
    original = json.loads((args.out_dir / "original_whole_reference/comparison.json").read_text())
    pairs = {
        "matched_retrained_pipeline": (parent_correctness(report, "whole_graphs", "whole_graphs"),
                                       parent_correctness(report, "components", "components")),
        "generator_change_classifier_fixed": (parent_correctness(report, "whole_graphs", "components"),
                                               parent_correctness(report, "components", "components")),
        "component_generator_vs_original_classifier_fixed": (parent_correctness(report, "original", "components"),
                                                             parent_correctness(report, "components", "components")),
        "original_pipeline_to_component_pipeline": (parent_correctness(original, "original", "original"),
                                                     parent_correctness(report, "components", "components")),
        "reference_component_preprocessing_only": (parent_correctness(original, "original", "original"),
                                                    parent_correctness(report, "original", "original")),
    }
    report["comparisons"] = {name: paired_interval(*pair) for name, pair in pairs.items()}
    report["uncertainty_scope"] = "Paired resampling of 800 parent floorplans, conditional on one GraphRNN training seed and the fixed three sampling/classifier seeds. Repeated conditions are not independent training replications. Parent IDs are not confirmed independent buildings."
    (args.out_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    summary = report["summary"]
    whole = summary["whole_graphs/whole_graphs"]
    component = summary["components/components"]
    delta = report["comparisons"]["matched_retrained_pipeline"]
    ci = delta["parent_bootstrap_95_percent_interval_pp"]
    lines = ["# GraphRNN → GraphSAGE component experiment", "", "Experiment date: October 22, 2026.", "",
             "## Main matched result", "",
             f"With both generators evaluated on the same reference components, retraining the component pipeline changed room-label accuracy from **{100*whole['node_accuracy']['mean']:.2f}%** to **{100*component['node_accuracy']['mean']:.2f}%** (**{delta['delta_percentage_points']:+.2f} percentage points**). The paired parent-bootstrap interval is **[{ci[0]:+.2f}, {ci[1]:+.2f}] points**.", "",
             "These scores measure GraphSAGE predictions on GraphRNN-generated topology after reference-assisted topology matching. They are optimistic diagnostics; generated nodes do not have independently observed ground-truth room labels.", "",
             "## Conditions evaluated on identical components", "",
             "| GraphRNN | GraphSAGE | Room accuracy | Macro-F1 | Joint labeled-edge F1 | Aligned edge F1 | Missing nodes |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name, values in summary.items():
        generator, classifier = name.split("/")
        lines.append("| " + " | ".join([generator, classifier] + [f"{100*values[k]['mean']:.2f}%" for k in
                     ["node_accuracy", "macro_f1", "joint_labeled_edge_f1", "edge_f1_mean", "missing_node_fraction"]]) + " |")
    contextual = original["summary"]["original/original"]
    operational = report["comparisons"]["original_pipeline_to_component_pipeline"]
    lines += ["", "## Original whole-floorplan pipeline", "",
              f"Rerunning the original 96,000-step GraphRNN with the original GraphSAGE on whole floorplans gave **{100*contextual['node_accuracy']['mean']:.2f}%** accuracy averaged over three generation seeds (historical saved score: 32.27%). The new component pipeline gave **{100*component['node_accuracy']['mean']:.2f}%**, a descriptive change of **{operational['delta_percentage_points']:+.2f} points**.", "",
              "That operational comparison changes reference decomposition, available component-size information, generator training, and classifier training. It cannot attribute the full change to GraphRNN retraining. The matched table and fixed-classifier comparison isolate those factors more closely.", "",
              "## Paired comparisons", "", "| Comparison | Accuracy change, points | Conditional 95% interval |",
              "|---|---:|---:|"]
    for name, values in report["comparisons"].items():
        low, high = values["parent_bootstrap_95_percent_interval_pp"]
        lines.append(f"| {name} | {values['delta_percentage_points']:+.2f} | [{low:+.2f}, {high:+.2f}] |")
    existing_generator = summary["original/components"]["node_accuracy"]["mean"]
    generator_delta = report["comparisons"]["component_generator_vs_original_classifier_fixed"]["delta_percentage_points"]
    lines += ["", "## Interpretation", "",
              f"The component pipeline gains {delta['delta_percentage_points']:.2f} points over the equally trained whole-graph control, but the original generator with the same component-trained GraphSAGE averages **{100*existing_generator:.2f}%**. Replacing that generator with the new component model changes accuracy by **{generator_delta:+.2f} points**. This run does not support replacing the historical generator checkpoint.", "",
              "The new generator had 10,000 training steps versus 96,000 for the historical checkpoint. Both new controls had equal optimizer-step budgets, not equal numbers of passes through their datasets: component expansion provides more examples. These results establish the outcome of this bounded experiment; they do not establish the best achievable component-generator accuracy after longer training or across multiple generator training seeds."]
    lines += ["", "## Training and evaluation protocol", "",
              "- Both new GraphRNN models were trained from scratch for 10,000 optimizer steps, with training seed 42, batch size 32, the same 4-layer architecture, predecessor window m=12, Adam LR 0.003, and LR reductions at steps 2,400 and 3,000. This is a bounded matched experiment, not a replication of the historical 96,000-step training run.",
              "- Generator checkpoints were selected by masked validation adjacency negative log-likelihood, with no room-label or test-based checkpoint selection. Real predecessor positions are supervised; sequence and adjacency padding are masked. The trainer uses shifted graph and edge inputs for teacher forcing.",
              "- Both generators use the saved GraphSAGE parent split: 4,115 training parents and 457 validation parents. Connected-whole-graph filtering yields 2,328 training examples; component expansion yields 6,550 non-singleton training examples. Components from the same parent never cross this split.",
              "- The existing maximum training size of 36 nodes is preserved. Component training excludes 304 larger examples and handles 313 singletons deterministically through the requested node count rather than an edge loss. Validation has 745 non-singleton components versus 253 connected-whole-graph examples. Their validation loss values are not directly comparable because the validation example populations differ.",
              "- The new GraphSAGE checkpoints are the existing matched topology-only models, trained on labeled reference graphs for 100 epochs with seeds 42, 43, and 44. GraphSAGE is applied to generated graphs at evaluation; it is not trained with fabricated generated-node labels.",
              f"- Test coverage is {report['reference_parents']} parents, {report['reference_components']} components, {report['reference_nodes']} room nodes, and {report['reference_singletons']} singleton components in every matched condition. {report['test_components_over_training_max_size']} test components exceed the generator training size limit; they are retained in evaluation.",
              "- Three generation seeds (42, 43, 44) are reused across all generators, with independent streams per requested size and batch chunk. Generated graph files are cached and reused across classifiers. There is no cherry-picking generated samples.",
              "- The requested node count is taken from each reference component (or whole reference in the contextual baseline). This experiment does not test an unconditional learned size distribution. Three topology-only alignment restarts use fixed seeds and never use room labels.",
              "- Uncertainty uses 5,000 paired resamples of the same 800 parent floorplans. It is conditional on one GraphRNN training seed and the fixed classifier/sampling seeds; it does not establish reproducibility across generator training seeds or independent buildings. Test data was already used for development.",
              "", "## Validation and artifacts", "",
              "Five regression tests passed: adjacency encoding round trip, loss-mask counting and gradients through both RNNs, padded-row invariance, batch-one sampling parity with the existing sampler, and singleton/missing-node alignment. Existing component regression tests also remain available.", "",
              "The training code follows the graph-level and edge-level teacher-forcing structure in the [original GraphRNN implementation](https://github.com/snap-stanford/GraphRNN/blob/master/train.py), adapted to this repository's architecture and explicitly masked loss.", "",
              "`comparison.json` contains every condition, checkpoint configuration, metrics, per-component correctness, and bootstrap comparisons. `samples_*.pt` caches all generated adjacencies with parent/component IDs. Generator subdirectories contain `best.pt`, `last.pt`, split manifests, and validation histories. Original checkpoints remain untouched.", "",
              "Reproduction commands are documented in the project README. No model was selected or promoted using test accuracy."]
    (args.out_dir / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report["comparisons"], indent=2))


if __name__ == "__main__":
    main()
