> Historical input-ordering version 1. On October 28, 2026, a component-loader bug was found that misassigned some labels and degree features to nodes. Component-based scores below require rerunning under corrected ordering. See [the diagnosis](../misclassification_diagnosis/RESULTS.md).

# Independent component training: measured results

Implemented and evaluated October 22, 2026.

## Main finding

Independent-component training changed mean node accuracy from **56.06%** to **56.15%**: **+0.08 percentage points**. This is a small, inconclusive gain. The paired parent-floorplan bootstrap interval is **[-0.37, +0.52] percentage points**, which includes zero.

| Training condition | Node accuracy, mean ± seed SD | Macro-F1, mean ± seed SD | Mean parent accuracy |
|---|---:|---:|---:|
| whole_graphs | 56.06% ± 0.20 | 43.10% ± 0.43 | 55.95% |
| components | 56.15% ± 0.10 | 43.59% ± 0.39 | 56.18% |

## Matched protocol

- Raw data: `/Users/sujaijitta/Downloads/archive/modified-swiss-dwellings-v2`. The JSON in the project folder is metadata, not the graph data.
- 4,572 supplied training parents: 4,115 for training and 457 for validation, fixed split seed 42. The same parent partitions are used in both conditions.
- Component expansion: 7,969 examples in the supplied training partition (7,167 train and 802 validation).
- Test: the same 800 parents and 24,310 labeled nodes in both conditions; 1,386 component examples, including 69 singletons. No test nodes were discarded.
- Three paired training seeds: 42, 43, 44. Each seed changes initialization and batch shuffling.
- GraphSAGE: two layers, width 16, 100 epochs, batch size 128, Adam LR 0.004, StepLR every 10 epochs with gamma 0.8.
- Six structural features computed within each example; no output-derived geometry or room-type features. Best validation-accuracy checkpoint evaluated after selection.
- Both conditions use equal epoch budgets. Components increase example count and optimizer steps per epoch; this comparison measures the complete component-example training policy.
- Test data was previously used for project development; this is a development comparison, not a new untouched holdout.

## Per-seed results

| Seed | Whole-graph accuracy | Component accuracy | Change, percentage points |
|---|---:|---:|---:|
| 42 | 56.23% | 56.04% | -0.19 |
| 43 | 56.12% | 56.24% | +0.12 |
| 44 | 55.84% | 56.16% | +0.32 |

## Existing checkpoint is a separate comparison

The original checkpoint reproduced its saved **55.27%** strict accuracy. Applying component inputs to those unchanged weights reduced accuracy to **54.10%** (-1.17 percentage points). Retraining matters because component-normalized features differ from whole-floorplan features.

The new component models average 0.88 percentage points above the original 55.27% checkpoint, but that difference also changes the training feature policy. Only the +0.08-point matched comparison isolates the tested component-training policy.

## Implementation and validation

Input connected components become separate examples with parent/component IDs and original node mappings. Train/validation splits group parents. Checkpoints record the policy; evaluation and input-directory inference honor it. Parent accuracy recombines correct/total node counts across components, even across batches.

GraphRNN’s loader now expands components, preserves parent splits, accepts smaller examples, and supports singleton sequence representation and requested singleton generation. Its maximum component size remains 36. Existing GraphRNN weights were not retrained: this checkout has no GraphRNN training entry point. These measured gains are GraphSAGE classification results on reference topology, not generated-floorplan accuracy.

Five regression tests passed for identity/labels/features, split isolation, input-only component membership, parent metric aggregation, and GraphRNN singleton/component handling. Unlabeled inference was checked on a disconnected 58-node test parent and retained every node. The saved component checkpoint was also evaluated through the public CLI.

Uncertainty: 5,000 paired resamples of the 800 parent floorplans, using correctness averaged over the three fixed seeds. This interval describes test-parent sampling uncertainty conditional on those runs; it is not a confidence interval over new training runs or independent buildings. Seed standard deviations are reported separately.

## Artifacts and reproduction

`comparison.json` contains metrics, seeds, validation histories, split manifests, and bootstrap results. `per_parent_correctness.json` contains correctness totals for paired analysis. All six checkpoints are preserved alongside these files; historical checkpoints are untouched. No checkpoint was promoted based on test performance.

```sh
.venv/bin/python compare_component_accuracy.py \
  --data-root /Users/sujaijitta/Downloads/archive/modified-swiss-dwellings-v2 \
  --epochs 100 --seeds 42 43 44
```

The experiment command reproduces training and aggregate metrics. The saved bootstrap analysis additionally resampled paired per-parent correctness totals with NumPy RNG seed 42.

Component handling is now correct for the requested independent-example task. It has not, by itself, produced a convincing room-classification accuracy improvement.
