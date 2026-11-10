> Historical input-ordering version 1. On October 28, 2026, a component-loader bug was found that misassigned some labels and degree features to nodes. Component-based scores below require rerunning under corrected ordering. See [the diagnosis](../misclassification_diagnosis/RESULTS.md).

# Topology-only robustness experiment

Date: October 22, 2026.

Validation selected **light_noise**. The strongest eligible robustness profile was **light_noise**. Test results below were computed after that selection was frozen.

## GraphSAGE accuracy on the same cached GraphRNN outputs

| Generator | Baseline room accuracy | Robust room accuracy | Change, points | Baseline macro-F1 | Robust macro-F1 |
|---|---:|---:|---:|---:|---:|
| original | 34.79% | 34.92% | +0.13 | 23.16% | 22.90% |
| whole_graphs | 33.40% | 33.48% | +0.08 | 21.83% | 21.62% |
| components | 33.75% | 33.90% | +0.15 | 22.30% | 22.22% |

## Paired uncertainty

| Generator | Accuracy change, points | Conditional 95% interval |
|---|---:|---:|
| original | +0.13 | [+0.03, +0.22] |
| whole_graphs | +0.08 | [-0.01, +0.18] |
| components | +0.15 | [+0.05, +0.25] |

## Clean and controlled-corruption test accuracy

| Input condition | Baseline | Robust | Change, points |
|---|---:|---:|---:|
| clean | 56.15% | 55.89% | -0.25 |
| drop_0.05 | 50.78% | 51.89% | +1.11 |
| drop_0.1 | 46.31% | 48.46% | +2.16 |
| drop_0.2 | 38.58% | 42.68% | +4.10 |
| add_0.05 | 51.61% | 52.30% | +0.69 |
| add_0.1 | 48.52% | 49.67% | +1.15 |
| add_0.2 | 44.01% | 45.46% | +1.45 |
| rewire_0.05 | 48.03% | 49.44% | +1.41 |
| rewire_0.1 | 42.62% | 44.80% | +2.18 |
| rewire_0.2 | 34.99% | 37.42% | +2.43 |

## Validation-only ablation

| Profile | Mean clean validation accuracy | Mean noisy validation accuracy | Mean selection score | Eligible in every seed |
|---|---:|---:|---:|---|
| baseline | 54.37% | 43.29% | 48.83% | yes |
| mild_noise | 53.74% | 45.34% | 49.54% | False |
| mixed_noise | 53.61% | 45.55% | 49.58% | False |
| mixed_noise_feature_dropout | 52.12% | 43.93% | 48.02% | False |
| mixed_noise_local_features | 51.81% | 44.54% | 48.18% | False |
| light_noise | 54.02% | 45.03% | 49.53% | True |

## What changed

- Training mixes clean examples with corrupted examples: the light profile corrupts 25% of examples and the other profiles corrupt 50%. Each corrupted example deletes, adds, or replaces edges at the specified rate. Replacement preserves edge count where feasible but is not degree-preserving rewiring. Node IDs, room labels, and parent splits stay unchanged.
- All six structural features are recomputed from the corrupted graph. Corruption may fragment a component; it is not split or relabeled afterward. No clean-topology features are carried into corrupted examples.
- Five robustness profiles were tested with three training seeds each: light noise (25% corrupted examples at 5/10% edge rates), mild noise (50% at 5/10%), mixed noise (50% at 5/10/20%), mixed noise plus 20% input-feature dropout, and mixed noise using only degree, normalized degree, clustering, and leaf status. The light profile was added after early validation runs showed a clean-accuracy tradeoff, before any new test evaluation. Feature masks are persisted in checkpoint metadata and applied automatically by the model loader.
- Augmentation uses a reproducible nine-view bank per training component (one view per kind/rate), with independently sampled clean/noisy/view choices each epoch. This finite bank is not unlimited fresh corruption every epoch. Training and validation use separate random seeds.
- Checkpoints maximize the average of clean validation accuracy and pooled corrupted validation accuracy, subject to clean validation accuracy staying within one percentage point of its same-seed baseline. The profile is chosen by its three-seed mean, with eligibility required in every seed. Test graphs and generated-test labels never enter this selection.
- Architecture and optimization match the baseline: two GraphSAGE layers, width 16, 100 epochs, batch size 128, Adam LR 0.004, StepLR every 10 epochs with gamma 0.8. No geometry, zoning, door types, or output-derived semantic features are used.
- Evaluation reuses the exact previously saved generated graphs for all three generators and three sampling seeds. Baseline scores are reproduced and asserted against the earlier experiment. Both classifiers share topology-only alignments with three restarts.

## Limits

Generated graphs remain unconditioned samples, so room-label accuracy after reference-assisted alignment is an optimistic diagnostic rather than ground-truth reconstruction accuracy. Noise on labeled reference graphs preserves trustworthy node correspondence; labels are not fabricated for unpaired generated graphs.

This experiment changes GraphSAGE training, not GraphRNN weights. GraphRNN edge F1 and missing-node rates are therefore unchanged. Conditional 95% intervals use 5,000 paired parent-floorplan resamples with fixed generator/classifier/sampling seeds; they do not include uncertainty over new generator training runs or independent buildings. The test set has been used in previous development.

Artifacts: `validation_selection.json` stores every training/validation history and the frozen choice. `evaluation.json` stores generated-graph and controlled-corruption metrics and paired bootstrap results. Profile checkpoints are saved separately; historical checkpoints remain untouched.

## Selected checkpoints

All three seeds are exported from the validation-selected policy; none was chosen using test accuracy.

- [Seed 42](/Users/sujaijitta/Downloads/graphSAGE_MSD/results/topology_robustness/selected_seed_42.pt)
- [Seed 43](/Users/sujaijitta/Downloads/graphSAGE_MSD/results/topology_robustness/selected_seed_43.pt)
- [Seed 44](/Users/sujaijitta/Downloads/graphSAGE_MSD/results/topology_robustness/selected_seed_44.pt)
