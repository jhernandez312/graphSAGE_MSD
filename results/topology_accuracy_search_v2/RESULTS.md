# Topology-only accuracy search, corrected ordering

Date: October 28, 2026.

Exact accuracy requires the correct one of nine room labels. Tolerant accuracy additionally accepts Bedroom ↔ Livingroom; all other confusions remain errors. The same denominator includes missing generated nodes as errors.

All input features come from adjacency only. Every input connected component is processed independently. Training labels and feature rows use corrected numeric ordering (version 2).

**Observed tradeoff:** the generated-validation selection has the highest selected overall tolerant score on component GraphRNN samples (40.45%), but kitchen recall is only 0.40% and bathroom recall 1.53%. Fine-class macro F1 falls from 22.98% to 20.45%. Calibration favors Bedroom/Livingroom at the expense of other rooms. This is a higher overall score under the requested tolerance, not a fix for kitchen/bathroom identification. Keep this variant separate from the stronger reference-graph classifier.

## Validation-selected models

- **exact**: rich_deep, 3 model(s); validation selection score 62.73%.
- **tolerant**: rich_deep, 3 model(s); validation selection score 65.45%.
- **robust_tolerant**: rich_multi_noise, 3 model(s); validation selection score 58.78%.
- **generated_tolerant**: corrected_baseline_ensemble_calibrated_groups, 3 model(s); validation selection score 40.39%.

The search screened 12 approaches with seed 42, repeated the top two per validation objective with seeds 43/44, then compared individual models and probability ensembles on validation. All final selections were frozen before this evaluation. Earlier test analyses informed the hypotheses; these are development results and need a new external holdout for final generalization claims.

## Test accuracy

| Input | Classifier selected for | Exact | Bedroom/living tolerant | Macro F1 |
|---|---|---:|---:|---:|
| reference | corrected_baseline | 57.33% | 60.69% | 44.56% |
| reference | previous_robust | 57.20% | 60.59% | 43.77% |
| reference | exact | 61.46% | 64.43% | 52.23% |
| reference | tolerant | 61.46% | 64.43% | 52.23% |
| reference | robust_tolerant | 60.94% | 64.05% | 49.29% |
| reference | generated_tolerant | 53.99% | 57.86% | 36.99% |
| reference | generated_uncalibrated | 57.33% | 60.69% | 44.56% |
| drop_20pct | corrected_baseline | 39.77% | 43.73% | 28.16% |
| drop_20pct | previous_robust | 44.37% | 49.12% | 29.45% |
| drop_20pct | exact | 38.50% | 42.45% | 27.93% |
| drop_20pct | tolerant | 38.50% | 42.45% | 27.93% |
| drop_20pct | robust_tolerant | 49.14% | 52.49% | 35.78% |
| drop_20pct | generated_tolerant | 39.80% | 45.08% | 22.31% |
| drop_20pct | generated_uncalibrated | 39.77% | 43.73% | 28.16% |
| graphrnn_original | corrected_baseline | 35.77% | 39.46% | 23.89% |
| graphrnn_original | previous_robust | 36.07% | 39.71% | 23.62% |
| graphrnn_original | exact | 34.01% | 37.48% | 23.51% |
| graphrnn_original | tolerant | 34.01% | 37.48% | 23.51% |
| graphrnn_original | robust_tolerant | 35.07% | 38.68% | 23.65% |
| graphrnn_original | generated_tolerant | 36.86% | 41.46% | 21.10% |
| graphrnn_original | generated_uncalibrated | 35.77% | 39.46% | 23.89% |
| graphrnn_components | corrected_baseline | 34.60% | 37.98% | 22.98% |
| graphrnn_components | previous_robust | 34.96% | 38.26% | 22.75% |
| graphrnn_components | exact | 31.80% | 34.93% | 21.72% |
| graphrnn_components | tolerant | 31.80% | 34.93% | 21.72% |
| graphrnn_components | robust_tolerant | 33.35% | 36.61% | 22.10% |
| graphrnn_components | generated_tolerant | 36.00% | 40.45% | 20.45% |
| graphrnn_components | generated_uncalibrated | 34.60% | 37.98% | 22.98% |

The corrected baseline and previous robust model rows use equal-weight probability ensembles across seeds 42/43/44. Comparisons to the baseline therefore include the same opportunity to ensemble. The separate component-comparison report contains means of single-seed scores, which differ from ensemble scores.

## Validation screen (seed 42)

| Approach | Best exact validation | Best tolerant validation | Best clean/noisy tolerant average | Best generated validation tolerant |
|---|---:|---:|---:|---:|
| basic_balanced | 55.11% | 58.44% | 51.27% | 36.22% |
| basic_wide | 58.63% | 61.69% | 54.99% | 37.24% |
| rich_mlp | 58.48% | 61.60% | 52.73% | 36.41% |
| rich_sage | 60.80% | 63.65% | 55.33% | 36.59% |
| rich_deep | 62.57% | 65.20% | 56.07% | 36.22% |
| rich_multi | 61.89% | 64.72% | 55.30% | 34.93% |
| rich_balanced | 59.98% | 62.73% | 54.18% | 33.15% |
| rich_group | 61.33% | 64.08% | 55.58% | 35.15% |
| rich_noise | 60.78% | 63.75% | 58.22% | 36.39% |
| rich_multi_noise | 60.97% | 63.92% | 58.27% | 36.43% |
| rich_group_noise | 60.74% | 63.77% | 58.24% | 36.67% |
| basic_noise | 59.80% | 62.71% | 57.41% | 36.88% |

## Paired differences from corrected baseline ensemble

| Input / selection | Exact change, pp (95% interval) | Tolerant change, pp (95% interval) |
|---|---:|---:|
| reference/exact | +4.13 [+3.37, +4.88] | +3.74 [+2.97, +4.49] |
| reference/tolerant | +4.13 [+3.37, +4.88] | +3.74 [+2.97, +4.49] |
| reference/robust_tolerant | +3.61 [+2.94, +4.29] | +3.36 [+2.70, +4.03] |
| reference/generated_tolerant | -3.34 [-3.89, -2.80] | -2.83 [-3.38, -2.29] |
| drop_20pct/exact | -1.26 [-1.85, -0.71] | -1.28 [-1.84, -0.74] |
| drop_20pct/tolerant | -1.26 [-1.85, -0.71] | -1.28 [-1.84, -0.74] |
| drop_20pct/robust_tolerant | +9.37 [+8.74, +10.00] | +8.76 [+8.16, +9.39] |
| drop_20pct/generated_tolerant | +0.03 [-0.43, +0.52] | +1.35 [+0.86, +1.85] |
| graphrnn_original/exact | -1.76 [-2.05, -1.48] | -1.98 [-2.28, -1.70] |
| graphrnn_original/tolerant | -1.76 [-2.05, -1.48] | -1.98 [-2.28, -1.70] |
| graphrnn_original/robust_tolerant | -0.70 [-0.98, -0.43] | -0.78 [-1.07, -0.52] |
| graphrnn_original/generated_tolerant | +1.09 [+0.83, +1.33] | +2.00 [+1.74, +2.25] |
| graphrnn_components/exact | -2.79 [-3.11, -2.47] | -3.05 [-3.39, -2.72] |
| graphrnn_components/tolerant | -2.79 [-3.11, -2.47] | -3.05 [-3.39, -2.72] |
| graphrnn_components/robust_tolerant | -1.25 [-1.54, -0.94] | -1.37 [-1.68, -1.06] |
| graphrnn_components/generated_tolerant | +1.40 [+1.10, +1.69] | +2.47 [+2.16, +2.76] |

Intervals resample parents, conditional on these fitted models and fixed generator samples; they do not cover training, search, or alignment uncertainty.

## Exact recall by room

| Input | Room | Corrected baseline | Exact-selected | Generated-validation-selected |
|---|---|---:|---:|---:|
| reference | Bedroom | 78.6% | 79.2% | 91.0% |
| reference | Livingroom | 50.2% | 65.4% | 55.3% |
| reference | Kitchen | 18.1% | 30.1% | 0.3% |
| reference | Dining | 0.0% | 8.4% | 0.0% |
| reference | Corridor | 87.3% | 87.9% | 88.6% |
| reference | Stairs | 66.2% | 74.1% | 44.4% |
| reference | Storeroom | 1.0% | 10.5% | 0.0% |
| reference | Bathroom | 26.4% | 27.7% | 3.2% |
| reference | Balcony | 77.3% | 78.2% | 78.2% |
| graphrnn_components | Bedroom | 52.3% | 49.9% | 74.4% |
| graphrnn_components | Livingroom | 18.6% | 15.8% | 26.1% |
| graphrnn_components | Kitchen | 5.6% | 6.0% | 0.4% |
| graphrnn_components | Dining | 0.0% | 0.0% | 0.0% |
| graphrnn_components | Corridor | 72.8% | 66.9% | 66.0% |
| graphrnn_components | Stairs | 12.4% | 15.5% | 9.1% |
| graphrnn_components | Storeroom | 1.1% | 5.0% | 0.0% |
| graphrnn_components | Bathroom | 22.1% | 17.0% | 1.5% |
| graphrnn_components | Balcony | 30.0% | 24.8% | 33.3% |

## Interpretation

GraphRNN samples are unpaired generated graphs. Their reported room scores use supplied reference node counts and reference-assisted topology alignment, with three matching restarts. They are optimistic diagnostics, not reconstruction accuracy or proof of realistic room assignments. Alignment never uses room labels. The generator weights and cached samples are unchanged by this experiment.

The robust validation objective averages clean and controlled edge-corruption tolerant accuracy. It does not select on GraphRNN test scores. All structural features are recomputed after changing edges; original room identities and labels are preserved in controlled corruption.

Class balancing, capacity, structural features, aggregation, group-aware loss, and noise are alternative approaches; this is not a complete factorial causal ablation. The basic wider and balanced configurations also differ in optimizer schedule from the conventional baseline.

Deterministic topology-only predictions still cannot distinguish structurally identical rooms. Bedroom/living tolerance relaxes one such label distinction; it cannot excuse Bathroom → Bedroom or Kitchen → Bedroom.

The generated_tolerant selection additionally screens checkpoint policies using generated graphs for the 457 validation parents. It repeats the top two architectures with three seeds and compares their ensembles there. Generated validation sampling seeds (142/143) differ from test seeds (42/43/44). The component generator's training/validation parent manifest was verified against this split; the older original generator has no verified training-parent manifest in its checkpoint.

On the top three generated-validation candidates, the search also compares summing Bedroom/Livingroom probabilities before deciding a group, and fitting seven relative group logit offsets on generated validation. A winning combined group is emitted as its most likely fine label. These are genuine changes to the decision rule; exact and tolerant test scores both use the same emitted fine predictions. Offsets are frozen in the exported ensemble manifest. They never turn missing generated nodes into correct predictions.

Architecture references: [GraphSAGE paper](https://proceedings.neurips.cc/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html), [PyTorch Geometric aggregation documentation](https://pytorch-geometric.readthedocs.io/en/latest/modules/nn.html).
