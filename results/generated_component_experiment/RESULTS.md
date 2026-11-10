> Historical input-ordering version 1. On October 28, 2026, a component-loader bug was found that misassigned some labels and degree features to nodes. Component-based scores below require rerunning under corrected ordering. See [the diagnosis](../misclassification_diagnosis/RESULTS.md).

# GraphRNN → GraphSAGE component experiment

Experiment date: October 22, 2026.

## Main matched result

With both generators evaluated on the same reference components, retraining the component pipeline changed room-label accuracy from **33.15%** to **33.75%** (**+0.60 percentage points**). The paired parent-bootstrap interval is **[+0.27, +0.93] points**.

These scores measure GraphSAGE predictions on GraphRNN-generated topology after reference-assisted topology matching. They are optimistic diagnostics; generated nodes do not have independently observed ground-truth room labels.

## Conditions evaluated on identical components

| GraphRNN | GraphSAGE | Room accuracy | Macro-F1 | Joint labeled-edge F1 | Aligned edge F1 | Missing nodes |
|---|---|---:|---:|---:|---:|---:|
| original | original | 33.89% | 22.79% | 17.66% | 71.99% | 1.59% |
| original | whole_graphs | 34.56% | 22.87% | 18.36% | 71.99% | 1.59% |
| original | components | 34.79% | 23.16% | 18.53% | 71.99% | 1.59% |
| components | original | 32.79% | 21.93% | 16.42% | 71.36% | 1.59% |
| components | whole_graphs | 33.47% | 21.97% | 17.01% | 71.36% | 1.59% |
| components | components | 33.75% | 22.30% | 17.28% | 71.36% | 1.59% |
| whole_graphs | original | 32.40% | 21.55% | 16.51% | 71.21% | 2.53% |
| whole_graphs | whole_graphs | 33.15% | 21.57% | 17.20% | 71.21% | 2.53% |
| whole_graphs | components | 33.40% | 21.83% | 17.34% | 71.21% | 2.53% |

## Original whole-floorplan pipeline

Rerunning the original 96,000-step GraphRNN with the original GraphSAGE on whole floorplans gave **32.37%** accuracy averaged over three generation seeds (historical saved score: 32.27%). The new component pipeline gave **33.75%**, a descriptive change of **+1.39 points**.

That operational comparison changes reference decomposition, available component-size information, generator training, and classifier training. It cannot attribute the full change to GraphRNN retraining. The matched table and fixed-classifier comparison isolate those factors more closely.

## Paired comparisons

| Comparison | Accuracy change, points | Conditional 95% interval |
|---|---:|---:|
| matched_retrained_pipeline | +0.60 | [+0.27, +0.93] |
| generator_change_classifier_fixed | +0.36 | [+0.04, +0.68] |
| component_generator_vs_original_classifier_fixed | -1.04 | [-1.43, -0.65] |
| original_pipeline_to_component_pipeline | +1.39 | [+0.84, +1.92] |
| reference_component_preprocessing_only | +1.52 | [+0.98, +2.07] |

## Interpretation

The component pipeline gains 0.60 points over the equally trained whole-graph control, but the original generator with the same component-trained GraphSAGE averages **34.79%**. Replacing that generator with the new component model changes accuracy by **-1.04 points**. This run does not support replacing the historical generator checkpoint.

The new generator had 10,000 training steps versus 96,000 for the historical checkpoint. Both new controls had equal optimizer-step budgets, not equal numbers of passes through their datasets: component expansion provides more examples. These results establish the outcome of this bounded experiment; they do not establish the best achievable component-generator accuracy after longer training or across multiple generator training seeds.

## Training and evaluation protocol

- Both new GraphRNN models were trained from scratch for 10,000 optimizer steps, with training seed 42, batch size 32, the same 4-layer architecture, predecessor window m=12, Adam LR 0.003, and LR reductions at steps 2,400 and 3,000. This is a bounded matched experiment, not a replication of the historical 96,000-step training run.
- Generator checkpoints were selected by masked validation adjacency negative log-likelihood, with no room-label or test-based checkpoint selection. Real predecessor positions are supervised; sequence and adjacency padding are masked. The trainer uses shifted graph and edge inputs for teacher forcing.
- Both generators use the saved GraphSAGE parent split: 4,115 training parents and 457 validation parents. Connected-whole-graph filtering yields 2,328 training examples; component expansion yields 6,550 non-singleton training examples. Components from the same parent never cross this split.
- The existing maximum training size of 36 nodes is preserved. Component training excludes 304 larger examples and handles 313 singletons deterministically through the requested node count rather than an edge loss. Validation has 745 non-singleton components versus 253 connected-whole-graph examples. Their validation loss values are not directly comparable because the validation example populations differ.
- The new GraphSAGE checkpoints are the existing matched topology-only models, trained on labeled reference graphs for 100 epochs with seeds 42, 43, and 44. GraphSAGE is applied to generated graphs at evaluation; it is not trained with fabricated generated-node labels.
- Test coverage is 800 parents, 1386 components, 24310 room nodes, and 69 singleton components in every matched condition. 43 test components exceed the generator training size limit; they are retained in evaluation.
- Three generation seeds (42, 43, 44) are reused across all generators, with independent streams per requested size and batch chunk. Generated graph files are cached and reused across classifiers. There is no cherry-picking generated samples.
- The requested node count is taken from each reference component (or whole reference in the contextual baseline). This experiment does not test an unconditional learned size distribution. Three topology-only alignment restarts use fixed seeds and never use room labels.
- Uncertainty uses 5,000 paired resamples of the same 800 parent floorplans. It is conditional on one GraphRNN training seed and the fixed classifier/sampling seeds; it does not establish reproducibility across generator training seeds or independent buildings. Test data was already used for development.

## Validation and artifacts

Five regression tests passed: adjacency encoding round trip, loss-mask counting and gradients through both RNNs, padded-row invariance, batch-one sampling parity with the existing sampler, and singleton/missing-node alignment. Existing component regression tests also remain available.

The training code follows the graph-level and edge-level teacher-forcing structure in the [original GraphRNN implementation](https://github.com/snap-stanford/GraphRNN/blob/master/train.py), adapted to this repository's architecture and explicitly masked loss.

`comparison.json` contains every condition, checkpoint configuration, metrics, per-component correctness, and bootstrap comparisons. `samples_*.pt` caches all generated adjacencies with parent/component IDs. Generator subdirectories contain `best.pt`, `last.pt`, split manifests, and validation histories. Original checkpoints remain untouched.

Reproduction commands are documented in the project README. No model was selected or promoted using test accuracy.
