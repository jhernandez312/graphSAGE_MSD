> Historical input-ordering version 1. On October 28, 2026, a component-loader bug was found that misassigned some labels and degree features to nodes. Component-based scores below require rerunning under corrected ordering. See [the diagnosis](../misclassification_diagnosis/RESULTS.md).

# Grouped-room accuracy diagnostic

Evaluation date: October 28, 2026.

All values rescore existing predictions; no model was retrained. The mappings were specified before calculating grouped scores and are not optimized against the confusion matrix.

## Explicit group definitions

- **original_9** (9 groups): Bedroom = Bedroom; Livingroom = Livingroom; Kitchen = Kitchen; Dining = Dining; Corridor = Corridor; Stairs = Stairs; Storeroom = Storeroom; Bathroom = Bathroom; Balcony = Balcony
- **conservative_7** (7 groups): Bedroom = Bedroom; Living/dining = Livingroom, Dining; Kitchen = Kitchen; Circulation = Corridor, Stairs; Storeroom = Storeroom; Bathroom = Bathroom; Balcony = Balcony
- **functional_5** (5 groups): Habitable = Bedroom, Livingroom, Dining; Kitchen = Kitchen; Bathroom/storage = Bathroom, Storeroom; Circulation = Corridor, Stairs; Balcony = Balcony
- **functional_4** (4 groups): Habitable = Bedroom, Livingroom, Dining; Service = Kitchen, Bathroom, Storeroom; Circulation = Corridor, Stairs; Balcony = Balcony

## Reference topology: selected robust GraphSAGE

| Label vocabulary | Accuracy | Macro-F1 | Training-majority baseline, same node coverage | Original mistakes now counted within group |
|---|---:|---:|---:|---:|
| original_9 | 55.89% | 43.04% | 25.66% | 0.00% |
| conservative_7 | 57.93% | 46.62% | 25.66% | 4.62% |
| functional_5 | 62.14% | 55.33% | 34.40% | 14.16% |
| functional_4 | 63.48% | 63.71% | 34.40% | 17.19% |

## Original GraphRNN: selected robust GraphSAGE

| Label vocabulary | Accuracy | Macro-F1 | Training-majority baseline, same node coverage | Original mistakes now counted within group |
|---|---:|---:|---:|---:|
| original_9 | 34.92% | 22.90% | 25.31% | 0.00% |
| conservative_7 | 36.47% | 25.94% | 25.31% | 2.38% |
| functional_5 | 41.13% | 33.74% | 33.95% | 9.54% |
| functional_4 | 43.25% | 41.45% | 33.95% | 12.79% |

## Component-trained GraphRNN: selected robust GraphSAGE

| Label vocabulary | Accuracy | Macro-F1 | Training-majority baseline, same node coverage | Original mistakes now counted within group |
|---|---:|---:|---:|---:|
| original_9 | 33.90% | 22.22% | 25.29% | 0.00% |
| conservative_7 | 35.29% | 25.52% | 25.29% | 2.10% |
| functional_5 | 39.67% | 32.92% | 33.93% | 8.73% |
| functional_4 | 42.09% | 40.54% | 33.93% | 12.39% |

## Interpretation and limits

The majority baseline chooses its group using training counts only, then always predicts that group. Generated-graph baselines have the same missing-node coverage as their corresponding generated samples; full-coverage majority scores are also stored in JSON.

Macro-F1 and balanced accuracy describe performance across groups; overall accuracy can rise substantially when broad groups dominate the dataset. The score increase from merging labels is an easier evaluation target, not an improvement in nine-class classification.

Scores average the same three classifier seeds and, for generated graphs, three sampling seeds. Missing generated nodes are retained as errors. This diagnostic maps the existing nine-class argmax to a group; it does not sum class probabilities by group.

Generated samples remain unpaired and their labels use reference-assisted topology alignment. Coarse grouping reduces label ambiguity but does not establish reconstruction accuracy. The JSON contains all confusion matrices, per-group scores, support, both classifiers, and all three generators.
