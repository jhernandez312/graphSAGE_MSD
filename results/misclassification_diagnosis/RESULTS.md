# Why room types are misclassified

Diagnostic date: October 28, 2026.

The confusion matrix identifies which labels are mixed up; the following diagnostics investigate mechanisms using the fixed, topology-only robust classifier. Three-seed averages describe the confusion matrix; detailed node-level analysis uses the predesignated seed-42 checkpoint.

## Largest confusions on reference topology

| Actual room | Predicted room | Mean nodes | Fraction of actual class |
|---|---|---:|---:|
| Bathroom | Bedroom | 2749 | 67.2% |
| Kitchen | Bedroom | 1258 | 47.3% |
| Livingroom | Bedroom | 632 | 31.3% |
| Storeroom | Bedroom | 623 | 56.3% |
| Kitchen | Balcony | 584 | 22.0% |
| Bedroom | Bathroom | 532 | 8.5% |
| Livingroom | Corridor | 350 | 17.4% |
| Balcony | Bedroom | 340 | 11.5% |
| Stairs | Corridor | 331 | 21.9% |
| Bathroom | Balcony | 317 | 7.7% |

## Confirmed loader ordering defect

An induced component graph can iterate through nodes in a different order from its contiguous numeric IDs. The legacy loader built degree/leaf rows and target labels in iteration order, while edge_index and other feature columns used numeric IDs. This attached some labels and degree features to the wrong nodes.

| Supplied partition | Nodes with misassigned labels | Nodes with misassigned degrees | Total nodes |
|---|---:|---:|---:|
| train | 8931 | 6239 | 141031 |
| test | 1086 | 721 | 24310 |

The loader now constructs all target and feature rows in numeric node-ID order (input ordering version 2). The current checkpoints were trained with version 1; weights were not retrained for this diagnosis. All confusion, symmetry, and node-level results in this report were regenerated with corrected ordering.

For frozen seed-42 weights, corrected reference accuracy is **57.04%**, versus **55.98%** under legacy ordering. This changes the evaluation inputs and targets and must not be presented as a training gain. Historical component-based comparisons require rerunning under the corrected policy.

## Demonstrated topological ambiguity

There are **3613** groups containing **11669** test nodes with exchangeable topology and identical six-feature inputs, but different ground-truth room labels. These groups alone require at least **5838** errors (**24.01% of all test nodes**) for a deterministic permutation-equivariant classifier restricted to these inputs. This implies a loose ceiling of **75.99%** on this fixed test set for that model/input class; additional ambiguities can lower it further. It is not a forecast of attainable accuracy.

Open twins share the same neighbors; closed twins share the same closed neighborhood. Swapping either kind preserves the graph and supplied features. Additional message-passing depth cannot distinguish the members of these particular groups without information breaking that symmetry.

## Training support and generalization (seed 42)

| Room | Training nodes | Training recall | Test recall | Test predictions |
|---|---:|---:|---:|---:|
| Bedroom | 32832 | 79.0% | 80.3% | 10763 |
| Livingroom | 10366 | 43.4% | 47.2% | 1393 |
| Kitchen | 13837 | 19.9% | 21.8% | 1117 |
| Dining | 382 | 0.0% | 0.0% | 0 |
| Corridor | 19987 | 86.6% | 88.9% | 4092 |
| Stairs | 7246 | 63.4% | 63.7% | 1309 |
| Storeroom | 5687 | 1.7% | 2.2% | 57 |
| Bathroom | 21803 | 22.8% | 20.8% | 1965 |
| Balcony | 15165 | 72.9% | 76.8% | 3614 |

Overall clean training accuracy is 55.94%; test accuracy is 57.04%. Poor recall on both partitions supports an unresolved learning/representation problem rather than attributing every failure to test-only generalization. Class imbalance is a plausible contributor, but its causal effect has not been isolated by retraining with class-balanced loss.

## Six-feature overlap diagnostic

For each wrong-label pair below, find the 15 closest training nodes using the six raw structural features standardized with training statistics. This measures feature overlap, not the full neighborhood representation used by GraphSAGE.

| Actual → predicted | Test nodes, seed 42 | Nearest-training-label fraction: actual | Nearest-training-label fraction: predicted |
|---|---:|---:|---:|
| Bathroom → Bedroom | 2750 | 31.9% | 39.2% |
| Kitchen → Bedroom | 1236 | 17.9% | 39.5% |
| Livingroom → Bedroom | 613 | 25.4% | 40.7% |
| Storeroom → Bedroom | 625 | 9.2% | 36.3% |
| Kitchen → Balcony | 525 | 30.5% | 39.1% |
| Bedroom → Bathroom | 485 | 30.2% | 34.4% |
| Livingroom → Corridor | 349 | 35.6% | 55.4% |
| Balcony → Bedroom | 326 | 19.6% | 33.6% |

## Changes on generated topology

| Generator | Room accuracy, seed 42 | Correct on reference → wrong after generation | Wrong on reference → correct after generation | Missing nodes |
|---|---:|---:|---:|---:|
| original | 35.80% | 6640 | 1477 | 461 |
| components | 34.73% | 7007 | 1583 | 519 |

Generated-node feature shifts and these label transitions combine topology changes with reference-assisted matching. They do not establish which individual edge caused a classification error or whether an unpaired generated room has an objectively correct reference label.

## Evidence versus inference

Demonstrated: the largest confusions, class-support/prediction imbalance, training-versus-test recall, mixed-label structural symmetries, and prediction changes on aligned generated topology. Suggested explanations: overlapping topology signatures, common-class preference, and distribution shift. The analysis does not uniquely identify optimizer, capacity, annotation quality, or causal edge contributions.

Artifacts: `confusion_matrix.png`, `symmetric_room_example.png`, and `analysis.json` with per-group identities, original node IDs, feature values, confidence summaries, and standardized feature shifts.

## Verification

All 28 regression tests passed, including sparse-component ordering, zoning rows, and structural-twin checks. A full corrected-loader audit found zero label-row or degree-row mismatches across all 141,031 supplied training nodes and 24,310 test nodes. See `corrected_order_audit.json`. No model was retrained or promoted during this diagnosis.
