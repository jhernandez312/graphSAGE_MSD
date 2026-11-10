# Why room types are misclassified

Diagnostic date: October 28, 2026.

The confusion matrix identifies which labels are mixed up; the following diagnostics investigate mechanisms using the fixed, topology-only robust classifier. Three-seed averages describe the confusion matrix; detailed node-level analysis uses the predesignated seed-42 checkpoint.

## Largest confusions on reference topology

| Actual room | Predicted room | Mean nodes | Fraction of actual class |
|---|---|---:|---:|
| Bathroom | Bedroom | 2734 | 66.8% |
| Kitchen | Bedroom | 1285 | 48.3% |
| Storeroom | Bedroom | 640 | 57.8% |
| Livingroom | Bedroom | 633 | 31.4% |
| Bedroom | Bathroom | 572 | 9.2% |
| Kitchen | Balcony | 549 | 20.6% |
| Balcony | Bedroom | 418 | 14.1% |
| Livingroom | Corridor | 368 | 18.2% |
| Bathroom | Balcony | 315 | 7.7% |
| Stairs | Corridor | 312 | 20.7% |

## Demonstrated topological ambiguity

There are **3549** groups containing **11377** test nodes with exchangeable topology and identical six-feature inputs, but different ground-truth room labels. These groups alone require at least **5698** errors (**23.44% of all test nodes**) for a deterministic permutation-equivariant classifier restricted to these inputs. This is a lower bound on ambiguity, not a complete upper bound on achievable accuracy.

Open twins share the same neighbors; closed twins share the same closed neighborhood. Swapping either kind preserves the graph and supplied features. Additional message-passing depth cannot distinguish the members of these particular groups without information breaking that symmetry.

## Training support and generalization (seed 42)

| Room | Training nodes | Training recall | Test recall | Test predictions |
|---|---:|---:|---:|---:|
| Bedroom | 32832 | 77.7% | 79.0% | 10805 |
| Livingroom | 10366 | 42.2% | 46.4% | 1415 |
| Kitchen | 13837 | 19.0% | 21.4% | 1123 |
| Dining | 382 | 0.0% | 0.0% | 0 |
| Corridor | 19987 | 85.9% | 88.2% | 4077 |
| Stairs | 7246 | 58.4% | 60.4% | 1261 |
| Storeroom | 5687 | 1.7% | 2.2% | 57 |
| Bathroom | 21803 | 22.4% | 20.9% | 2030 |
| Balcony | 15165 | 68.8% | 74.0% | 3542 |

Overall clean training accuracy is 54.44%; test accuracy is 55.98%. Poor recall on both partitions supports an unresolved learning/representation problem rather than attributing every failure to test-only generalization. Class imbalance is a plausible contributor, but its causal effect has not been isolated by retraining with class-balanced loss.

## Six-feature overlap diagnostic

For each wrong-label pair below, find the 15 closest training nodes using the six raw structural features standardized with training statistics. This measures feature overlap, not the full neighborhood representation used by GraphSAGE.

| Actual → predicted | Test nodes, seed 42 | Nearest-training-label fraction: actual | Nearest-training-label fraction: predicted |
|---|---:|---:|---:|
| Bathroom → Bedroom | 2720 | 31.2% | 38.5% |
| Kitchen → Bedroom | 1257 | 19.2% | 38.1% |
| Storeroom → Bedroom | 639 | 9.4% | 36.0% |
| Livingroom → Bedroom | 609 | 24.4% | 40.0% |
| Bedroom → Bathroom | 520 | 30.8% | 32.8% |
| Kitchen → Balcony | 498 | 29.3% | 36.4% |
| Balcony → Bedroom | 390 | 18.5% | 33.8% |
| Livingroom → Corridor | 367 | 35.5% | 54.0% |

## Changes on generated topology

| Generator | Room accuracy, seed 42 | Correct on reference → wrong after generation | Wrong on reference → correct after generation | Missing nodes |
|---|---:|---:|---:|---:|
| original | 34.84% | 6674 | 1535 | 461 |
| components | 33.76% | 7040 | 1638 | 519 |

Generated-node feature shifts and these label transitions combine topology changes with reference-assisted matching. They do not establish which individual edge caused a classification error or whether an unpaired generated room has an objectively correct reference label.

## Evidence versus inference

Demonstrated: the largest confusions, class-support/prediction imbalance, training-versus-test recall, mixed-label structural symmetries, and prediction changes on aligned generated topology. Suggested explanations: overlapping topology signatures, common-class preference, and distribution shift. The analysis does not uniquely identify optimizer, capacity, annotation quality, or causal edge contributions.

Artifacts: `confusion_matrix.png`, `symmetric_room_example.png`, and `analysis.json` with per-group identities, original node IDs, feature values, confidence summaries, and standardized feature shifts.
