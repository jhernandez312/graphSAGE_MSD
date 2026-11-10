# Comprehensive floorplan-generation evaluation

## Scope and validity

The evaluation covers GraphRNN topology generation, GraphSAGE room labeling, their end-to-end interaction, and the current geometry capability. GraphRNN is unconditioned: it samples a plausible graph rather than reconstructing a particular input. Generated nodes have no identities, so paired results use reference-assisted topology alignment and are optimistic. GraphRNN emits no polygons, so geometric similarity cannot yet be scored.

## Main result

GraphSAGE reaches **55.27%** room accuracy on reference topology but only **32.27%** after GraphRNN generation and topology-only node alignment. Macro-F1 falls from **42.42%** to **21.09%**. The strict joint labeled-edge F1 is **16.80%**.

| Evaluation | Result | Meaning |
|---|---:|---|
| Reference-graph room accuracy | 55.27% | GraphSAGE classification ceiling in this test setup |
| Generated-graph room accuracy | 32.27% | End-to-end topology-aligned diagnostic |
| Generated-graph macro-F1 | 21.09% | Equal weighting across room classes |
| Best-aligned edge F1 | 72.36% | Optimistic topology overlap |
| Joint labeled-edge F1 | 16.80% | Correct edge and both endpoint room labels |
| Missing generated nodes | 4.68% | GraphRNN early termination/removal of isolates |
| Exact topology reconstructions | 0 / 800 | Exact adjacency after alignment |

## 1. Node generation

The references contain 24,310 nodes and GraphRNN produced 23,173, leaving 1,137 unmatched (4.68%). Node counts match exactly for 93.12% of floorplans. Paired node-count MAE is 1.421.

## 2. Connections and topology

Best-aligned edge precision is 72.70%, recall is 73.42%, and F1 is 72.36%. The mean normalized edit distance is 42.67%. These are optimistic because alignment uses the reference adjacency.

Local statistics match relatively well: degree JS divergence is 0.00363, clustering is 0.00165, and spectral divergence is 0.00952. Global paths differ more: shortest-path divergence is 0.11925.

The largest structural failure is connectivity: 100.00% of generated graphs are connected versus 53.75% of references.

## 3. Room labels on generated graphs

After GraphSAGE labels the generated topology, overall aligned room accuracy is 32.27%, mean floorplan accuracy is 33.57%, and macro-F1 is 21.09%. Accuracy among nodes that GraphRNN actually produced is 33.85%.

Mean room-count error is 2.142 rooms per class per floorplan, and aggregate room-distribution JS divergence is 0.05919 bits.

GraphSAGE predicts no Dining or Storeroom nodes on the generated graphs. Bedroom and Corridor are over-produced, while Livingroom and Kitchen are under-produced.

## 4. Joint semantic connections

When an edge counts as correct only if the reference edge exists and both endpoint room labels are correct, precision is 16.76%, recall is 16.84%, and F1 is 16.80%. Room-pair connection-distribution divergence is 0.12525 bits.

## 5. Does edge quality affect room accuracy?

In the actual generated-graph pipeline, edge F1 and room accuracy have Pearson r=0.576 and Spearman rho=0.530, a moderate positive relationship. In the controlled damage experiment, Pearson r=0.804, confirming that GraphSAGE strongly depends on correct edges when node identity is held fixed.

| GraphSAGE input | Node accuracy | Macro-F1 |
|---|---:|---:|
| Original reference edges | 55.27% | 42.42% |
| 25% edges removed | 38.22% | 27.75% |
| 50% edges removed | 24.26% | 18.44% |
| 75% edges removed | 13.69% | 10.61% |
| No edges | 6.20% | 1.30% |
| Random edges, same count | 15.16% | 10.29% |

## 6. Diversity and exact reconstruction

WL-hash uniqueness is 99.75%, and approximate novelty is 99.88%. High novelty means the model is not simply copying training-style topologies; it does not mean the samples are correct. No evaluated graph exactly reconstructed its aligned reference topology, and none reconstructed both topology and room labels.

## 7. Geometry

Geometry evaluation is unavailable because this GraphRNN produces adjacency matrices only. Polygon IoU, area error, centroid distance, width error, and length error require a geometry-generating stage. A spring-layout drawing is only a visualization of topology and must not be treated as floorplan geometry.

## Conclusion

The current system generates diverse graphs with plausible local degree and clustering patterns, but it is not an accurate reconstruction system. Its strongest failures are global connectivity, room-type balance, semantic edge correctness, and the complete absence of generated geometry. The end-to-end room-label score is substantially lower than GraphSAGE's reference-topology score, and no exact reconstruction occurred.
