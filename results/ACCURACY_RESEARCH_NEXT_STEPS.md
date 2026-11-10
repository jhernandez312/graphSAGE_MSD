# Accuracy testing and training: research and next steps

Research date: October 22, 2026. Scope: this repository's GraphSAGE room classifier and GraphRNN topology generator. This is a research plan, not a report of new training runs. Findings below come from source inspection, saved checkpoints, existing evaluation JSON, and the linked primary literature.

## Current evidence

| Saved result | Value | Interpretation |
|---|---:|---|
| Reference-topology node accuracy | 55.27% | Existing checkpoint, output-derived semantic features disabled |
| Reference-topology macro-F1 | 42.42% | Considerable imbalance across room classes |
| Output-derived-feature node accuracy | 74.11% | Inference-mismatched comparison; not the deployment baseline |
| Generated-topology aligned room accuracy | 32.27% | Reference-assisted diagnostic, not reconstruction accuracy |
| Generated-topology macro-F1 | 21.09% | Weak semantic performance after generation |
| Joint labeled-edge F1 | 16.80% | Requires both room labels and the connection to be correct |
| Generated/reference connected fraction | 100% / 53.75% | Substantial mismatch in graph coverage |
| Reference accuracy after 25% edge removal | 38.22% | Existing classifier is sensitive to topology errors |

Sources: `test_metrics.json`, `test_metrics_output_derived.json`, `end_to_end_evaluation.json`, `graphrnn_topology_evaluation.json`, and `connection_impact.json` in this directory. The classifier test contains 800 graphs and 24,310 nodes. The largest test class represents 25.66% of nodes; this is a descriptive test majority proportion, not a baseline fitted using training data.

Important corrections to the existing interpretation:

- 55.27% is the current checkpoint's measured baseline on reference graphs, not a theoretical accuracy ceiling.
- The 18.84 percentage-point difference between 74.11% and 55.27% comes from changing feature availability for the same checkpoint. It does not establish what a properly trained topology-only model can achieve.
- The checkpoint has 13 inputs: six structural and seven room-shape features, with semantic dropout 0.5. Its best validation accuracy was 73.89% at epoch 93. That validation score uses the training dataset's feature policy and is not directly comparable to the stricter test score.
- Novelty is currently measured against evaluation references, not the training corpus. The reported 99.88% cannot establish absence of training memorization. WL hashes are useful screens, not exact isomorphism proofs.
- Generation is requested with each reference graph's node count. Existing node-count results therefore measure retention under a supplied count, not learning the unconditional size distribution.

## First: make accuracy testing trustworthy

### 1. Freeze the task, splits, and permitted inputs

Document two separate tasks: room classification on supplied graphs, and generation of plausible new labeled graphs. A third task, reconstructing a particular floorplan, requires a meaningful input condition and a corresponding target.

Create one train/validation/test manifest shared by both models. Group floors or variants from the same building together when identifiers exist. Otherwise screen duplicates and near-duplicates across splits and record the limits of available metadata. Fit normalization, class weights, sampling distributions, and feature selection on training data only. Grouped validation is the appropriate pattern when samples share a source. [scikit-learn cross-validation documentation](https://scikit-learn.org/stable/modules/cross_validation.html)

Use validation for tuning and reserve the final test for a frozen comparison. The current training loop can print labeled test accuracy every epoch, although it selects the best checkpoint by validation when available. Remove that visibility from future selection runs. Because these 800 test graphs have already informed development, obtain a fresh grouped holdout if possible; otherwise disclose adaptive reuse.

Deliverable: immutable manifests, class mapping, data hashes, feature-policy description, and checkpoint/configuration identifiers.

### 2. Audit feature and node-selection leakage before interpreting accuracy

`MSDFloorplanGraphDataset` defaults to `use_output_semantics=True`; `msd_train.py` does not override it. Geometry can therefore fall back to `graph_out`, and door counts can use output room types. `evaluate_model.py` disables that behavior by default. Semantic dropout softens missing-feature exposure but does not make the two policies equivalent.

Run an invariance check: with `graph_in` fixed, changes to output attributes must not change model inputs. Check node IDs, retained nodes, edges, structural features, and semantic features, not just the seven semantic columns. For label-dependent filtering, test feature invariance separately from label extraction.

There is a second issue: the labeled loader uses `graph_out` membership and room types to select nodes, then computes features on the induced graph. Unlabeled inference does not have those labels. Establish whether inputs already contain only rooms. If they do not, define an input-only node-selection rule or retain input nodes for message passing and mask the supervised loss/metrics to labeled targets. Report target-label coverage and discarded-node counts. Turning off output semantics alone does not resolve this issue.

Evaluate these explicitly named conditions:

| Condition | Purpose |
|---|---|
| Existing checkpoint, strict features | Reproduce the saved 55.27% result after validating node-selection assumptions |
| Retrained topology-only model | Establish a clean baseline with identical train/inference features |
| Retrained input-geometry model | Measure value of geometry only if genuinely supplied at inference |
| Output-assisted features | Isolated diagnostic; excluded from model selection and headline results |

Deliverable: an availability audit and an inference-faithful baseline, with every retained feature traced to a deployment input.

### 3. Add uncertainty and error slices

Save per-node logits, predictions, targets, graph IDs, original node IDs, and per-graph confusion matrices. Report node accuracy, mean floorplan accuracy, macro-F1, balanced accuracy, per-class support/recall/F1, and confusion matrices with one fixed nine-class vocabulary. State how absent classes are handled.

Bootstrap entire floorplans, or buildings when metadata permits, to obtain 95% confidence intervals. Do not treat correlated nodes as independent observations. For model comparisons, resample the same groups and calculate paired metric differences. Distinguish this sampling uncertainty from variation across independently trained seeds.

Slice errors by graph size, connectivity, degree, presence of geometry, and room class. Prioritize Dining (107 test nodes, zero recall), Storeroom (2.89% recall), Kitchen (17.49%), and Bathroom (27.53%). Manually inspect a fixed validation sample of these failures for ambiguous labels and incorrect adjacency.

Run a training-fitted majority classifier, an MLP on the same inputs, and GraphSAGE under identical manifests. This determines whether message passing helps beyond feature statistics. The original room-classification paper reports roughly 80–81% on House-GAN; its dataset and input regime differ, so that number is not a valid target comparison for this Swiss setup. [Room Classification on Floor Plan Graphs](https://arxiv.org/abs/2108.05947)

Deliverable: a scorecard with intervals, class-level failures, and matched baselines.

### 4. Test robustness using controlled topology changes

Extend the existing connection-impact evaluation with repeated perturbation seeds and validation curves for 0%, 5%, 10%, 20%, and 30% edge deletion, addition, and degree-preserving rewiring. Preserve node identity, change both directions of undirected edges consistently, and recompute every topology-derived feature. Include isolated nodes and small components.

Keep reference topology, controlled corruptions, and actual generated graphs as distinct conditions. The existing topology-assisted generated-label score cannot be treated as a paired accuracy target for an unconditioned generator. Use perturbations to test the classifier's response to known edge errors while preserving legitimate node labels.

Optionally evaluate negative log-likelihood, Brier score, and calibration plots. Fit temperature scaling on validation data only. It can improve confidence calibration but ordinarily leaves argmax accuracy unchanged. [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)

### 5. Correct and strengthen generator evaluation

The Swiss loader in `ablation_GraphRNN/graph-rnn/data.py` keeps only connected graphs with 4–36 nodes. The sampler in `generate.py` stops on an all-zero adjacency row and removes isolated nodes. This represents a connected-graph regime and cannot cover the full disconnected reference distribution. Audit whether disconnected inputs are valid floorplans, preprocessing artifacts, or a mismatch in edge meaning before deciding the desired target.

Retain degree, clustering, motif, spectral, component-count, and path-distribution comparisons already implemented. Add:

- Connected-only and full-distribution scorecards, each with explicit sample counts and size ranges.
- Reference-versus-reference split comparisons to show the metric's finite-sample floor.
- At least five generation seeds with fixed sample sizes and uncertainty estimates; first reuse common reference sets across candidates.
- A supplied-node-count condition, clearly labeled, and a separate unconditional-size condition whose requested counts come from training data or a learned size model.
- Training-corpus novelty and duplicate checks. Confirm suspected hash matches with exact isomorphism where practical.
- Both per-graph and pooled statistics, since large graphs can dominate pooled histograms. Fix histogram limits and kernel settings using development data and report sensitivity.

Distribution comparisons are central to GraphRNN's original evaluation, and later research shows that graph metrics can be sensitive to design choices. Neither a small divergence nor high novelty alone demonstrates realistic floorplans. [GraphRNN](https://arxiv.org/abs/1802.08773), [Evaluation Metrics for Graph Generative Models](https://arxiv.org/abs/2106.01098)

Keep best-aligned edge F1 and generated-label agreement as secondary reference-assisted diagnostics. Topology symmetries can make semantic alignment ambiguous. Do not select a permutation using true labels. Geometry remains unscorable until a stage actually generates room geometry.

## Then: improve training in an ordered experiment sequence

The ranges below are proposed starting points, not settings proven to improve this dataset. Run screening experiments on validation data, then confirm finalists across five training seeds.

| Order | Experiment | Why it comes next | Evidence required to keep it |
|---|---|---|---|
| T0 | Retrain with `semantic_features=none` and validated input-only node handling | Removes the largest known feature-policy mismatch | Reproducible clean baseline and feature invariance |
| T1 | Unweighted versus class-balanced cross-entropy | Dining and Storeroom are poorly recovered | Better validation macro-F1 and rare-class recall, with acceptable node accuracy |
| T2 | Small width/LR/regularization search | Current width is fixed at 16 and capacity has not been fairly tuned | Consistent gain over T1 across seeds |
| T3 | Train on a mixture of clean and mildly corrupted graphs | Existing accuracy drops sharply with edge loss | Better robustness with an agreed clean-accuracy tolerance |
| T4 | Repair GraphRNN's target coverage and sequence representation | Current loader/sampler exclude valid disconnected structures if those are required | Better component/size distributions and no collapse in diversity |
| T5 | Tune generator window, schedule, and capacity | `m=12` truncates accessible predecessors; larger models cannot recover omitted edges | Lower validation distribution error and measured truncation reduction |
| T6 | Conditional or jointly labeled generation | Separate topology and label stages may lose semantic compatibility | Better constraint satisfaction and labeled-edge distributions under the same protocol |

### T0–T1: consistent inputs and room balance

First train a six-feature topology-only baseline. If real deployment geometry is available, train a separate model using only that input geometry and make missing-feature behavior explicit. The original GraphSAGE method learns from features and neighborhoods; changing the available feature distribution is material to its predictions. [GraphSAGE](https://arxiv.org/abs/1706.02216)

For imbalance, calculate counts from the training partition only. Compare unweighted cross-entropy with capped inverse-square-root weights and effective-number weights. Avoid combining aggressive oversampling and strong weighting initially. Effective-number weighting is a literature-supported candidate; its gains on image benchmarks do not guarantee floorplan gains. [Class-Balanced Loss](https://arxiv.org/abs/1901.05555)

Select by validation macro-F1 with a node-accuracy guardrail chosen before experiments, for example a maximum one-percentage-point loss when prioritizing room balance. Record an accuracy-versus-macro-F1 tradeoff table. This is a proposed project policy, not a statistical guarantee. Audit Dining labels before trying to compensate for them with loss weights.

### T2–T3: capacity, optimization, and edge robustness

Expose hidden width and training seed as arguments, persist architecture settings in checkpoints, and remove the hard-coded seed reset inside `Model.__init__` so different seeds actually change initialization. Checkpoint loading currently reconstructs the default width; update it alongside width experiments.

Start with widths 32/64/128, learning rates 0.001/0.003, dropout 0/0.2, weight decay 0/0.0001, and two message-passing layers. Use a small staged or random search rather than the full Cartesian product. Try one or three layers only after finding a stable width/LR combination. Fit feature scaling on training data; compare it as a separate ablation. Use early stopping with a fixed patience, best-validation-macro-F1 checkpointing, and complete configuration/seed logging.

For robustness, begin with clean graphs mixed with 5–15% edge deletion, then test modest additions or rewiring. Recompute the six structural features after augmentation, matching evaluation. Treat this as a controlled extension of DropEdge-style augmentation, not a guarantee of transfer to generated graphs. Preserve labels only for perturbations where the semantic task remains defensible. [DropEdge](https://arxiv.org/abs/1907.10903)

Do not fine-tune on arbitrarily paired generated graphs with reference labels: these samples lack ground-truth node correspondence. Structural information alone can also be ambiguous; more epochs cannot supply missing semantic information. GNN expressivity research motivates checking representational limits before large architecture searches. [How Powerful Are Graph Neural Networks?](https://arxiv.org/abs/1810.00826)

### T4–T5: generator representation before larger training runs

If disconnected graphs belong in the target, introduce an explicit stop token or node-count model separate from a zero-edge/component-start event, preserve valid isolated nodes, and train on the intended component distribution. Changing only the loader is insufficient. These sequence/target changes require retraining and a new model version. If deployment requires connected graphs, validate that choice with domain semantics and report coverage of excluded cases.

Measure the proportion of true edges falling outside the `m=12` BFS predecessor window across several training traversals. Compare 12/24/35 only if the observed data range supports those values; 35 covers all predecessors for the currently permitted maximum of 36 nodes. Increasing `m` changes input dimensions and requires retraining. Include truncation rate, runtime, and memory in the comparison.

The loaded 96,000-step checkpoint records LR milestones at 2,400 and 3,000. Audit the training implementation/logs to establish whether milestones count optimizer steps, epochs, or scheduler calls before interpreting that schedule. Then compare a later decay or plateau-based policy. Increase recurrent capacity only after representation and optimization checks, selecting by a fixed validation metric suite rather than final step count alone.

### T6: larger architectural work only after the above

If the objective is generating useful new floorplans, condition generation on intended room counts/types or other available design constraints. If the objective is reconstructing a supplied floorplan, define its input and target correspondence and adopt a conditional reconstruction task.

A model that generates categorical room labels and edges jointly is a reasonable later comparison: DiGress supports categorical node/edge generation and graph-level conditioning. It is a research alternative requiring a new pipeline, not a drop-in accuracy fix. [DiGress](https://arxiv.org/abs/2209.14734)

For geometric floorplans, add a geometry-generating stage and evaluate polygon validity, overlap, area, adjacency compatibility, and coverage. House-GAN provides a relevant precedent for producing room boxes from room-type/adjacency constraints. Its formulation should guide task design, not be assumed to transfer unchanged. [House-GAN](https://arxiv.org/abs/2003.06988)

## Practical execution order and completion criteria

1. Recover the raw paired graph data and building metadata; the README's sibling data path is absent in this workspace and checkpoint paths reference a Windows machine. Existing saved reports can be inspected, but full classification reproduction and data audits require those files.
2. Complete the split, feature-availability, and node-selection audits. Save the exact evaluation contract before model tuning.
3. Reproduce the old checkpoint under that contract, then run T0 and T1. Keep historical results distinct if the corrected protocol changes the evaluated node population.
4. Run a small T2 screening search, then T3. Confirm finalists with five genuinely independent training seeds on the same split; assess split sensitivity separately with grouped validation folds if data volume permits.
5. Audit graph semantics and generator truncation, then run T4/T5 against the corrected distribution evaluation. Keep classifier and generator ablations separate before testing their combination.
6. Freeze finalists and evaluate the final holdout once. Report paired group-bootstrap differences where comparisons share targets, seed variation, class-level results, robustness, and generator distribution/coverage metrics. Avoid promising an 80% or 90% outcome before evidence exists.

The first implementation should therefore improve the evaluation contract and establish a clean training baseline. Larger models and longer runs become useful experiments once those results are comparable.
