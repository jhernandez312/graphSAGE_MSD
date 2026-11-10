"""Rescore saved room predictions under explicit coarser label vocabularies.

This changes the evaluation task, not model weights or predictions. Missing
generated nodes remain incorrect under every grouping. Existing fine-class
argmax predictions are mapped to groups; probabilities are not re-aggregated.
"""
import argparse
import json
import pathlib
import pickle

import numpy as np


ROOMS = ["Bedroom", "Livingroom", "Kitchen", "Dining", "Corridor", "Stairs", "Storeroom", "Bathroom", "Balcony"]
GROUPINGS = {
    "original_9": {name: [name] for name in ROOMS},
    "conservative_7": {"Bedroom": ["Bedroom"], "Living/dining": ["Livingroom", "Dining"],
                       "Kitchen": ["Kitchen"], "Circulation": ["Corridor", "Stairs"],
                       "Storeroom": ["Storeroom"], "Bathroom": ["Bathroom"], "Balcony": ["Balcony"]},
    "functional_5": {"Habitable": ["Bedroom", "Livingroom", "Dining"], "Kitchen": ["Kitchen"],
                     "Bathroom/storage": ["Bathroom", "Storeroom"],
                     "Circulation": ["Corridor", "Stairs"], "Balcony": ["Balcony"]},
    "functional_4": {"Habitable": ["Bedroom", "Livingroom", "Dining"],
                     "Service": ["Kitchen", "Bathroom", "Storeroom"],
                     "Circulation": ["Corridor", "Stairs"], "Balcony": ["Balcony"]},
}


def group_mapping(groups):
    flattened = [room for members in groups.values() for room in members]
    if sorted(flattened) != sorted(ROOMS) or any(not members for members in groups.values()):
        raise ValueError("Groups must partition all nine room names exactly once, with no empty group")
    return np.array([next(i for i, members in enumerate(groups.values()) if room in members) for room in ROOMS])


def grouped_metrics(confusion, groups, training_counts):
    confusion = np.asarray(confusion, dtype=np.int64)
    if confusion.shape not in [(9,9),(9,10)] or np.any(confusion < 0):
        raise ValueError("Expected a nonnegative 9x9 or 9x10 confusion matrix")
    mapping = group_mapping(groups)
    count = len(groups)
    grouped = np.zeros((count,count+1), dtype=np.int64)
    for target in range(9):
        for predicted in range(confusion.shape[1]):
            grouped[mapping[target], count if predicted == 9 else mapping[predicted]] += confusion[target,predicted]
    total = int(grouped.sum())
    if not total:
        raise ValueError("Cannot evaluate an empty confusion matrix")
    tp = np.diag(grouped[:,:count]).astype(float)
    support = grouped.sum(axis=1)
    predicted_count = grouped[:,:count].sum(axis=0)
    precision = np.divide(tp,predicted_count,out=np.zeros(count),where=predicted_count>0)
    recall = np.divide(tp,support,out=np.zeros(count),where=support>0)
    f1 = np.divide(2*precision*recall,precision+recall,out=np.zeros(count),where=precision+recall>0)
    train_group_counts = np.bincount(mapping,weights=training_counts,minlength=count)
    majority = int(train_group_counts.argmax())
    fine_correct = int(np.trace(confusion[:,:9]))
    recovered = int(tp.sum())-fine_correct
    return {"accuracy": float(tp.sum()/total), "macro_f1": float(f1[support>0].mean()),
            "balanced_accuracy": float(recall[support>0].mean()), "support": support.tolist(),
            "precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(),
            "confusion_matrix_with_missing_column": grouped.tolist(), "num_nodes": total,
            "missing_nodes": int(grouped[:,-1].sum()), "fine_correct_nodes": fine_correct,
            "additional_correct_after_grouping": recovered,
            "fraction_of_fine_errors_within_group": recovered/(total-fine_correct) if fine_correct<total else 0.0,
            "training_majority_group": list(groups)[majority],
            "majority_accuracy_full_coverage": float(support[majority]/total),
            "majority_accuracy_same_generated_coverage": float(grouped[majority,:count].sum()/total)}


def training_class_counts(data_root, manifest):
    counts = np.zeros(9,dtype=np.int64)
    for parent in manifest["train_parent_ids"]:
        with (data_root/"train/graph_in"/f"{parent}.pickle").open("rb") as stream:
            graph = pickle.load(stream)
        with (data_root/"train/graph_out"/f"{parent}.pickle").open("rb") as stream:
            labels = pickle.load(stream)
        for node in graph:
            label = labels.nodes[node].get("room_type",-1) if node in labels else -1
            if label in range(9):
                counts[int(label)] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=pathlib.Path,required=True)
    parser.add_argument("--evaluation",type=pathlib.Path,default=pathlib.Path("results/topology_robustness/evaluation.json"))
    parser.add_argument("--out-dir",type=pathlib.Path,default=pathlib.Path("results/grouped_room_evaluation"))
    parser.add_argument("--groups-json",type=pathlib.Path,help="Optional named group partitions, using exact room names")
    args = parser.parse_args()
    groups = json.loads(args.groups_json.read_text()) if args.groups_json else GROUPINGS
    for partition in groups.values():
        group_mapping(partition)
    source = json.loads(args.evaluation.read_text())
    manifest = json.loads(pathlib.Path("results/component_comparison/comparison.json").read_text())["manifest"]
    counts = training_class_counts(args.data_root,manifest)
    report = {"scope": "Post-hoc grouping of existing hard predictions, without retraining or selecting weights.",
              "source_input_ordering_version":source.get("input_ordering_version",1),
              "groups": groups, "training_room_counts": counts.tolist(), "runs": [],
              "limitations": ["Grouping mechanically makes a coarser task; higher scores do not mean the nine-class model improved.",
                              "Functional groupings are exploratory hypotheses, not universal room equivalences or groups optimized on confusion matrices.",
                              "Generated-label scores retain the original reference-assisted topology alignment; missing nodes remain errors."]}
    for run in source["runs"]:
        for grouping,partition in groups.items():
            metrics = grouped_metrics(run["metrics"]["confusion_matrix_with_missing_column"],partition,counts)
            report["runs"].append({"condition":run["generator"],"classifier":run["classifier"],
                                   "classifier_seed":run["classifier_seed"],"sampling_seed":run["sampling_seed"],
                                   "grouping":grouping,"metrics":metrics})
    for run in source["reference_test"]:
        if run["condition"] != "clean":
            continue
        for grouping,partition in groups.items():
            metrics = grouped_metrics(run["metrics"]["confusion_matrix"],partition,counts)
            report["runs"].append({"condition":"reference","classifier":run["classifier"],
                                   "classifier_seed":run["classifier_seed"],"grouping":grouping,"metrics":metrics})
    summary = {}
    keys = ["accuracy","macro_f1","balanced_accuracy","fraction_of_fine_errors_within_group",
            "majority_accuracy_full_coverage","majority_accuracy_same_generated_coverage"]
    for condition in ["reference","original","whole_graphs","components"]:
        for classifier in ["baseline","robust"]:
            for grouping in groups:
                rows = [r for r in report["runs"] if r["condition"]==condition and r["classifier"]==classifier and r["grouping"]==grouping]
                summary[f"{condition}/{classifier}/{grouping}"] = {
                    key:float(np.mean([r["metrics"][key] for r in rows])) for key in keys}
    report["summary"] = summary
    args.out_dir.mkdir(parents=True,exist_ok=True)
    (args.out_dir/"grouped_metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    lines = ["# Grouped-room accuracy diagnostic","","Evaluation date: October 28, 2026.","",
             "All values rescore existing predictions; no model was retrained. The mappings were specified before calculating grouped scores and are not optimized against the confusion matrix.","",
             "## Explicit group definitions",""]
    if source.get("input_ordering_version",1) == 1:
        lines[4:4] = ["Historical input-ordering version 1: some component labels and degree rows were misassigned. These grouped values rescore that historical evaluation and are not corrected-order results. See `results/misclassification_diagnosis/RESULTS.md`.", ""]
    for name,partition in groups.items():
        lines.append(f"- **{name}** ({len(partition)} groups): "+"; ".join(f"{label} = {', '.join(members)}" for label,members in partition.items()))
    for condition,title in [("reference","Reference topology"),("original","Original GraphRNN"),("components","Component-trained GraphRNN")]:
        lines += ["",f"## {title}: selected robust GraphSAGE","",
                  "| Label vocabulary | Accuracy | Macro-F1 | Training-majority baseline, same node coverage | Original mistakes now counted within group |",
                  "|---|---:|---:|---:|---:|"]
        for grouping in groups:
            s=summary[f"{condition}/robust/{grouping}"]
            lines.append(f"| {grouping} | {100*s['accuracy']:.2f}% | {100*s['macro_f1']:.2f}% | {100*s['majority_accuracy_same_generated_coverage']:.2f}% | {100*s['fraction_of_fine_errors_within_group']:.2f}% |")
    lines += ["","## Interpretation and limits","",
              "The majority baseline chooses its group using training counts only, then always predicts that group. Generated-graph baselines have the same missing-node coverage as their corresponding generated samples; full-coverage majority scores are also stored in JSON.","",
              "Macro-F1 and balanced accuracy describe performance across groups; overall accuracy can rise substantially when broad groups dominate the dataset. The score increase from merging labels is an easier evaluation target, not an improvement in nine-class classification.","",
              "Scores average the same three classifier seeds and, for generated graphs, three sampling seeds. Missing generated nodes are retained as errors. This diagnostic maps the existing nine-class argmax to a group; it does not sum class probabilities by group.","",
              "Generated samples remain unpaired and their labels use reference-assisted topology alignment. Coarse grouping reduces label ambiguity but does not establish reconstruction accuracy. The JSON contains all confusion matrices, per-group scores, support, both classifiers, and all three generators."]
    (args.out_dir/"RESULTS.md").write_text("\n".join(lines)+"\n")
    for condition in ["reference","original","components"]:
        print(condition,{g:round(100*summary[f'{condition}/robust/{g}']['accuracy'],2) for g in groups},flush=True)


if __name__=="__main__":
    main()
