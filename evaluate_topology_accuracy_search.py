"""Test frozen validation selections on reference and cached GraphRNN graphs."""
import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from torch_geometric.loader import DataLoader

from evaluate_generated_floorplans import topology_alignment
from msd_dataset import MSDFloorplanGraphDataset, ROOM_NAMES
from topology_accuracy_model import (ROOM_GROUP, structural_features, load_topology_classifier,
                                     decode_probabilities)
from topology_augmentation import data_graph, rebuild_topology, perturb_graph
from visualize_inference import load_model


def metrics_from_predictions(items, predictions, permutations=None):
    confusion = np.zeros((9,10), dtype=np.int64)
    parents = {}
    groups = ROOM_GROUP.numpy()
    for index, (data, pred) in enumerate(zip(items,predictions)):
        target = data.y.numpy()
        padded = np.full(len(target), -1, dtype=np.int64)
        padded[:min(len(pred),len(target))] = pred[:len(target)]
        aligned = padded[permutations[index]] if permutations is not None else padded
        np.add.at(confusion,(target,np.where(aligned < 0,9,aligned)),1)
        present = aligned >= 0
        exact = int(np.sum(aligned == target))
        tolerant = int(np.sum(groups[aligned[present]] == groups[target[present]]))
        counts = parents.setdefault(str(int(data.graph_id)),[0,0,0])
        counts[0] += exact
        counts[1] += tolerant
        counts[2] += len(target)
    total = confusion.sum()
    tp = np.diag(confusion[:,:9])
    f1 = np.divide(2*tp,confusion.sum(1)+confusion[:,:9].sum(0),
                   out=np.zeros(9),where=(confusion.sum(1)+confusion[:,:9].sum(0))>0)
    recall = np.divide(tp,confusion.sum(1),out=np.zeros(9),where=confusion.sum(1)>0)
    return {"exact":float(tp.sum()/total),
            "tolerant":float(sum(v[1] for v in parents.values())/total),
            "macro_f1":float(f1.mean()), "recall":recall.tolist(),
            "missing_fraction":float(confusion[:,-1].sum()/total),
            "num_nodes":int(total), "confusion_matrix_with_missing_column":confusion.tolist(),
            "parent_counts":parents}


@torch.no_grad()
def predict_ensemble(paths, rich_items, enhanced=True, decision_policy="fine", group_logit_bias=None):
    all_prob = []
    for path in paths:
        if enhanced:
            model, saved = load_topology_classifier(path)
            recipe = saved["config"]["recipe"]
        else:
            model, saved = load_model(path,torch.device("cpu"))
            recipe = "basic"
        chunks = []
        for batch in DataLoader(rich_items,batch_size=256):
            x = batch.x if recipe == "rich" else batch.x[:,:6]
            chunks.append(model(x,batch.edge_index).softmax(1))
        all_prob.append(torch.cat(chunks))
    predictions = decode_probabilities(torch.stack(all_prob).mean(0),decision_policy,group_logit_bias).numpy()
    lengths = [d.num_nodes for d in rich_items]
    return np.split(predictions,np.cumsum(lengths)[:-1])


def enrich(items):
    result = []
    for data in items:
        d = data.clone()
        d.x = structural_features(data_graph(data),"rich")
        result.append(d)
    return result


def parent_interval(a,b):
    ids = sorted(a)
    assert ids == sorted(b)
    av,bv = np.array([a[k] for k in ids]),np.array([b[k] for k in ids])
    assert np.array_equal(av[:,2],bv[:,2])
    rng = np.random.default_rng(20261030)
    picks = rng.integers(0,len(ids),size=(3000,len(ids)))
    result = {}
    for index,name in [(0,"exact"),(1,"tolerant")]:
        delta = (bv[:,index]-av[:,index])
        draws = delta[picks].sum(1)/av[picks,2].sum(1)*100
        result[name] = {"delta_pp":float(delta.sum()/av[:,2].sum()*100),
                        "parent_bootstrap_95_interval_pp":np.quantile(draws,[.025,.975]).tolist()}
    return result


def combine_parents(rows):
    result = {}
    for row in rows:
        for parent, counts in row["metrics"]["parent_counts"].items():
            old = result.setdefault(parent,[0,0,0])
            for i in range(3):
                old[i] += counts[i]
    return result


def write_report(report,search,out):
    summary = {}
    for condition in dict.fromkeys(r["condition"] for r in report["runs"]):
        for classifier in report["classifiers"]:
            rows = [r for r in report["runs"] if r["condition"]==condition and r["classifier"]==classifier]
            if rows:
                summary[f"{condition}/{classifier}"] = {key:float(np.mean([r["metrics"][key] for r in rows]))
                    for key in ["exact","tolerant","macro_f1","missing_fraction"]}
    report["summary"] = summary
    report["paired_comparisons"] = {}
    # Partial checkpoints can contain two sampling seeds for one classifier and
    # one for another. Compute paired intervals once all runs are complete.
    paired_conditions=(dict.fromkeys(r["condition"] for r in report["runs"])
                       if report.get("complete") else [])
    for condition in paired_conditions:
        baseline = [r for r in report["runs"] if r["condition"]==condition and r["classifier"]=="corrected_baseline"]
        for name in search["selected"]:
            rows = [r for r in report["runs"] if r["condition"]==condition and r["classifier"]==name]
            if baseline and rows:
                report["paired_comparisons"][condition+"/"+name] = parent_interval(combine_parents(baseline),combine_parents(rows))
    (out/"evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    lines = ["# Topology-only accuracy search, corrected ordering", "", "Date: October 28, 2026.", "",
        "Exact accuracy requires the correct one of nine room labels. Tolerant accuracy additionally accepts Bedroom ↔ Livingroom; all other confusions remain errors. The same denominator includes missing generated nodes as errors.", "",
        "All input features come from adjacency only. Every input connected component is processed independently. Training labels and feature rows use corrected numeric ordering (version 2).", "",
        "## Validation-selected models", ""]
    if report.get("complete"):
        base=summary["graphrnn_components/corrected_baseline"]
        best=summary["graphrnn_components/generated_tolerant"]
        selected_rows=[r for r in report["runs"] if r["condition"]=="graphrnn_components" and r["classifier"]=="generated_tolerant"]
        kitchen=float(np.mean([r["metrics"]["recall"][2] for r in selected_rows]))
        bathroom=float(np.mean([r["metrics"]["recall"][7] for r in selected_rows]))
        lines[8:8]=[
            f"**Observed tradeoff:** the generated-validation selection has the highest selected overall tolerant score on component GraphRNN samples ({best['tolerant']*100:.2f}%), but kitchen recall is only {kitchen*100:.2f}% and bathroom recall {bathroom*100:.2f}%. Fine-class macro F1 falls from {base['macro_f1']*100:.2f}% to {best['macro_f1']*100:.2f}%. Calibration favors Bedroom/Livingroom at the expense of other rooms. This is a higher overall score under the requested tolerance, not a fix for kitchen/bathroom identification. Keep this variant separate from the stronger reference-graph classifier.", ""]
    for objective,selected in search["selected"].items():
        lines.append(f"- **{objective}**: {selected['name']}, {len(selected['checkpoints'])} model(s); validation selection score {selected['selection_score']*100:.2f}%.")
    lines += ["", "The search screened 12 approaches with seed 42, repeated the top two per validation objective with seeds 43/44, then compared individual models and probability ensembles on validation. All final selections were frozen before this evaluation. Earlier test analyses informed the hypotheses; these are development results and need a new external holdout for final generalization claims.", "",
              "## Test accuracy", "", "| Input | Classifier selected for | Exact | Bedroom/living tolerant | Macro F1 |", "|---|---|---:|---:|---:|"]
    for key,values in summary.items():
        condition,classifier = key.split("/")
        lines.append(f"| {condition} | {classifier} | {values['exact']*100:.2f}% | {values['tolerant']*100:.2f}% | {values['macro_f1']*100:.2f}% |")
    lines += ["", "The corrected baseline and previous robust model rows use equal-weight probability ensembles across seeds 42/43/44. Comparisons to the baseline therefore include the same opportunity to ensemble. The separate component-comparison report contains means of single-seed scores, which differ from ensemble scores.", "",
              "## Validation screen (seed 42)", "", "| Approach | Best exact validation | Best tolerant validation | Best clean/noisy tolerant average | Best generated validation tolerant |", "|---|---:|---:|---:|---:|"]
    for run in search["runs"]:
        if run["seed"]==42:
            v = run["best_validation"]
            gen=[r["validation"]["tolerant"] for r in search["generated_validation_screen"] if r["candidate"]==run["candidate"]]
            lines.append(f"| {run['candidate']} | {v['exact']*100:.2f}% | {v['tolerant']*100:.2f}% | {v['robust_tolerant']*100:.2f}% | {max(gen)*100:.2f}% |")
    lines += ["", "## Paired differences from corrected baseline ensemble", "", "| Input / selection | Exact change, pp (95% interval) | Tolerant change, pp (95% interval) |", "|---|---:|---:|"]
    for key,values in report["paired_comparisons"].items():
        cells=[]
        for metric in ["exact","tolerant"]:
            v=values[metric]; lo,hi=v["parent_bootstrap_95_interval_pp"]
            cells.append(f"{v['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        lines.append(f"| {key} | {' | '.join(cells)} |")
    lines += ["", "Intervals resample parents, conditional on these fitted models and fixed generator samples; they do not cover training, search, or alignment uncertainty.", "",
        "## Exact recall by room", "",
        "| Input | Room | Corrected baseline | Exact-selected | Generated-validation-selected |", "|---|---|---:|---:|---:|"]
    for condition in ["reference","graphrnn_components"]:
        recalls={}
        for classifier in ["corrected_baseline","exact","generated_tolerant"]:
            rows=[r for r in report["runs"] if r["condition"]==condition and r["classifier"]==classifier]
            if rows:
                cm=np.array([r["metrics"]["confusion_matrix_with_missing_column"] for r in rows]).sum(0)
                recalls[classifier]=np.diag(cm[:,:9])/cm.sum(1).clip(1)
        if len(recalls)==3:
            for i,room in enumerate(ROOM_NAMES[:9]):
                values=" | ".join(f"{recalls[c][i]*100:.1f}%" for c in ["corrected_baseline","exact","generated_tolerant"])
                lines.append(f"| {condition} | {room} | {values} |")
    lines += ["", "## Interpretation", "",
        "GraphRNN samples are unpaired generated graphs. Their reported room scores use supplied reference node counts and reference-assisted topology alignment, with three matching restarts. They are optimistic diagnostics, not reconstruction accuracy or proof of realistic room assignments. Alignment never uses room labels. The generator weights and cached samples are unchanged by this experiment.", "",
        "The robust validation objective averages clean and controlled edge-corruption tolerant accuracy. It does not select on GraphRNN test scores. All structural features are recomputed after changing edges; original room identities and labels are preserved in controlled corruption.", "",
        "Class balancing, capacity, structural features, aggregation, group-aware loss, and noise are alternative approaches; this is not a complete factorial causal ablation. The basic wider and balanced configurations also differ in optimizer schedule from the conventional baseline.", "",
        "Deterministic topology-only predictions still cannot distinguish structurally identical rooms. Bedroom/living tolerance relaxes one such label distinction; it cannot excuse Bathroom → Bedroom or Kitchen → Bedroom.", "",
        "The generated_tolerant selection additionally screens checkpoint policies using generated graphs for the 457 validation parents. It repeats the top two architectures with three seeds and compares their ensembles there. Generated validation sampling seeds (142/143) differ from test seeds (42/43/44). The component generator's training/validation parent manifest was verified against this split; the older original generator has no verified training-parent manifest in its checkpoint.", "",
        "On the top three generated-validation candidates, the search also compares summing Bedroom/Livingroom probabilities before deciding a group, and fitting seven relative group logit offsets on generated validation. A winning combined group is emitted as its most likely fine label. These are genuine changes to the decision rule; exact and tolerant test scores both use the same emitted fine predictions. Offsets are frozen in the exported ensemble manifest. They never turn missing generated nodes into correct predictions.", "",
        "Architecture references: [GraphSAGE paper](https://proceedings.neurips.cc/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html), [PyTorch Geometric aggregation documentation](https://pytorch-geometric.readthedocs.io/en/latest/modules/nn.html).", ""]
    (out/"RESULTS.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",type=Path,default=Path("results/topology_accuracy_search_v2"))
    parser.add_argument("--generated-dir",type=Path,default=Path("results/generated_component_experiment"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    search=json.loads((args.out_dir/"search.json").read_text())
    assert search.get("selection_frozen") and search["input_ordering_version"]==2
    assert search.get("generated_validation_selection_complete"), "Finish generated-validation selection before opening test data"
    root=Path(search["data_root"])
    ds=MSDFloorplanGraphDataset(str(root/"test/graph_in"),str(root/"test/graph_out"),
                               use_output_semantics=False,split_components=True)
    items=list(ds)
    test_ids=set(ds.graph_ids)
    assert not test_ids.intersection(search["manifest"]["train_parent_ids"]+search["manifest"]["validation_parent_ids"])
    classifiers={"corrected_baseline":([f"results/component_comparison_v2/components_seed_{s}.pt" for s in [42,43,44]],False),
                 "previous_robust":([f"results/topology_robustness/selected_seed_{s}.pt" for s in [42,43,44]],False)}
    classifiers.update({name:(selected["checkpoints"],True) for name,selected in search["selected"].items()})
    generated_selection=search["selected"]["generated_tolerant"]
    if generated_selection.get("decision_policy"):
        classifiers["generated_uncalibrated"]=(generated_selection["checkpoints"],True)
    report={"input_ordering_version":2,"allowed_equivalence":[["Bedroom","Livingroom"]],
            "selection_frozen":search["selected"],"classifiers":{k:v[0] for k,v in classifiers.items()},
            "runs":[],"test_data_used_for_this_selection":False}
    evaluation_path=args.out_dir/"evaluation.json"
    if evaluation_path.exists():
        previous=json.loads(evaluation_path.read_text())
        assert previous["selection_frozen"]==report["selection_frozen"]
        report=previous

    def evaluate(condition,inputs,permutations=None,sampling_seed=None):
        for name,(paths,enhanced) in classifiers.items():
            if any(r["condition"]==condition and r["classifier"]==name and r.get("sampling_seed")==sampling_seed for r in report["runs"]):
                continue
            policy=search["selected"].get(name,{})
            prediction=predict_ensemble(paths,inputs,enhanced,policy.get("decision_policy","fine"),
                                        policy.get("group_logit_bias"))
            metrics=metrics_from_predictions(items,prediction,permutations)
            report["runs"].append({"condition":condition,"classifier":name,
                                   "sampling_seed":sampling_seed,"metrics":metrics})
            write_report(report,search,args.out_dir)
            print(f"{condition} sample={sampling_seed} {name}: exact={metrics['exact']:.5f} tolerant={metrics['tolerant']:.5f}",flush=True)

    evaluate("reference",enrich(items))
    references=[data_graph(d) for d in items]
    # Paired robustness check: topology changed, identities retained.
    rng=np.random.default_rng(20261031)
    noisy=[]
    for data,graph in zip(items,references):
        noisy.append(rebuild_topology(data,perturb_graph(graph,"drop",.2,rng)))
    evaluate("drop_20pct",enrich(noisy))
    for generator in ["original","components"]:
        for seed in [42,43,44]:
            cache_path=args.out_dir/f"evaluation_inputs_{generator}_{seed}.pt"
            if cache_path.exists():
                payload=torch.load(cache_path,weights_only=False)
                inputs,permutations=payload["inputs"],payload["permutations"]
            else:
                cache=torch.load(args.generated_dir/f"samples_{generator}_{seed}.pt",weights_only=True)
                assert cache["parent_ids"]==ds.sample_graph_ids
                assert cache["component_ids"]==[int(d.component_id) for d in items]
                inputs,permutations=[],[]
                for i,(data,reference,adj) in enumerate(zip(items,references,cache["adjacencies"])):
                    graph=nx.from_numpy_array(adj.numpy())
                    alignment=topology_alignment(reference,graph,3,100000+seed+i*17)
                    permutations.append(alignment["permutation"])
                    from torch_geometric.data import Data
                    edges=list(graph.edges())+[(v,u) for u,v in graph.edges()]
                    edges=torch.tensor(edges,dtype=torch.long).t().contiguous() if edges else torch.empty((2,0),dtype=torch.long)
                    inputs.append(Data(x=structural_features(graph,"rich"),edge_index=edges))
                torch.save({"inputs":inputs,"permutations":permutations},cache_path)
            evaluate("graphrnn_"+generator,inputs,permutations,seed)
    report["complete"]=True
    write_report(report,search,args.out_dir)


if __name__=="__main__":
    main()
