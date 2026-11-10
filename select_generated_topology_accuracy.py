"""Select a GraphRNN-facing classifier using generated VALIDATION graphs only.

Room scoring remains a reference-assisted alignment diagnostic. No generated
labels are used for training; all GraphSAGE fitting uses labeled input graphs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from evaluate_generated_floorplans import graph_rnn_generate, topology_alignment
from run_generated_component_experiment import generate_references
from search_topology_accuracy import CANDIDATES, train_one
from topology_accuracy_model import (ROOM_GROUP, structural_features, load_topology_classifier,
                                     decode_probabilities)
from topology_augmentation import data_graph


def prepare_generated_validation(out, banks):
    path=out/"generated_validation_v2.pt"
    if path.exists():
        return torch.load(path,weights_only=False)
    validation=banks["validation"]
    references=[data_graph(d) for d in validation]
    conditions=[]
    for generator,seed,checkpoint in [
        ("original",142,"ablation_GraphRNN/graph-rnn/configs/checkpoints/checkpoint-96000.pth"),
        ("components",143,"results/generated_component_experiment/generator_components_seed_42/best.pt")]:
        saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
        if "manifest" in saved:
            assert saved["manifest"]["train_parent_ids"]==banks["manifest"]["train_parent_ids"]
            assert saved["manifest"]["validation_parent_ids"]==banks["manifest"]["validation_parent_ids"]
        models=graph_rnn_generate.load_model_from_config(Path(checkpoint))
        generated=generate_references(references,models,seed)
        inputs,permutations=[],[]
        for i,(reference,graph) in enumerate(zip(references,generated)):
            alignment=topology_alignment(reference,graph,3,100000+seed+i*17)
            permutations.append(alignment["permutation"])
            edges=list(graph.edges())+[(v,u) for u,v in graph.edges()]
            edge_index=torch.tensor(edges,dtype=torch.long).t().contiguous() if edges else torch.empty((2,0),dtype=torch.long)
            inputs.append(Data(x=structural_features(graph,"rich"),edge_index=edge_index))
        conditions.append({"generator":generator,"sampling_seed":seed,"inputs":inputs,
                           "permutations":permutations})
        print(f"Prepared generated validation {generator}: {len(inputs)} components",flush=True)
    result={"conditions":conditions,"reference_lengths":[d.num_nodes for d in validation],
            "target":torch.cat([d.y for d in validation]),"manifest":banks["manifest"]}
    torch.save(result,path)
    return result


@torch.no_grad()
def aligned_probabilities(checkpoint, validation):
    model,saved=load_topology_classifier(checkpoint)
    recipe=saved["config"]["recipe"]
    result=[]
    for condition in validation["conditions"]:
        chunks=[]
        for batch in DataLoader(condition["inputs"],batch_size=256):
            x=batch.x if recipe=="rich" else batch.x[:,:6]
            chunks.append(model(x,batch.edge_index).softmax(1))
        flat=torch.cat(chunks)
        lengths=[d.num_nodes for d in condition["inputs"]]
        probabilities=torch.split(flat,lengths)
        aligned=[]
        for n,p,permutation in zip(validation["reference_lengths"],probabilities,condition["permutations"]):
            # Missing nodes have a fixed sentinel probability. They remain
            # wrong even when averaging classifiers or accepting room groups.
            padded=torch.zeros(n,10)
            padded[:,9]=1
            retained=min(n,len(p))
            padded[:retained,:9]=p[:retained]
            padded[:retained,9]=0
            aligned.append(padded[permutation])
        result.append(torch.cat(aligned))
    return torch.cat(result)


def generated_scores(prob,validation,decision_policy="fine",group_logit_bias=None):
    target=validation["target"].repeat(len(validation["conditions"]))
    prediction=decode_probabilities(prob,decision_policy,group_logit_bias)
    mapping=torch.cat([ROOM_GROUP,torch.tensor([-1])])
    return {"exact":float((prediction==target).float().mean()),
            "tolerant":float((mapping[prediction]==mapping[target]).float().mean())}


def calibrate_groups(prob,validation):
    """Fit seven relative offsets on generated validation, never on test data."""
    target=ROOM_GROUP[validation["target"]].repeat(len(validation["conditions"]))
    grouped=torch.stack([prob[:,:9][:,ROOM_GROUP==i].sum(1) for i in range(8)],1)
    logp=grouped.clamp_min(1e-12).log()
    present=prob[:,:9].sum(1)>0
    bias=torch.zeros(8)

    def correct(offset):
        return int((((logp+offset).argmax(1)==target)&present).sum())

    best=correct(bias)
    # Group zero is the fixed reference. The small deterministic grid avoids
    # a high-capacity calibrator fitting individual validation examples.
    for steps in [[-1.5,-1,-.5,0,.5,1,1.5],[-.25,0,.25],[-.1,0,.1]]:
        for index in range(1,8):
            anchor=bias.clone()
            best_bias=bias.clone()
            for delta in steps:
                trial=anchor.clone()
                trial[index]+=delta
                score=correct(trial)
                if score>best:
                    best,best_bias=score,trial
            bias=best_bias
    return bias.tolist()


def refine_reference_choices(search):
    """Compare all saved checkpoint policies on each reference objective."""
    choices=list(search["validation_ensembles"])
    for run in search["runs"]:
        for policy,path in run["checkpoints"].items():
            saved=torch.load(path,map_location="cpu",weights_only=False)
            v=saved["validation"]
            choices.append({"name":f"{run['candidate']}_seed_{run['seed']}",
                            "checkpoint_policy":policy,"checkpoints":[path],
                            "clean":v["clean"],"noise":v["noise"]})
    for objective in ["exact","tolerant","robust_tolerant"]:
        def value(item):
            if objective=="robust_tolerant":
                return .5*(item["clean"]["tolerant"]+item["noise"]["tolerant"])
            return item["clean"][objective]
        best=max(choices,key=value)
        search["selected"][objective]={**best,"objective":objective,"selection_score":value(best)}
    search["reference_policy_cross_comparison_complete"]=True


def export_selection(search,out):
    for objective,selected in search["selected"].items():
        destination=out/f"selected_{objective}"
        destination.mkdir(exist_ok=True)
        originals=list(selected.get("source_checkpoints",selected["checkpoints"]))
        exported=[]
        for index,source in enumerate(originals):
            target=destination/f"member_{index}.pt"
            if Path(source).resolve()!=target.resolve():
                shutil.copy2(source,target)
            exported.append(str(target.resolve()))
        selected["source_checkpoints"]=originals
        selected["checkpoints"]=exported
        (destination/"ensemble.json").write_text(json.dumps({
            "selection_frozen":True,"selected":{objective:selected},
            "allowed_equivalence":[["Bedroom","Livingroom"]],
            "input_ordering_version":2,"topology_only":True},indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",type=Path,default=Path("results/topology_accuracy_search_v2"))
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--screen-only",action="store_true")
    parser.add_argument("--train-shortlist-only",action="store_true")
    parser.add_argument("--refresh-reference-selection",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    banks=torch.load(args.out_dir/"training_data_v2.pt",weights_only=False)
    validation=prepare_generated_validation(args.out_dir,banks)
    if args.prepare_only:
        return
    search_path=args.out_dir/"search.json"
    search=json.loads(search_path.read_text())
    assert search.get("selection_frozen") or args.screen_only or args.train_shortlist_only
    if search.get("generated_validation_selection_complete"):
        if args.refresh_reference_selection:
            if (args.out_dir/"evaluation.json").exists():
                raise ValueError("Reference selection must remain frozen after test evaluation")
            refine_reference_choices(search)
            export_selection(search,args.out_dir)
            search_path.write_text(json.dumps(search,indent=2)+"\n")
        print("Generated validation selection already frozen",flush=True)
        return
    if (args.out_dir/"evaluation.json").exists():
        raise ValueError("Do not change model selection after opening the test evaluation")
    probability_cache={}

    def get(path):
        if path not in probability_cache:
            digest=hashlib.sha256(Path(path).read_bytes()).hexdigest()
            cache_path=args.out_dir/f"generated_validation_prob_{Path(path).stem}.pt"
            cached=torch.load(cache_path,weights_only=True) if cache_path.exists() else None
            if cached is not None and cached["checkpoint_sha256"]==digest:
                probability_cache[path]=cached["probabilities"]
            else:
                probability_cache[path]=aligned_probabilities(path,validation)
                torch.save({"checkpoint_sha256":digest,"probabilities":probability_cache[path]},cache_path)
        return probability_cache[path]

    screened=[]
    for run in search["runs"]:
        if run["seed"]!=42:
            continue
        for checkpoint_objective,path in run["checkpoints"].items():
            score=generated_scores(get(path),validation)
            screened.append({"candidate":run["candidate"],"checkpoint_objective":checkpoint_objective,
                              "checkpoints":[path],"validation":score})
    ranked=sorted(screened,key=lambda r:r["validation"]["tolerant"],reverse=True)
    if args.screen_only:
        (args.out_dir/"generated_validation_screen.json").write_text(json.dumps(ranked,indent=2)+"\n")
        for row in ranked[:5]:
            print(row,flush=True)
        return
    names=[]
    for row in ranked:
        if row["candidate"] not in names:
            names.append(row["candidate"])
        if len(names)==2:
            break
    print("Generated-validation shortlist:",names,flush=True)
    if args.train_shortlist_only:
        for name in names:
            for seed in [43,44]:
                train_one(name,CANDIDATES[name],seed,banks,args.out_dir,search["epochs"])
        return
    for name in names:
        for seed in [43,44]:
            if not any(r["candidate"]==name and r["seed"]==seed for r in search["runs"]):
                run=train_one(name,CANDIDATES[name],seed,banks,args.out_dir,search["epochs"])
                search["runs"].append(run)
                search_path.write_text(json.dumps(search,indent=2)+"\n")
    choices=[]
    for row in screened:
        choices.append({"objective":"generated_tolerant","name":row["candidate"]+"_seed_42_"+row["checkpoint_objective"],
                        "checkpoints":row["checkpoints"],"selection_score":row["validation"]["tolerant"],
                        "generated_validation":row["validation"]})
    for run in search["runs"]:
        if run["seed"]==42:
            continue
        for objective,path in run["checkpoints"].items():
            score=generated_scores(get(path),validation)
            choices.append({"objective":"generated_tolerant",
                            "name":f"{run['candidate']}_seed_{run['seed']}_{objective}",
                            "checkpoints":[path],"selection_score":score["tolerant"],
                            "generated_validation":score})
    ensembles=[]
    for name in names:
        for objective in ["exact","tolerant","robust_tolerant"]:
            paths=[r["checkpoints"][objective] for r in search["runs"] if r["candidate"]==name]
            p=torch.stack([get(path) for path in paths]).mean(0)
            score=generated_scores(p,validation)
            item={"objective":"generated_tolerant","name":name+"_ensemble_"+objective,
                  "checkpoints":paths,"selection_score":score["tolerant"],"generated_validation":score}
            choices.append(item)
            ensembles.append((item,p))
    # One mixed-architecture ensemble: choose checkpoint policy for each
    # architecture on generated validation, then average their probabilities.
    top_by_name=[max([r for r in ensembles if r[0]["name"].startswith(name+"_ensemble_")],
                     key=lambda r:r[0]["selection_score"]) for name in names]
    p=torch.stack([p for _,p in top_by_name]).mean(0)
    score=generated_scores(p,validation)
    choices.append({"objective":"generated_tolerant","name":"generated_top_two_architectures",
                    "checkpoints":sum([r["checkpoints"] for r,_ in top_by_name],[]),
                    "selection_score":score["tolerant"],"generated_validation":score})
    baseline_paths=[str(Path(f"results/component_comparison_v2/components_seed_{seed}.pt").resolve())
                    for seed in [42,43,44]]
    for label,paths in [("corrected_baseline_ensemble",baseline_paths)]+[
            (f"corrected_baseline_seed_{seed}",[path]) for seed,path in zip([42,43,44],baseline_paths)]:
        p=torch.stack([get(path) for path in paths]).mean(0)
        score=generated_scores(p,validation)
        choices.append({"objective":"generated_tolerant","name":label,
                        "checkpoints":paths,"selection_score":score["tolerant"],
                        "generated_validation":score})
    # Decoder selection and a small prior calibration are additional validation
    # approaches. Fine accuracy is still reported using the emitted fine labels.
    for item in sorted(choices,key=lambda r:r["selection_score"],reverse=True)[:3]:
        p=torch.stack([get(path) for path in item["checkpoints"]]).mean(0)
        for calibrated in [False,True]:
            bias=calibrate_groups(p,validation) if calibrated else None
            score=generated_scores(p,validation,"group_sum",bias)
            choices.append({"objective":"generated_tolerant",
                            "name":item["name"]+("_calibrated_groups" if calibrated else "_group_decoder"),
                            "checkpoints":list(item["checkpoints"]),"decision_policy":"group_sum",
                            "group_logit_bias":bias,"selection_score":score["tolerant"],
                            "generated_validation":score})
    search["generated_validation_screen"]=screened
    search["generated_validation_choices"]=choices
    search["generated_validation_protocol"]={"parent_partition":"validation only",
        "generators":[{"generator":c["generator"],"sampling_seed":c["sampling_seed"]} for c in validation["conditions"]],
        "alignment":"3 FAQ restarts using topology only; supplied node counts; missing nodes count as errors",
        "selection":"screen all seed-42 policies; repeat top 2 architectures with seeds 43/44; compare policies and ensembles on generated validation tolerant accuracy"}
    search["selected"]["generated_tolerant"]=max(choices,key=lambda r:r["selection_score"])
    refine_reference_choices(search)
    export_selection(search,args.out_dir)
    search["generated_validation_selection_complete"]=True
    search_path.write_text(json.dumps(search,indent=2)+"\n")
    print("SELECTED generated_tolerant",search["selected"]["generated_tolerant"],flush=True)


if __name__=="__main__":
    main()
