"""Explain room confusions with topology, training support, and matched examples.

This is an exploratory diagnostic of fixed models, not a causal attribution
method or a model-selection procedure. Generated-node correspondences remain
reference-assisted. No weights or label vocabularies are changed.
"""
import argparse
import json
import pathlib
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch_geometric.loader import DataLoader

from evaluate_generated_floorplans import generated_data, topology_alignment
from msd_dataset import MSDFloorplanGraphDataset, ROOM_NAMES
from topology_augmentation import data_graph
from visualize_inference import load_model


FEATURES = ["degree","normalized_degree","clustering","betweenness","pagerank","is_leaf"]


@torch.no_grad()
def predict(model, items):
    result = []
    for batch in DataLoader(items,batch_size=128):
        probabilities = model(batch.x,batch.edge_index).softmax(1)
        for i in range(batch.num_graphs):
            values = probabilities[batch.batch==i]
            result.append({"prediction":values.argmax(1).numpy(),"confidence":values.max(1).values.numpy()})
    return result


def confusion(target,prediction):
    return np.bincount(target*9+prediction,minlength=81).reshape(9,9)


def symmetric_groups(graph, features):
    """Open/closed twins with identical supplied features are exchangeable.

    Swapping such nodes preserves every edge and input feature. A permutation-
    equivariant topology-only classifier cannot assign distinct labels to them.
    """
    result=[];used=set()
    for closed in [False,True]:
        groups=defaultdict(list)
        for node in graph:
            neighbors=set(graph.neighbors(node))
            if closed: neighbors.add(node)
            groups[(tuple(sorted(neighbors)),tuple(features[node]))].append(node)
        for nodes in groups.values():
            if len(nodes)>1 and not used.intersection(nodes):
                result.append({"nodes":nodes,"kind":"closed_twins" if closed else "open_twins"})
                used.update(nodes)
    return result


def per_class_stats(target,prediction,features):
    matrix=confusion(target,prediction)
    result=[]
    for label,name in enumerate(ROOM_NAMES[:9]):
        mask=target==label; size=int(mask.sum())
        result.append({"room":name,"support":size,"predicted_count":int((prediction==label).sum()),
                       "recall":float(matrix[label,label]/size) if size else None,
                       "leaf_fraction":float(features[mask,5].mean()) if size else None,
                       "degree_median":float(np.median(features[mask,0])) if size else None,
                       "mean_features":features[mask].mean(0).tolist() if size else None})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=pathlib.Path,required=True)
    parser.add_argument("--out-dir",type=pathlib.Path,default=pathlib.Path("results/misclassification_diagnosis"))
    args=parser.parse_args()
    torch.set_num_threads(1);args.out_dir.mkdir(parents=True,exist_ok=True)
    model,config=load_model("results/topology_robustness/selected_seed_42.pt",torch.device("cpu"))
    manifest=json.loads(pathlib.Path("results/component_comparison/comparison.json").read_text())["manifest"]
    def dataset(split):
        return MSDFloorplanGraphDataset(str(args.data_root/split/"graph_in"),str(args.data_root/split/"graph_out"),
                                       split_components=True,semantic_features="none",use_output_semantics=False)
    test_ds=dataset("test");test=list(test_ds);test_predictions=predict(model,test)
    target=np.concatenate([d.y.numpy() for d in test])
    predicted=np.concatenate([r["prediction"] for r in test_predictions])
    features=np.concatenate([d.x.numpy() for d in test]);confidence=np.concatenate([r["confidence"] for r in test_predictions])
    matrices=[confusion(target,predicted)]
    for seed in [43,44]:
        other,_=load_model(f"results/topology_robustness/selected_seed_{seed}.pt",torch.device("cpu"))
        other_pred=np.concatenate([r["prediction"] for r in predict(other,test)])
        matrices.append(confusion(target,other_pred))
    average_confusion=np.mean(matrices,axis=0)
    support=average_confusion.sum(1)
    pairs=sorted([(float(average_confusion[i,j]),i,j) for i in range(9) for j in range(9) if i!=j],reverse=True)
    top_pairs=[{"actual":ROOM_NAMES[i],"predicted":ROOM_NAMES[j],"mean_nodes":count,
                "fraction_of_actual_class":float(count/support[i])} for count,i,j in pairs[:12]]
    twins=[];ambiguous_nodes=set();unavoidable=0;offset=0;examples=[]
    for index,(data,result) in enumerate(zip(test,test_predictions)):
        graph=data_graph(data)
        for group in symmetric_groups(graph,data.x.numpy()):
            nodes=group["nodes"];labels=data.y[nodes].numpy()
            counts=np.bincount(labels,minlength=9)
            if np.count_nonzero(counts)>1:
                lower_bound=len(nodes)-int(counts.max());unavoidable+=lower_bound
                ambiguous_nodes.update(offset+node for node in nodes)
                record={"parent_graph_id":int(data.graph_id.item()),"component_id":int(data.component_id.item()),
                        "kind":group["kind"],"nodes":nodes,"original_node_ids":data.original_node_ids[nodes].tolist(),
                        "true_labels":[ROOM_NAMES[label] for label in labels],
                        "predicted_labels":[ROOM_NAMES[label] for label in result["prediction"][nodes]],
                        "identical_feature_vector":data.x[nodes[0]].tolist(),"component_nodes":len(graph),
                        "unavoidable_errors_in_group":lower_bound}
                twins.append(record)
                if any(result["prediction"][nodes]!=labels):
                    priority=(int(0 in labels and 7 in labels),int(4<=len(graph)<=18),-len(graph))
                    examples.append((priority,index,record))
        offset+=data.num_nodes
    report={"scope":"Fixed-model exploratory error diagnosis; three-seed average confusions and seed-42 node-level analysis.",
            "input_ordering_version":test_ds.input_ordering_version,
            "checkpoint_training_input_ordering_version":config.get("input_ordering_version",1),
            "top_confusions":top_pairs,"three_seed_mean_confusion":average_confusion.tolist(),
            "representative_seed":42,"reference_accuracy":float(np.mean(target==predicted)),
            "test_class_statistics":per_class_stats(target,predicted,features),
            "confidence_correct":float(confidence[target==predicted].mean()),
            "confidence_wrong":float(confidence[target!=predicted].mean()),
            "symmetry":{"mixed_label_twin_groups":len(twins),"nodes_in_mixed_label_twin_groups":len(ambiguous_nodes),
                        "unavoidable_errors_from_these_groups":unavoidable,
                        "unavoidable_error_fraction_lower_bound":unavoidable/len(target),
                        "actual_errors_in_these_groups":int(sum(target[i]!=predicted[i] for i in ambiguous_nodes)),
                        "groups":twins}}
    audit_path=args.out_dir/"legacy_order_audit.json"
    if audit_path.exists(): report["legacy_order_audit"]=json.loads(audit_path.read_text())
    legacy_path=args.out_dir/"analysis_legacy_order.json"
    if legacy_path.exists():
        report["legacy_order_selected_seed42_accuracy"]=json.loads(legacy_path.read_text())["reference_accuracy"]
    print(f"Test scored: {len(target)} nodes; {len(twins)} mixed-label symmetric groups.",flush=True)
    train_ds=dataset("train");parents=set(manifest["train_parent_ids"]);train=[]
    for i,parent in enumerate(train_ds.sample_graph_ids):
        if parent in parents: train.append(train_ds[i])
        if i and i%1000==0:print(f"Loaded {i}/{len(train_ds)} training component indices",flush=True)
    train_predictions=predict(model,train)
    train_target=np.concatenate([d.y.numpy() for d in train]);train_pred=np.concatenate([r["prediction"] for r in train_predictions])
    train_features=np.concatenate([d.x.numpy() for d in train])
    report["training_class_statistics"]=per_class_stats(train_target,train_pred,train_features)
    report["training_accuracy"]=float(np.mean(train_target==train_pred))
    scale=np.maximum(train_features.std(0),1e-6);center=train_features.mean(0)
    nearest=cKDTree((train_features-center)/scale).query((features-center)/scale,k=15,workers=1)[1]
    neighbor_labels=train_target[nearest]
    overlaps=[]
    for pair in top_pairs[:8]:
        a=ROOM_NAMES.index(pair["actual"]);b=ROOM_NAMES.index(pair["predicted"])
        mask=(target==a)&(predicted==b)
        if not mask.any():continue
        overlaps.append({"actual":pair["actual"],"predicted":pair["predicted"],"seed42_nodes":int(mask.sum()),
                         "mean_true_class_fraction_among_15_feature_neighbors":float((neighbor_labels[mask]==a).mean()),
                         "mean_predicted_class_fraction_among_15_feature_neighbors":float((neighbor_labels[mask]==b).mean())})
    report["raw_feature_overlap_diagnostic"]=overlaps
    report["generated_changes"]={}
    for generator in ["original","components"]:
        cache=torch.load(f"results/generated_component_experiment/samples_{generator}_42.pt",weights_only=True)
        assert cache["parent_ids"]==test_ds.sample_graph_ids
        graphs=[nx.from_numpy_array(a.numpy()) for a in cache["adjacencies"]]
        generated=[generated_data(g,6,0) for g in graphs];gp=predict(model,generated)
        transitions=defaultdict(int);feature_deltas=[];flipped_deltas=[];aligned_correct=[]
        for i,(data,clean,payload,gdata,graph) in enumerate(zip(test,test_predictions,gp,generated,graphs)):
            aligned=topology_alignment(data_graph(data),graph,3,100000+42+i*17)
            permutation=aligned["permutation"]
            p=np.full(data.num_nodes,-1,dtype=int);p[:len(payload["prediction"])]=payload["prediction"]
            p=p[permutation];correct=p==data.y.numpy();old_correct=clean["prediction"]==data.y.numpy()
            transitions["clean_correct_generated_wrong"]+=int(np.sum(old_correct&~correct))
            transitions["clean_wrong_generated_correct"]+=int(np.sum(~old_correct&correct))
            transitions["wrong_on_both"]+=int(np.sum(~old_correct&~correct))
            transitions["correct_on_both"]+=int(np.sum(old_correct&correct))
            present=p>=0;transitions["missing_nodes"]+=int(np.sum(~present))
            padded_x=np.zeros((data.num_nodes,6));padded_x[:gdata.num_nodes]=gdata.x.numpy()
            delta=np.abs(padded_x[permutation]-data.x.numpy())/scale
            feature_deltas.extend(delta[present]);flipped_deltas.extend(delta[present&old_correct&~correct]);aligned_correct.extend(correct)
        report["generated_changes"][generator]={"accuracy":float(np.mean(aligned_correct)),"node_transitions":dict(transitions),
            "mean_absolute_feature_shift_in_training_standard_deviations":np.mean(feature_deltas,axis=0).tolist(),
            "same_shift_for_clean_correct_to_generated_wrong":np.mean(flipped_deltas,axis=0).tolist(),
            "limitation":"Feature changes and label transitions combine real topology differences with reference-assisted node permutation; they do not causally identify edge errors."}
        print(f"Scored generated topology changes: {generator}",flush=True)
    selected=max(examples,key=lambda item:item[0]) if examples else None
    if selected:
        _,index,record=selected;report["representative_example"]=record
        plot_example(test[index],test_predictions[index],record,args.out_dir/"symmetric_room_example.png")
    plot_confusion(average_confusion,args.out_dir/"confusion_matrix.png")
    (args.out_dir/"analysis.json").write_text(json.dumps(report,indent=2)+"\n")
    write_report(report,args.out_dir)
    print(json.dumps({"top_confusions":top_pairs[:5],"symmetry":{k:v for k,v in report['symmetry'].items() if k!='groups'}},indent=2))


def plot_confusion(matrix,path):
    values=100*matrix/matrix.sum(1,keepdims=True)
    fig,ax=plt.subplots(figsize=(10,8))
    im=ax.imshow(values,cmap="Blues",vmin=0,vmax=100)
    for i in range(9):
        for j in range(9):ax.text(j,i,f"{values[i,j]:.0f}",ha="center",va="center",color="white" if values[i,j]>50 else "black")
    ax.set_xticks(range(9),ROOM_NAMES[:9],rotation=45,ha="right");ax.set_yticks(range(9),ROOM_NAMES[:9])
    ax.set_xlabel("Predicted room type");ax.set_ylabel("True room type")
    ax.set_title("Reference topology: mean confusion across three robust models (%)")
    fig.colorbar(im,ax=ax,label="Percentage of actual class");fig.tight_layout();fig.savefig(path,dpi=180);plt.close(fig)


def plot_example(data,prediction,record,path):
    graph=data_graph(data);pos=nx.spring_layout(graph,seed=42);palette=plt.get_cmap("tab10").colors
    fig,axes=plt.subplots(1,2,figsize=(15,7))
    for ax,labels,title in zip(axes,[data.y.numpy(),prediction["prediction"]],["Actual labels","GraphSAGE labels"]):
        nx.draw_networkx(graph,pos,ax=ax,node_color=[palette[int(i)] for i in labels],node_size=1100,
                         edgecolors=["crimson" if n in record["nodes"] else "black" for n in graph],
                         linewidths=[4 if n in record["nodes"] else 1 for n in graph],
                         labels={n:f"{int(data.original_node_ids[n])}\n{ROOM_NAMES[int(labels[n])]}" for n in graph},font_size=8)
        ax.set_title(title);ax.axis("off")
    fig.suptitle(f"Parent {record['parent_graph_id']}, component {record['component_id']}: highlighted rooms are topologically exchangeable",fontsize=12)
    fig.text(.5,.02,"Red borders identify structurally equivalent nodes with identical model input features but different true room labels.",ha="center",fontsize=10)
    fig.tight_layout(rect=(0,.05,1,.94));fig.savefig(path,dpi=180);plt.close(fig)


def write_report(report,out):
    lines=["# Why room types are misclassified","","Diagnostic date: October 28, 2026.","",
           "The confusion matrix identifies which labels are mixed up; the following diagnostics investigate mechanisms using the fixed, topology-only robust classifier. Three-seed averages describe the confusion matrix; detailed node-level analysis uses the predesignated seed-42 checkpoint.","",
           "## Largest confusions on reference topology","","| Actual room | Predicted room | Mean nodes | Fraction of actual class |","|---|---|---:|---:|"]
    for p in report["top_confusions"][:10]:lines.append(f"| {p['actual']} | {p['predicted']} | {p['mean_nodes']:.0f} | {100*p['fraction_of_actual_class']:.1f}% |")
    sym=report["symmetry"]
    if "legacy_order_audit" in report:
        audit=report["legacy_order_audit"]
        lines += ["","## Confirmed loader ordering defect","",
                  "An induced component graph can iterate through nodes in a different order from its contiguous numeric IDs. The legacy loader built degree/leaf rows and target labels in iteration order, while edge_index and other feature columns used numeric IDs. This attached some labels and degree features to the wrong nodes.","",
                  "| Supplied partition | Nodes with misassigned labels | Nodes with misassigned degrees | Total nodes |","|---|---:|---:|---:|"]
        for split,counts in audit.items():
            lines.append(f"| {split} | {counts['nodes_with_wrong_label_assignment']} | {counts['nodes_with_wrong_degree_assignment']} | {counts['nodes']} |")
        lines += ["",f"The loader now constructs all target and feature rows in numeric node-ID order (input ordering version {report['input_ordering_version']}). The current checkpoints were trained with version {report['checkpoint_training_input_ordering_version']}; weights were not retrained for this diagnosis. All confusion, symmetry, and node-level results in this report were regenerated with corrected ordering.","",
                  f"For frozen seed-42 weights, corrected reference accuracy is **{100*report['reference_accuracy']:.2f}%**, versus **{100*report['legacy_order_selected_seed42_accuracy']:.2f}%** under legacy ordering. This changes the evaluation inputs and targets and must not be presented as a training gain. Historical component-based comparisons require rerunning under the corrected policy."]
    lines += ["","## Demonstrated topological ambiguity","",
              f"There are **{sym['mixed_label_twin_groups']}** groups containing **{sym['nodes_in_mixed_label_twin_groups']}** test nodes with exchangeable topology and identical six-feature inputs, but different ground-truth room labels. These groups alone require at least **{sym['unavoidable_errors_from_these_groups']}** errors (**{100*sym['unavoidable_error_fraction_lower_bound']:.2f}% of all test nodes**) for a deterministic permutation-equivariant classifier restricted to these inputs. This implies a loose ceiling of **{100*(1-sym['unavoidable_error_fraction_lower_bound']):.2f}%** on this fixed test set for that model/input class; additional ambiguities can lower it further. It is not a forecast of attainable accuracy.","",
              "Open twins share the same neighbors; closed twins share the same closed neighborhood. Swapping either kind preserves the graph and supplied features. Additional message-passing depth cannot distinguish the members of these particular groups without information breaking that symmetry.","",
              "## Training support and generalization (seed 42)","","| Room | Training nodes | Training recall | Test recall | Test predictions |","|---|---:|---:|---:|---:|"]
    for a,b in zip(report["training_class_statistics"],report["test_class_statistics"]):
        lines.append(f"| {a['room']} | {a['support']} | {100*a['recall']:.1f}% | {100*b['recall']:.1f}% | {b['predicted_count']} |")
    lines += ["",f"Overall clean training accuracy is {100*report['training_accuracy']:.2f}%; test accuracy is {100*report['reference_accuracy']:.2f}%. Poor recall on both partitions supports an unresolved learning/representation problem rather than attributing every failure to test-only generalization. Class imbalance is a plausible contributor, but its causal effect has not been isolated by retraining with class-balanced loss.","",
              "## Six-feature overlap diagnostic","","For each wrong-label pair below, find the 15 closest training nodes using the six raw structural features standardized with training statistics. This measures feature overlap, not the full neighborhood representation used by GraphSAGE.","",
              "| Actual → predicted | Test nodes, seed 42 | Nearest-training-label fraction: actual | Nearest-training-label fraction: predicted |","|---|---:|---:|---:|"]
    for p in report["raw_feature_overlap_diagnostic"]:
        lines.append(f"| {p['actual']} → {p['predicted']} | {p['seed42_nodes']} | {100*p['mean_true_class_fraction_among_15_feature_neighbors']:.1f}% | {100*p['mean_predicted_class_fraction_among_15_feature_neighbors']:.1f}% |")
    lines += ["","## Changes on generated topology","","| Generator | Room accuracy, seed 42 | Correct on reference → wrong after generation | Wrong on reference → correct after generation | Missing nodes |","|---|---:|---:|---:|---:|"]
    for name,p in report["generated_changes"].items():
        t=p["node_transitions"];lines.append(f"| {name} | {100*p['accuracy']:.2f}% | {t['clean_correct_generated_wrong']} | {t['clean_wrong_generated_correct']} | {t['missing_nodes']} |")
    lines += ["","Generated-node feature shifts and these label transitions combine topology changes with reference-assisted matching. They do not establish which individual edge caused a classification error or whether an unpaired generated room has an objectively correct reference label.","",
              "## Evidence versus inference","",
              "Demonstrated: the largest confusions, class-support/prediction imbalance, training-versus-test recall, mixed-label structural symmetries, and prediction changes on aligned generated topology. Suggested explanations: overlapping topology signatures, common-class preference, and distribution shift. The analysis does not uniquely identify optimizer, capacity, annotation quality, or causal edge contributions.","",
              "Artifacts: `confusion_matrix.png`, `symmetric_room_example.png`, and `analysis.json` with per-group identities, original node IDs, feature values, confidence summaries, and standardized feature shifts."]
    (out/"RESULTS.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":main()
