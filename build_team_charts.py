"""Export the measured topology-only experiment as reusable team figures."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch

from msd_dataset import MSDFloorplanGraphDataset, ROOM_NAMES
from topology_accuracy_model import structural_features
from topology_augmentation import data_graph
from evaluate_topology_accuracy_search import predict_ensemble

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/team_briefing"
CHARTS = OUT / "charts"
SOURCE = ROOT / "results/topology_accuracy_search_v2"
BLUE, GREEN, ORANGE, RED = "#3769a0", "#078574", "#c96724", "#b74242"
INK, MUTED = "#172b43", "#526477"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":15,
    "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
    "axes.labelcolor":INK,"text.color":INK,"xtick.color":MUTED,"ytick.color":INK,
    "axes.titleweight":"bold","axes.titlesize":18,"figure.facecolor":"white",
    "savefig.facecolor":"white","svg.fonttype":"none"})


def save(fig,name):
    captions={
        "01_accuracy_overview":"Reference winner: deeper model. Generated winner: calibrated baseline, with poor kitchen/bathroom recall.\nGenerated scores use reference-assisted topology alignment; only Bedroom/Livingroom swaps are tolerated.",
        "02_component_separation":"Corrected ordering; identical parent split; mean of three single-model scores. Error bars: seed standard deviation, not confidence intervals.",
        "03_model_transfer":"Three-model probability ensembles. Generated results average three sampling seeds and use reference-assisted topology alignment.",
        "04_room_recall":"Exact per-room recall. Missing generated nodes remain errors. Sources: corrected-order evaluation.json; same test nodes across models.",
        "05_generated_confusion":"Actual rooms in rows; predicted rooms in columns. Percentages are rounded. Three sampling seeds; topology-only reference-assisted alignment.",
        "06_noise_robustness":"Controlled reference-edge deletion with original node identities and labels retained. This is not a GraphRNN generation result.",
        "07_topology_ambiguity":"Actual parent 2587, component 1. New reference ensemble; red borders mark errors. All three leaves have identical 35-feature inputs.",
    }
    fig.text(.01,-.105 if name=="01_accuracy_overview" else -.035,captions[name],
             fontsize=10,color=MUTED,ha="left",va="top")
    for ext in ["png","svg"]:
        fig.savefig(CHARTS/f"{name}.{ext}",dpi=200,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


def rows(report,condition,model):
    return [r for r in report["runs"] if r["condition"]==condition and r["classifier"]==model]


def cm(report,condition,model):
    return np.array([r["metrics"]["confusion_matrix_with_missing_column"]
                     for r in rows(report,condition,model)]).sum(0)


def main():
    CHARTS.mkdir(parents=True,exist_ok=True)
    d=json.loads((SOURCE/"evaluation.json").read_text())
    s=json.loads((SOURCE/"search.json").read_text())
    component=json.loads((ROOT/"results/component_comparison_v2/comparison.json").read_text())
    assert d["complete"] and s["generated_validation_selection_complete"]
    summary=d["summary"]
    conditions=["reference","graphrnn_original","graphrnn_components"]
    labels=["Reference graphs","Original GraphRNN","Component GraphRNN"]
    winners=["exact","generated_tolerant","generated_tolerant"]
    records=[]
    for condition,label,winner in zip(conditions,labels,winners):
        a=summary[f"{condition}/corrected_baseline"]
        b=summary[f"{condition}/{winner}"]
        records.append({"input":label,"winner":winner,**{
            f"{metric}_{suffix}":row[metric]*100
            for metric in ["exact","tolerant","macro_f1"]
            for suffix,row in [("baseline",a),("selected",b)]}})
    with (OUT/"headline_metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)

    # 1: Same-denominator accuracy; task relaxation is visibly separate.
    fig,axes=plt.subplots(1,2,figsize=(16,6.5))
    y=np.arange(3)
    for ax,metric,title in zip(axes,["exact","tolerant"],
                               ["Exact room accuracy","Bedroom / Livingroom swaps accepted"]):
        for offset,key,color,label in [(-.18,"baseline",BLUE,"Corrected baseline"),(.18,"selected",GREEN,"Validation-selected option")]:
            vals=[r[f"{metric}_{key}"] for r in records]
            bars=ax.barh(y+offset,vals,height=.30,color=color,label=label)
            ax.bar_label(bars,labels=[f"{v:.2f}%" for v in vals],padding=6,fontsize=14)
        ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,100)
        ax.set_xlabel("Correct nodes (%)");ax.set_title(title,pad=20)
        ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
    handles,legend=axes[0].get_legend_handles_labels()
    fig.legend(handles,legend,loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.5,-.025))
    fig.tight_layout(w_pad=3,rect=[0,.06,1,1])
    save(fig,"01_accuracy_overview")

    # 2: Separation is a matched retraining experiment, not the ensemble table.
    fig,ax=plt.subplots(figsize=(12,5.7))
    means=[component["summary"][m]["node_accuracy"]["mean"]*100 for m in ["whole_graphs","components"]]
    sd=[component["summary"][m]["node_accuracy"]["std"]*100 for m in ["whole_graphs","components"]]
    bars=ax.barh([1,0],means,xerr=sd,color=[BLUE,GREEN],height=.44,capsize=6)
    ax.bar_label(bars,labels=[f"{v:.2f}%" for v in means],padding=10,fontsize=22)
    ax.set_yticks([1,0],["Whole graphs","Independent components"])
    ax.set_xlim(0,100);ax.set_xlabel("Exact room accuracy (%)")
    ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
    ax.set_title(f"Component separation: +{component['accuracy_delta_percentage_points']:.2f} percentage points",pad=25)
    fig.tight_layout()
    save(fig,"02_component_separation")

    # 3: Show transfer loss, including negative results for the reference winner.
    model_names=["corrected_baseline","exact","robust_tolerant","generated_tolerant"]
    model_labels=["Corrected baseline ensemble","Deeper GraphSAGE + richer features",
                  "Noise-trained GraphSAGE","Baseline + grouped calibration"]
    values=np.array([[summary[f"{c}/{m}"]["exact"]*100 for c in conditions] for m in model_names])
    fig,ax=plt.subplots(figsize=(14,6))
    im=ax.imshow(values,cmap="Blues",vmin=0,vmax=70,aspect="auto")
    for i in range(4):
        for j in range(3):
            ax.text(j,i,f"{values[i,j]:.2f}%",ha="center",va="center",fontsize=22,
                    color="white" if values[i,j]>43 else INK)
    ax.set_yticks(range(4),model_labels);ax.set_xticks(range(3),labels)
    ax.tick_params(length=0);ax.set_title("Exact accuracy: the reference winner does not transfer",pad=22)
    fig.colorbar(im,ax=ax,label="Exact accuracy (%)",fraction=.035,pad=.04)
    fig.tight_layout();save(fig,"03_model_transfer")

    # 4: Per-class recall exposes an overall-accuracy / room-coverage tradeoff.
    fig,axes=plt.subplots(1,2,figsize=(17,8))
    recall_export=[]
    for ax,c,winner,title in zip(axes,["reference","graphrnn_components"],["exact","generated_tolerant"],
            ["Reference graphs: deeper model","Component GraphRNN: calibrated baseline"]):
        for offset,model,color,label in [(-.18,"corrected_baseline",BLUE,"Baseline"),(.18,winner,GREEN if c=="reference" else ORANGE,"Selected option")]:
            matrix=cm(d,c,model)
            recall=np.diag(matrix[:,:9])/matrix.sum(1)*100
            bars=ax.barh(np.arange(9)+offset,recall,height=.3,color=color,label=label)
            ax.bar_label(bars,labels=[f"{v:.1f}" for v in recall],padding=3,fontsize=12)
            for room,value in zip(ROOM_NAMES[:9],recall):
                recall_export.append({"input":c,"model":model,"room":room,"recall_percent":value})
        ax.set_yticks(range(9),ROOM_NAMES[:9]);ax.invert_yaxis();ax.set_xlim(0,105)
        ax.set_xticks([0,25,50,75,100]);ax.set_xlabel("True rooms correctly identified (%)")
        ax.set_title(title,pad=18);ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.14),ncol=2,fontsize=12,frameon=False)
    fig.tight_layout(w_pad=3);save(fig,"04_room_recall")
    with (OUT/"room_recall.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(recall_export[0]));writer.writeheader();writer.writerows(recall_export)

    # 5: Rows retain missing generated nodes as errors.
    fig,axes=plt.subplots(1,2,figsize=(20,8),layout="constrained")
    short=["Bedroom","Living","Kitchen","Dining","Corridor","Stairs","Storage","Bathroom","Balcony"]
    for ax,model,title in zip(axes,["corrected_baseline","generated_tolerant"],["Corrected baseline","Grouped calibration"]):
        matrix=cm(d,"graphrnn_components",model)
        pct=matrix/matrix.sum(1,keepdims=True)*100
        im=ax.imshow(pct,cmap="Blues",vmin=0,vmax=100,aspect="equal")
        for i in range(9):
            for j in range(10):
                ax.text(j,i,f"{pct[i,j]:.0f}",ha="center",va="center",fontsize=12,
                        color="white" if pct[i,j]>50 else INK)
        ax.set_xticks(range(10),short+["Missing"],rotation=50,ha="right",fontsize=13)
        ax.set_yticks(range(9),short,fontsize=14);ax.set_xlabel("Predicted room",labelpad=8)
        ax.set_ylabel("Actual room");ax.set_title(title,pad=20);ax.tick_params(length=0)
    fig.colorbar(im,ax=axes,label="Percent of each actual room type",shrink=.82,pad=.015)
    save(fig,"05_generated_confusion")

    # 6: Controlled corruption has retained identities; not a GraphRNN result.
    fig,ax=plt.subplots(figsize=(14,6))
    x=np.arange(2)
    for offset,model,color,label in [(-.25,"corrected_baseline",BLUE,"Baseline"),
            (0,"exact",ORANGE,"Reference-selected model"),(.25,"robust_tolerant",GREEN,"Noise-trained model")]:
        vals=[summary[f"{c}/{model}"]["exact"]*100 for c in ["reference","drop_20pct"]]
        bars=ax.bar(x+offset,vals,width=.22,color=color,label=label)
        ax.bar_label(bars,labels=[f"{v:.2f}%" for v in vals],padding=5,fontsize=14)
    ax.set_xticks(x,["Reference topology","20% random edge deletion"])
    ax.set_ylim(0,100);ax.set_ylabel("Exact room accuracy (%)");ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
    ax.legend(frameon=False,loc="upper right",fontsize=13)
    ax.set_title("Noise training improves the edge-deletion stress test",pad=20)
    fig.tight_layout();save(fig,"06_noise_robustness")

    # 7: Actual corrected dataset example, evaluated with the new reference model.
    torch.set_num_threads(1)
    data_root=Path(s["data_root"])
    ds=MSDFloorplanGraphDataset(str(data_root/"test/graph_in"),str(data_root/"test/graph_out"),
                               split_components=True,use_output_semantics=False)
    index=next(i for i,(parent,component_id,_) in enumerate(ds.samples) if parent==2587 and component_id==1)
    data=ds[index]
    graph=data_graph(data)
    data.x=structural_features(graph,"rich")
    leaf_nodes=[i for i in graph if graph.degree(i)==1]
    assert len(graph)==4 and len(leaf_nodes)==3
    assert all(torch.allclose(data.x[leaf_nodes[0]],data.x[i]) for i in leaf_nodes)
    pred=predict_ensemble(s["selected"]["exact"]["checkpoints"],[data])[0]
    center=next(i for i in graph if graph.degree(i)==3)
    pos={center:(0,0),leaf_nodes[0]:(-1.3,.85),leaf_nodes[1]:(-1.3,-.85),leaf_nodes[2]:(1.45,0)}
    palette=[BLUE,"#71a6a1",ORANGE,"#b68939","#8b72aa","#a5759b","#7d8d44","#3d9a92","#8f989e"]
    fig,axes=plt.subplots(1,2,figsize=(16,6.6))
    for ax,labels_here,title in zip(axes,[data.y.numpy(),pred],["Actual room labels","New reference model predictions"]):
        nx.draw_networkx_edges(graph,pos,ax=ax,width=3,edge_color="#9daab7")
        nx.draw_networkx_nodes(graph,pos,ax=ax,node_size=7000,node_color=[palette[int(labels_here[i])] for i in graph],
            edgecolors=[RED if int(labels_here[i])!=int(data.y[i]) else "white" for i in graph],linewidths=4)
        nx.draw_networkx_labels(graph,pos,labels={i:ROOM_NAMES[int(labels_here[i])] for i in graph},
                                ax=ax,font_color="white",font_size=13,font_weight="bold")
        for i,(px,py) in pos.items():
            ax.text(px,py-.47,f"Node {int(data.original_node_ids[i])}",ha="center",fontsize=12,color=MUTED)
        ax.set_title(title,pad=20);ax.set_xlim(-2.2,2.3);ax.set_ylim(-1.6,1.6);ax.axis("off")
    fig.tight_layout();save(fig,"07_topology_ambiguity")
    (OUT/"ambiguity_example.json").write_text(json.dumps({"parent_graph_id":2587,"component_id":1,
        "original_node_ids":data.original_node_ids.tolist(),"actual_labels":[ROOM_NAMES[int(i)] for i in data.y],
        "predicted_labels":[ROOM_NAMES[int(i)] for i in pred],
        "identical_35_feature_rows_for_leaf_nodes":[int(data.original_node_ids[i]) for i in leaf_nodes],
        "source_checkpoint_paths":s["selected"]["exact"]["checkpoints"]},indent=2)+"\n")

    source_files=[SOURCE/"evaluation.json",SOURCE/"search.json",ROOT/"results/component_comparison_v2/comparison.json"]
    manifest={"title":"Topology-only room classification: team briefing","date":"2026-10-28",
        "source_files":[{"path":str(p),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in source_files],
        "figures":[p.name for p in sorted(CHARTS.glob("*.png"))],"headline_metrics":records,
        "protocol":{"train_parents":len(s["manifest"]["train_parent_ids"]),
                    "validation_parents":len(s["manifest"]["validation_parent_ids"]),
                    "test_parents":800,"test_components":1386,"test_nodes":24310,
                    "candidate_training_runs":len(s["runs"]),"candidate_approaches":12,
                    "classifier_seeds":[42,43,44],"generated_sampling_seeds":[42,43,44]}}
    (OUT/"sources_and_metrics.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Saved {len(manifest['figures'])} figures as PNG and SVG, plus data CSVs and source manifest.")


if __name__=="__main__":
    main()
