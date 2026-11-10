"""Apply a frozen accuracy-search ensemble to a raw input graph pickle."""
import argparse
import json
import pickle
from pathlib import Path

import networkx as nx
import torch
from torch_geometric.data import Data

from evaluate_topology_accuracy_search import predict_ensemble
from msd_dataset import ROOM_NAMES
from topology_accuracy_model import structural_features


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-in",type=Path,required=True)
    parser.add_argument("--selection",type=Path,default=Path("results/topology_accuracy_search_v2/search.json"))
    parser.add_argument("--objective",choices=["exact","tolerant","robust_tolerant","generated_tolerant"],default="generated_tolerant")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    selection=json.loads(args.selection.read_text())
    if not selection.get("selection_frozen"):
        raise ValueError("Training and validation selection must finish first")
    with args.graph_in.open("rb") as stream:
        raw=pickle.load(stream)
    inputs,identities=[],[]
    for nodes in nx.connected_components(raw):
        # Insertion order defines only the reversible ID mapping; it is never
        # an input feature. Every disconnected component is processed alone.
        ids=[i for i in raw if i in nodes]
        graph=nx.relabel_nodes(raw.subgraph(ids),{old:i for i,old in enumerate(ids)},copy=True)
        edges=list(graph.edges())+[(v,u) for u,v in graph.edges()]
        edge_index=(torch.tensor(edges,dtype=torch.long).t().contiguous() if edges
                    else torch.empty((2,0),dtype=torch.long))
        inputs.append(Data(x=structural_features(graph,"rich"),edge_index=edge_index))
        identities.append(ids)
    if not inputs:
        raise ValueError("The input graph is empty")
    chosen=selection["selected"][args.objective]
    predictions=predict_ensemble(chosen["checkpoints"],inputs,True,
                                 chosen.get("decision_policy","fine"),chosen.get("group_logit_bias"))
    rows=[]
    for component,(ids,pred) in enumerate(zip(identities,predictions)):
        for node,label in zip(ids,pred):
            rows.append({"node_id":int(node),"component_id":component,
                         "room_type":int(label),"room_name":ROOM_NAMES[int(label)],
                         "room_group":"Bedroom/Livingroom" if int(label) in [0,1] else ROOM_NAMES[int(label)]})
    result={"source":str(args.graph_in.resolve()),"objective":args.objective,
            "selected_model":chosen["name"],"input_ordering_version":2,
            "topology_only":True,"num_components":len(inputs),"predictions":rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(f"Saved {len(rows)} room predictions from {len(inputs)} independent components to {args.output}")


if __name__=="__main__":
    main()
