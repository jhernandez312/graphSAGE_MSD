import unittest
import networkx as nx
import numpy as np
import torch
from torch_geometric.nn import SAGEConv

from diagnose_room_errors import symmetric_groups
from msd_dataset import build_structural_features
from msd_model import Model


class RoomErrorDiagnosisTests(unittest.TestCase):
    def test_open_twins_preserve_graph_and_have_identical_predictions(self):
        graph=nx.star_graph(4);features=build_structural_features(graph)
        groups=symmetric_groups(graph,features.numpy())
        self.assertEqual(len(groups),1)
        self.assertEqual(set(groups[0]["nodes"]),{1,2,3,4})
        swapped=nx.relabel_nodes(graph,{1:2,2:1})
        self.assertEqual(set(map(frozenset,graph.edges())),set(map(frozenset,swapped.edges())))
        edges=[(u,v) for u,v in graph.edges()]+[(v,u) for u,v in graph.edges()]
        model=Model(SAGEConv,6,9);model.eval()
        with torch.no_grad():out=model(features,torch.tensor(edges).t())
        torch.testing.assert_close(out[1],out[2])

    def test_closed_twins(self):
        graph=nx.complete_graph(3)
        groups=symmetric_groups(graph,build_structural_features(graph).numpy())
        self.assertEqual(groups,[{"nodes":[0,1,2],"kind":"closed_twins"}])

    def test_twin_search_is_explicitly_not_all_automorphisms(self):
        graph=nx.cycle_graph(6)
        self.assertEqual(symmetric_groups(graph,build_structural_features(graph).numpy()),[])

    def test_supplied_features_must_match(self):
        graph=nx.star_graph(2);features=build_structural_features(graph).numpy()
        features[1,0]+=1
        self.assertEqual(symmetric_groups(graph,features),[])


if __name__=="__main__":unittest.main()
