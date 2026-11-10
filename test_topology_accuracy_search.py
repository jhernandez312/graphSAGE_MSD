import unittest
import tempfile
from pathlib import Path

import networkx as nx
import torch

from topology_accuracy_model import (EXTRA_NAMES, ROOM_GROUP, TopologyClassifier,
                                     room_loss, structural_features, decode_probabilities,
                                     load_topology_classifier)
from msd_model import Model
from torch_geometric.nn import SAGEConv
from search_topology_accuracy import scores
from evaluate_topology_accuracy_search import metrics_from_predictions, parent_interval, write_report
from select_generated_topology_accuracy import generated_scores, refine_reference_choices
from torch_geometric.data import Data
import numpy as np


class TopologyAccuracyTests(unittest.TestCase):
    def test_features_follow_nodes_and_ignore_semantics(self):
        g = nx.Graph()
        g.add_nodes_from([3,1,0,2])
        g.add_edges_from([(0,1),(1,2),(1,3)])
        x = structural_features(g,"rich")
        self.assertEqual(x.shape,(4,6+len(EXTRA_NAMES)))
        self.assertTrue(torch.isfinite(x).all())
        self.assertEqual(x[:,0].tolist(),[1,3,1,1])
        nx.set_node_attributes(g,{i:{"room_type":8,"geometry":"irrelevant","zoning_type":7} for i in g})
        nx.set_edge_attributes(g,{edge:{"weight":float(i+1)*10,"room_type":7} for i,edge in enumerate(g.edges())})
        self.assertTrue(torch.equal(x,structural_features(g,"rich")))

    def test_permutation_and_symmetric_rooms(self):
        g = nx.path_graph(5)
        permutation = {0:2,1:4,2:1,3:0,4:3}
        x = structural_features(g,"rich")
        y = structural_features(nx.relabel_nodes(g,permutation),"rich")
        self.assertTrue(torch.allclose(x,y[[permutation[i] for i in range(5)]],atol=1e-6))
        star = structural_features(nx.star_graph(3),"rich")
        self.assertTrue(torch.equal(star[1],star[2]))

    def test_singleton_and_disconnected_noise(self):
        for g in [nx.empty_graph(1),nx.empty_graph(4),nx.Graph()]:
            self.assertTrue(torch.isfinite(structural_features(g,"rich")).all())

    def test_allowed_errors_and_group_loss(self):
        target = torch.tensor([0,1,2,7])
        pred = torch.tensor([1,0,0,0])
        p = torch.nn.functional.one_hot(pred,9).float()
        self.assertEqual(scores(p,target)["exact"],0)
        self.assertEqual(scores(p,target)["tolerant"],.5)
        logits = torch.randn(4,9,requires_grad=True)
        room_loss(logits,target,group_weight=.75).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_message_passing_equivariant_and_serialization(self):
        config = dict(recipe="basic",width=8,depth=2,multi=True)
        model = TopologyClassifier(config,torch.zeros(6),torch.ones(6)).eval()
        g = nx.star_graph(3)
        x = structural_features(g)
        edges = torch.tensor(list(g.edges())+[(v,u) for u,v in g.edges()]).t()
        out = model(x,edges)
        self.assertTrue(torch.allclose(out[1],out[2]))
        clone = TopologyClassifier(config,torch.zeros(6),torch.ones(6)).eval()
        clone.load_state_dict(model.state_dict())
        self.assertTrue(torch.equal(out,clone(x,edges)))

    def test_missing_nodes_remain_errors_and_alignment_is_applied(self):
        data = Data(y=torch.tensor([0,1,2]), graph_id=torch.tensor([10]),num_nodes=3)
        metrics = metrics_from_predictions([data],[np.array([1,0])])
        self.assertEqual(metrics["exact"],0)
        self.assertAlmostEqual(metrics["tolerant"],2/3)
        self.assertAlmostEqual(metrics["missing_fraction"],1/3)
        aligned = metrics_from_predictions([data],[np.array([1,0,2])],
                                           [np.array([1,0,2])])
        self.assertEqual(aligned["exact"],1)
        self.assertEqual(aligned["tolerant"],1)

    def test_parent_bootstrap_compares_same_nodes(self):
        a={"1":[1,2,3],"2":[2,2,3]}
        b={"1":[2,3,3],"2":[2,2,3]}
        result=parent_interval(a,b)
        self.assertAlmostEqual(result["exact"]["delta_pp"],100/6)
        self.assertAlmostEqual(result["tolerant"]["delta_pp"],100/6)

    def test_generated_validation_does_not_excuse_missing_rooms(self):
        p=torch.nn.functional.one_hot(torch.tensor([1,0,9]),10).float()
        result=generated_scores(p,{"target":torch.tensor([0,1,2]),"conditions":[{}]})
        self.assertEqual(result["exact"],0)
        self.assertAlmostEqual(result["tolerant"],2/3,places=6)

    def test_group_decoder_uses_combined_probability_and_keeps_missing(self):
        p=torch.zeros(3,10)
        p[0,:3]=torch.tensor([.3,.3,.4])
        p[1,7]=1
        p[2,9]=1
        self.assertEqual(decode_probabilities(p).tolist(),[2,7,9])
        self.assertEqual(decode_probabilities(p,"group_sum").tolist(),[0,7,9])
        bias=[0,2,0,0,0,0,0,0]
        self.assertEqual(decode_probabilities(p,"group_sum",bias).tolist(),[2,7,9])

    def test_exported_conventional_baseline_remains_loadable(self):
        model=Model(SAGEConv,6,9,n_hidden=2).eval()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"member_0.pt"
            torch.save({"model_name":"sage","in_channels":6,"out_channels":9,
                        "n_hidden":2,"model_state_dict":model.state_dict()},path)
            restored,saved=load_topology_classifier(path)
        x=structural_features(nx.path_graph(3))
        edges=torch.tensor([[0,1,1,2],[1,0,2,1]])
        self.assertEqual(saved["config"]["recipe"],"basic")
        self.assertTrue(torch.equal(model(x,edges),restored(x,edges)))

    def test_partial_report_does_not_pair_unequal_sampling_counts(self):
        data=Data(y=torch.tensor([0]),graph_id=torch.tensor([10]),num_nodes=1)
        metrics=metrics_from_predictions([data],[np.array([0])])
        runs=[{"condition":"graphrnn_original","classifier":name,"sampling_seed":seed,"metrics":metrics}
              for name,seed in [("corrected_baseline",42),("corrected_baseline",43),("exact",42)]]
        report={"runs":runs,"classifiers":{"corrected_baseline":[],"exact":[]}}
        search={"selected":{"exact":{"name":"fixture","checkpoints":[],"selection_score":1}},
                "runs":[],"generated_validation_screen":[]}
        with tempfile.TemporaryDirectory() as folder:
            write_report(report,search,Path(folder))
        self.assertEqual(report["paired_comparisons"],{})

    def test_reference_objectives_compare_all_saved_policies(self):
        first={"name":"first","objective":"exact","checkpoints":["first.pt"],
               "clean":{"exact":.6,"tolerant":.7},"noise":{"tolerant":.5}}
        second={"name":"second","objective":"tolerant","checkpoints":["second.pt"],
                "clean":{"exact":.59,"tolerant":.69},"noise":{"tolerant":.65}}
        search={"runs":[],"validation_ensembles":[first,second],"selected":{}}
        refine_reference_choices(search)
        self.assertEqual(search["selected"]["exact"]["name"],"first")
        self.assertEqual(search["selected"]["tolerant"]["name"],"first")
        self.assertEqual(search["selected"]["robust_tolerant"]["name"],"second")


if __name__ == "__main__":
    unittest.main()
