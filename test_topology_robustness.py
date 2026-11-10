"""Regression tests for topology noise and deployed feature-policy metadata."""
import pathlib
import tempfile
import unittest

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

from msd_dataset import build_structural_features
from msd_model import Model
from topology_augmentation import data_graph, perturb_graph, rebuild_topology
from visualize_inference import load_model
from train_topology_robustness import finalize_selection


class TopologyRobustnessTests(unittest.TestCase):
    def setUp(self):
        self.graph = nx.cycle_graph(10)
        edges = [(u, v) for u, v in self.graph.edges()]
        edges += [(v, u) for u, v in edges]
        self.data = Data(x=build_structural_features(self.graph), edge_index=torch.tensor(edges).t(),
                         y=torch.arange(10) % 9, original_node_ids=torch.arange(100, 110),
                         parent_graph_id=torch.tensor([7]), component_id=torch.tensor([2]))

    def test_drop_recomputes_features_and_preserves_targets(self):
        graph = perturb_graph(self.graph, "drop", 0.2, np.random.default_rng(42))
        result = rebuild_topology(self.data, graph)
        self.assertEqual(graph.number_of_edges(), 8)
        self.assertEqual(result.edge_index.shape[1], 16)
        torch.testing.assert_close(result.x, build_structural_features(graph))
        self.assertFalse(torch.equal(result.x, self.data.x))
        for name in ["y", "original_node_ids", "parent_graph_id", "component_id"]:
            torch.testing.assert_close(getattr(result, name), getattr(self.data, name))
        self.assertEqual(list(graph), list(self.graph))
        self.assertEqual(data_graph(self.data).number_of_edges(), 10)

    def test_add_and_replacement_are_simple_undirected_graphs(self):
        for kind, expected in [("add", 12), ("rewire", 10)]:
            graph = perturb_graph(self.graph, kind, 0.2, np.random.default_rng(42))
            self.assertEqual(graph.number_of_edges(), expected)
            self.assertEqual(nx.number_of_selfloops(graph), 0)
            self.assertEqual(set(graph), set(self.graph))
            new = set(map(frozenset, graph.edges())) - set(map(frozenset, self.graph.edges()))
            self.assertEqual(len(new), 2)

    def test_singletons_and_complete_graphs_are_safe(self):
        for graph in [nx.empty_graph(1), nx.complete_graph(4)]:
            changed = perturb_graph(graph, "rewire", 1.0, np.random.default_rng(42))
            self.assertEqual(set(changed.edges()), set(graph.edges()))

    def test_noise_is_reproducible(self):
        for kind in ["drop", "add", "rewire"]:
            a = perturb_graph(self.graph, kind, 0.2, np.random.default_rng(43))
            b = perturb_graph(self.graph, kind, 0.2, np.random.default_rng(43))
            self.assertEqual(set(a.edges()), set(b.edges()))

    def test_checkpoint_restores_feature_mask_and_eval_dropout(self):
        mask = [1, 1, 1, 0, 0, 1]
        model = Model(SAGEConv, 6, 9, feature_mask=mask, feature_dropout=0.2)
        checkpoint = {"model_state_dict": model.state_dict(), "model_name": "sage", "n_hidden": 2,
                      "in_channels": 6, "out_channels": 9, "feature_mask": mask, "feature_dropout": 0.2}
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "model.pt"
            torch.save(checkpoint, path)
            restored, _ = load_model(path, torch.device("cpu"))
            changed = self.data.x.clone(); changed[:, 3:5] = 999
            with torch.no_grad():
                a = restored(self.data.x, self.data.edge_index)
                b = restored(changed, self.data.edge_index)
                c = restored(self.data.x, self.data.edge_index)
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(a, c)

    def test_legacy_checkpoint_loads_without_new_state_keys(self):
        model = Model(SAGEConv, 6, 9)
        restored = Model(SAGEConv, 6, 9, feature_dropout=0.0)
        restored.load_state_dict(model.state_dict(), strict=True)
        self.assertNotIn("input_feature_mask", model.state_dict())
        model.eval(); restored.eval()
        torch.testing.assert_close(model(self.data.x, self.data.edge_index), restored(self.data.x, self.data.edge_index))

    def test_validation_selection_rejects_guardrail_failure(self):
        report = {"seeds": [42,43,44], "baseline": [{"selection_score": 0.5} for _ in range(3)], "runs": []}
        for profile, score in [("ineligible", 0.6), ("eligible", 0.55)]:
            for seed in report["seeds"]:
                report["runs"].append({"profile": profile, "seed": seed,
                                        "selected_validation": {"selection_score": score},
                                        "clean_guardrail_met": profile == "eligible" or seed != 43})
        self.assertEqual(finalize_selection(report)["selected_profile"], "eligible")
        report["runs"] = [r for r in report["runs"] if r["profile"] == "ineligible"]
        self.assertEqual(finalize_selection(report)["selected_profile"], "baseline")
        self.assertEqual(report["selection_score"], 0.5)


if __name__ == "__main__":
    unittest.main()
