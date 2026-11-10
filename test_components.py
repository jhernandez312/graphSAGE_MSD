"""Regression checks for component identity, splits, features, and metrics."""
import pathlib
import pickle
import subprocess
import sys
import tempfile
import unittest

import networkx as nx
import torch
from torch_geometric.loader import DataLoader

from msd_dataset import MSDFloorplanGraphDataset, build_structural_features
from msd_train import grouped_split
from utils import classification_metrics


class ComponentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp.name)
        for name in ("in", "out"):
            (self.root / name).mkdir()
        for parent in range(4):
            g = nx.Graph()
            g.add_nodes_from([10, 20, 30, 40, 50, 60])
            g.add_edges_from([(10, 20), (20, 30), (40, 50)])
            labels = g.copy()
            nx.set_node_attributes(labels, {n: n % 9 for n in g}, "room_type")
            for name, graph in (("in", g), ("out", labels)):
                with (self.root / name / f"{parent}.pickle").open("wb") as f:
                    pickle.dump(graph, f)

    def tearDown(self):
        self.temp.cleanup()

    def dataset(self, components):
        return MSDFloorplanGraphDataset(str(self.root / "in"), str(self.root / "out"),
                                        split_components=components, use_output_semantics=False)

    def test_identity_labels_singletons_and_features(self):
        ds = self.dataset(True)
        self.assertEqual(len(ds), 12)
        expected = [{10, 20, 30}, {40, 50}, {60}]
        for i, nodes in enumerate(expected):
            d = ds[i]
            self.assertEqual(set(d.original_node_ids.tolist()), nodes)
            self.assertEqual(d.component_id.item(), i)
            self.assertEqual(d.parent_graph_id.item(), 0)
            self.assertEqual(d.y.tolist(), [n % 9 for n in d.original_node_ids.tolist()])
            g = nx.Graph()
            g.add_nodes_from(range(d.num_nodes))
            g.add_edges_from(d.edge_index.t().tolist())
            torch.testing.assert_close(d.x, build_structural_features(g))
            self.assertTrue(nx.is_connected(g))
        self.assertEqual(ds[2].edge_index.shape, (2, 0))
        self.assertEqual(sum(d.num_nodes for d in ds), 24)
        self.assertEqual(len(self.dataset(False)), 4)

    def test_parent_split_matches_whole_graph_split(self):
        component = list(self.dataset(True))
        whole = list(self.dataset(False))
        tr, va = grouped_split(component, 0.25, 42)
        wt, wv = grouped_split(whole, 0.25, 42)
        ids = lambda items, indices: {items[i].graph_id.item() for i in indices}
        self.assertFalse(ids(component, tr) & ids(component, va))
        self.assertEqual(ids(component, tr), ids(whole, wt))
        self.assertEqual(ids(component, va), ids(whole, wv))

    def test_features_follow_numeric_ids_even_when_graph_iteration_differs(self):
        graph = nx.Graph()
        graph.add_nodes_from([2, 0, 1])
        graph.add_edges_from([(0, 1), (0, 2)])
        x = build_structural_features(graph)
        self.assertEqual(x[:, 0].tolist(), [2, 1, 1])
        self.assertEqual(x[:, 5].tolist(), [0, 1, 1])

    def test_zoning_features_follow_numeric_ids(self):
        graph = nx.Graph()
        graph.add_nodes_from([2, 0, 1])
        graph.add_edges_from([(0, 1), (0, 2)])
        nx.set_node_attributes(graph, {0:0, 1:1, 2:0}, "zoning_type")
        ds = self.dataset(False)
        ds.num_zoning_types = 2
        self.assertEqual(ds._build_zoning_features(graph).tolist(), [[1,0,2],[0,1,1],[1,0,1]])

    def test_component_labels_features_and_edges_match_original_ids(self):
        # This sparse component makes NetworkX's induced view use an order
        # different from the order of the source graph and keep_nodes.
        graph = nx.Graph()
        graph.add_nodes_from(range(40))
        graph.add_edges_from([(6, 8), (7, 8), (8, 9)])
        labels = graph.copy()
        nx.set_node_attributes(labels, {n: n % 9 for n in graph}, "room_type")
        for name, item in [("in", graph), ("out", labels)]:
            with (self.root / name / "0.pickle").open("wb") as f:
                pickle.dump(item, f)
        ds = self.dataset(True)
        for data in ds:
            if data.parent_graph_id.item() != 0:
                continue
            originals = data.original_node_ids.tolist()
            self.assertEqual(data.y.tolist(), [labels.nodes[n]["room_type"] for n in originals])
            actual = nx.Graph()
            actual.add_nodes_from(range(data.num_nodes))
            actual.add_edges_from(data.edge_index.t().tolist())
            self.assertEqual(data.x[:, 0].tolist(), [actual.degree(i) for i in range(data.num_nodes)])

    def test_component_membership_does_not_use_output_edges(self):
        before = self.dataset(True).samples
        for path in (self.root / "out").glob("*.pickle"):
            with path.open("rb") as f:
                g = pickle.load(f)
            g.add_edge(30, 60)
            with path.open("wb") as f:
                pickle.dump(g, f)
        self.assertEqual(before, self.dataset(True).samples)

    def test_parent_metrics_aggregate_across_batches(self):
        class AlwaysZero(torch.nn.Module):
            def forward(self, x, edge_index):
                return torch.zeros((len(x), 9), device=x.device)
        ds = list(self.dataset(True))
        metrics = classification_metrics(AlwaysZero(), DataLoader(ds, batch_size=2), 9)
        self.assertEqual(metrics["num_graphs"], 12)
        self.assertEqual(metrics["num_parent_graphs"], 4)
        expected = sum(int((d.y == 0).sum()) for d in ds) / 24
        self.assertAlmostEqual(metrics["node_accuracy"], expected)
        self.assertAlmostEqual(metrics["mean_parent_accuracy"], expected)

    def test_graphrnn_components_grouping_and_singleton(self):
        script = '''
import sys, networkx as nx
from data import GraphDataSet
from generate import generate
train = GraphDataSet('swiss', m=12, graph_dir=sys.argv[1], train_split=0.5)
test = GraphDataSet('swiss', m=12, graph_dir=sys.argv[1], train_split=0.5, training=False)
parents = lambda ds: {g.graph['parent_graph_id'] for g in ds.graphs[ds.start_idx:ds.start_idx+len(ds)]}
assert not parents(train) & parents(test)
assert len(train) == len(test) == 6
assert all(nx.is_connected(g) for g in train.graphs)
for ds in [train, test]:
    for i in range(len(ds)):
        item = ds[i]
        assert item['len'] >= 1 and item['x'].shape[1] == 12
assert generate(1, None, None, None, None, 'undirected').shape == (1, 1)
'''
        subprocess.run([sys.executable, "-c", script, str(self.root / "in")],
                       cwd=pathlib.Path(__file__).parent / "ablation_GraphRNN/graph-rnn", check=True)


if __name__ == "__main__":
    unittest.main()
