"""Validate the new GraphRNN trainer and the batched evaluation sampler."""
import unittest
import networkx as nx
import numpy as np
import torch

from train_graphrnn_experiment import MODELS, encode_graph, make_batch, teacher_forced_loss
from run_generated_component_experiment import generate_batch, graph_rnn_generate
from evaluate_generated_floorplans import topology_alignment


class GeneratedExperimentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.node = MODELS.GraphLevelRNN(12, 32, 64, 4, output_size=16)
        self.edge = MODELS.EdgeLevelRNN(8, 16, 4)

    def test_encoder_round_trip_with_full_window(self):
        graph = nx.cycle_graph(8)
        encoded = encode_graph(graph, 12, np.random.default_rng(42))
        adj = graph_rnn_generate.m_seq_to_adj_mat(encoded, 12)
        self.assertTrue(nx.is_isomorphic(graph, nx.from_numpy_array(adj + adj.T)))

    def test_masked_loss_and_gradients(self):
        targets, lengths = make_batch([nx.path_graph(3), nx.path_graph(2)], 12, np.random.default_rng(42))
        loss, count = teacher_forced_loss(self.node, self.edge, targets, lengths)
        self.assertEqual(count, 4)
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in self.node.parameters() if p.grad is not None), 0)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in self.edge.parameters() if p.grad is not None), 0)
        for module in [self.node, self.edge]:
            for p in module.parameters():
                p.data.zero_()
        loss, count = teacher_forced_loss(self.node, self.edge, targets, lengths)
        self.assertAlmostEqual(float(loss.detach()), count*np.log(2), places=5)

    def test_padding_rows_do_not_affect_loss(self):
        targets, lengths = make_batch([nx.path_graph(5), nx.path_graph(2)], 12, np.random.default_rng(42))
        original, count = teacher_forced_loss(self.node, self.edge, targets, lengths)
        targets[1, 1:] = 1.0
        changed, other_count = teacher_forced_loss(self.node, self.edge, targets, lengths)
        torch.testing.assert_close(original, changed)
        self.assertEqual(count, other_count)

    def test_batch_one_sampler_matches_existing_sampler(self):
        # RandomState matches the existing sampler's np.random.random stream.
        models = (self.node, self.edge, 12, graph_rnn_generate.rnn_edge_gen, "undirected")
        for size in [1, 2, 5, 15]:
            np.random.seed(123)
            with torch.no_grad():
                original = graph_rnn_generate.generate(size, *models)
            batched = generate_batch(size, models, 1, np.random.RandomState(123))[0]
            np.testing.assert_array_equal(original, batched)

    def test_singleton_and_missing_graph_alignment(self):
        for generated in [nx.empty_graph(0), nx.empty_graph(1)]:
            result = topology_alignment(nx.empty_graph(1), generated, 3, 42)
            self.assertEqual(result["permutation"].tolist(), [0])


if __name__ == "__main__":
    unittest.main()
