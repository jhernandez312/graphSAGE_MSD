import networkx as nx

from msd_dataset import build_structural_features

graph = nx.Graph()
graph.add_edges_from([(0, 1), (1, 2), (1, 3)])

features = build_structural_features(graph)
print(features)
print(features.shape)
