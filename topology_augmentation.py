"""Topology-only measurement-noise augmentation with unchanged node identities."""
import networkx as nx
import numpy as np
import torch

from msd_dataset import build_structural_features


def perturb_graph(graph, kind, rate, rng):
    if kind not in {"drop", "add", "rewire"}:
        raise ValueError(f"Unknown corruption: {kind}")
    if not 0 <= rate <= 1:
        raise ValueError("rate must be in [0, 1]")
    result = graph.copy()
    if not rate or not graph.number_of_edges():
        return result
    edges = list(graph.edges())
    count = min(len(edges), int(round(rate * len(edges))))
    nonedges = list(nx.non_edges(graph)) if kind in {"add", "rewire"} else []
    if kind == "rewire":
        count = min(count, len(nonedges))
    if count == 0:
        return result
    if kind in {"drop", "rewire"}:
        chosen = rng.choice(len(edges), size=count, replace=False)
        result.remove_edges_from([edges[i] for i in chosen])
    if kind in {"add", "rewire"}:
        # For replacement, forbid restoring removed edges. This gives exactly
        # count deletions and count additions when enough original nonedges exist.
        chosen = rng.choice(len(nonedges), size=min(count, len(nonedges)), replace=False)
        result.add_edges_from([nonedges[i] for i in chosen])
    return result


def rebuild_topology(data, graph):
    """Never reuse clean topology features after changing connections."""
    if list(graph.nodes) != list(range(data.num_nodes)):
        raise ValueError("Expected unchanged contiguous node identities")
    result = data.clone()
    result.x = build_structural_features(graph)
    edges = []
    for u, v in graph.edges():
        edges.extend([(u, v), (v, u)])
    result.edge_index = (torch.tensor(edges, dtype=torch.long).t().contiguous()
                         if edges else torch.empty((2, 0), dtype=torch.long))
    return result


def data_graph(data):
    graph = nx.Graph()
    graph.add_nodes_from(range(data.num_nodes))
    graph.add_edges_from(data.edge_index.t().tolist())
    return graph


def corruption_views(items, kinds, rates, seed, draws=1):
    """Precompute reproducible views; epochs independently select clean/noisy views.

    Bounded banks avoid repeated expensive centrality calculations. Node IDs,
    room targets, and component membership are preserved even if noise fragments
    the input graph. No component relabeling follows corruption.
    """
    banks = []
    for kind in kinds:
        for rate in rates:
            for draw in range(draws):
                rng = np.random.default_rng(np.random.SeedSequence([seed, len(banks), draw]))
                views = []
                for data in items:
                    graph = perturb_graph(data_graph(data), kind, rate, rng)
                    views.append(rebuild_topology(data, graph))
                banks.append({"kind": kind, "rate": rate, "draw": draw, "items": views})
                print(f"Built {kind} rate={rate} draw={draw}: {len(views)} topology-only examples", flush=True)
    return banks
