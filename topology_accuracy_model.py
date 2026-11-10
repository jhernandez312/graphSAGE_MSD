"""Reusable topology-only room classifiers and structural feature recipes.

No node IDs, attributes, geometry, zoning, or room targets enter the features.
Feature statistics are fitted on training parents only and saved with weights.
"""
import networkx as nx
import numpy as np
import torch
from torch import nn
from torch_geometric.nn import SAGEConv

from msd_dataset import build_structural_features
from msd_model import Model


# Bedroom and Livingroom are the only interchangeable labels in this experiment.
ROOM_GROUP = torch.tensor([0, 0, 1, 2, 3, 4, 5, 6, 7])
EXTRA_NAMES = [
    "log_component_size", "density", "log_degree", "neighbor_degree_mean",
    "neighbor_degree_max", "neighbor_degree_min", "neighbor_degree_std",
    "neighbor_leaf_fraction", "two_hop_fraction", "three_hop_fraction",
    "closeness", "harmonic", "eccentricity", "core_number", "log_triangles",
    "articulation", "incident_bridge_fraction", "junction_distance",
    "random_walk_return_2", "random_walk_return_3", "random_walk_return_4",
    "random_walk_return_5", "random_walk_return_6",
] + [f"neighbor_degree_bin_{i}" for i in range(6)]


def structural_features(graph, recipe="basic"):
    """Rows always follow numeric node IDs, including unordered graph views."""
    if recipe not in {"basic", "rich"}:
        raise ValueError(recipe)
    # Match training's adjacency-only graphs even when a raw input pickle
    # contains attributes named "weight" on its edges.
    topology=nx.Graph()
    topology.add_nodes_from(graph.nodes)
    topology.add_edges_from(graph.edges())
    graph=topology
    n = len(graph)
    base = build_structural_features(graph)
    if recipe == "basic":
        return base
    if n == 0:
        return torch.empty((0, 6 + len(EXTRA_NAMES)), dtype=torch.float32)
    degrees = np.array([graph.degree(i) for i in range(n)], dtype=float)
    adjacency = nx.to_numpy_array(graph, nodelist=range(n), weight=None)
    walk = np.divide(adjacency, degrees[:, None], out=np.zeros_like(adjacency),
                     where=degrees[:, None] > 0)
    power = walk.copy()
    returns = []
    for _ in range(2, 7):
        power = power @ walk
        returns.append(np.diag(power).copy())
    core = nx.core_number(graph)
    triangles = nx.triangles(graph)
    articulation = set(nx.articulation_points(graph))
    bridges = {frozenset(e) for e in nx.bridges(graph)}
    distances = dict(nx.all_pairs_shortest_path_length(graph))
    junctions = set(np.flatnonzero(degrees >= 3))
    rows = []
    for i in range(n):
        neighbors = list(graph.neighbors(i))
        nd = degrees[neighbors]
        ds = distances[i]
        reachable = max(1, len(ds) - 1)
        total_distance = sum(ds.values())
        close = ((len(ds)-1) / total_distance * (len(ds)-1) / max(1,n-1)
                 if total_distance else 0.0)
        harmonic = sum(1/d for d in ds.values() if d) / max(1,n-1)
        hist = np.bincount(np.minimum(nd.astype(int), 5), minlength=6) / max(1,len(nd))
        rows.append([
            np.log1p(n), nx.density(graph), np.log1p(degrees[i]),
            nd.mean() if len(nd) else 0, nd.max() if len(nd) else 0,
            nd.min() if len(nd) else 0, nd.std() if len(nd) else 0,
            float(np.mean(nd == 1)) if len(nd) else 0,
            sum(0 < d <= 2 for d in ds.values()) / max(1,n-1),
            sum(0 < d <= 3 for d in ds.values()) / max(1,n-1),
            close, harmonic, max(ds.values()) / reachable,
            core[i], np.log1p(triangles[i]), float(i in articulation),
            sum(frozenset((i,j)) in bridges for j in neighbors) / max(1,len(neighbors)),
            min((ds[j] for j in junctions if j in ds), default=n) / max(1,n-1),
            *[r[i] for r in returns], *hist,
        ])
    return torch.cat([base, torch.tensor(np.array(rows), dtype=torch.float32)], dim=1)


class TopologyClassifier(nn.Module):
    def __init__(self, config, mean, scale, seed=42):
        super().__init__()
        torch.manual_seed(seed)
        self.config = config
        self.register_buffer("feature_mean", torch.as_tensor(mean).float())
        self.register_buffer("feature_scale", torch.as_tensor(scale).float())
        width, depth = config.get("width", 48), config.get("depth", 3)
        self.legacy = config.get("legacy", False)
        if self.legacy:
            self.net = Model(SAGEConv, len(mean), 9, hidden_channels=width,
                             n_hidden=depth, seed=seed)
        elif config.get("mlp", False):
            self.net = nn.Sequential(nn.Linear(len(mean), width), nn.ReLU(),
                                     nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 9))
        else:
            self.input = nn.Linear(len(mean), width)
            aggr = ["mean", "max"] if config.get("multi", False) else "mean"
            self.layers = nn.ModuleList([SAGEConv(width, width, aggr=aggr) for _ in range(depth)])
            self.head = nn.Sequential(nn.Linear(width * (depth+1), width), nn.ReLU(),
                                      nn.Linear(width, 9))

    def forward(self, x, edge_index):
        x = (x - self.feature_mean) / self.feature_scale
        if self.legacy or self.config.get("mlp", False):
            return self.net(x, edge_index) if self.legacy else self.net(x)
        h = torch.relu(self.input(x))
        states = [h]
        for layer in self.layers:
            update = torch.relu(layer(h, edge_index))
            h = torch.nn.functional.dropout(update, p=self.config.get("dropout", .1),
                                            training=self.training)
            states.append(h)
        return self.head(torch.cat(states, dim=1))


def room_loss(logits, targets, class_weights=None, group_weight=0.0):
    exact = torch.nn.functional.cross_entropy(logits, targets, weight=class_weights)
    if not group_weight:
        return exact
    # Log-sum-exp gives the probability of the allowed group, without arbitrary
    # node identities to break genuine graph symmetries.
    logp = logits.log_softmax(1)
    mapping = ROOM_GROUP.to(logits.device)
    grouped = torch.stack([torch.logsumexp(logp[:, mapping == i], dim=1)
                           for i in range(8)], dim=1)
    coarse = torch.nn.functional.nll_loss(grouped, mapping[targets])
    return (1-group_weight) * exact + group_weight * coarse


def load_topology_classifier(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("model_name")=="sage" and saved.get("in_channels")==6:
        if saved.get("semantic_feature_dim",0):
            raise ValueError("Expected a topology-only conventional checkpoint")
        model=Model(SAGEConv,6,9,hidden_channels=saved.get("hidden_channels",16),
                    n_hidden=saved["n_hidden"],feature_mask=saved.get("feature_mask"),
                    feature_dropout=saved.get("feature_dropout",0))
        model.load_state_dict(saved["model_state_dict"])
        model.eval()
        saved["config"]={"recipe":"basic","legacy":True}
        return model,saved
    model = TopologyClassifier(saved["config"], saved["feature_mean"], saved["feature_scale"])
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    return model, saved


def decode_probabilities(probabilities, decision_policy="fine", group_logit_bias=None):
    """Return fine labels, optionally optimizing the allowed eight-group task.

    A winning Bedroom/Livingroom group is reported as its more likely fine
    label. A tenth probability column is reserved for missing generated nodes.
    """
    if decision_policy == "fine":
        return probabilities.argmax(1)
    if decision_policy != "group_sum":
        raise ValueError(decision_policy)
    mapping=ROOM_GROUP.to(probabilities.device)
    grouped=torch.stack([probabilities[:,:9][:,mapping==i].sum(1) for i in range(8)],1)
    logits=grouped.clamp_min(1e-12).log()
    if group_logit_bias is not None:
        bias=torch.as_tensor(group_logit_bias,device=logits.device,dtype=logits.dtype)
        if bias.shape != (8,):
            raise ValueError("Expected eight group calibration offsets")
        logits=logits+bias
    chosen=logits.argmax(1)
    representatives=torch.tensor([0,2,3,4,5,6,7,8],device=chosen.device)
    predicted=representatives[chosen]
    habitable=chosen==0
    predicted[habitable]=probabilities[habitable,:2].argmax(1)
    if probabilities.shape[1]==10:
        predicted[probabilities[:,:9].sum(1)==0]=9
    return predicted
