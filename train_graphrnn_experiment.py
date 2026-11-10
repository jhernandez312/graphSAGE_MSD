"""Train GraphRNN controls with parent-grouped splits and masked teacher forcing.

The architecture and adjacency encoding match this repository's generator.
Model selection uses validation adjacency negative log likelihood, never room
labels or test graphs. Singletons have no edges and are generated directly
when the requested node count is one.
"""
import argparse
import importlib.util
import json
import pathlib
import pickle
import random
import time

import networkx as nx
import numpy as np
import torch


ROOT = pathlib.Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("graphrnn_experiment_model", ROOT / "ablation_GraphRNN/graph-rnn/model.py")
MODELS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODELS)


def encode_graph(graph, m, rng):
    """Random-root BFS, newest predecessor first; zero padding is not a target."""
    nodes = list(graph.nodes)
    permuted = list(rng.permutation(len(nodes)))
    relabel = {nodes[old]: new for new, old in enumerate(permuted)}
    graph = nx.relabel_nodes(graph, relabel, copy=True)
    order = list(nx.bfs_tree(graph, source=0))
    if len(order) != len(graph):
        raise ValueError("GraphRNN examples must be connected")
    adjacency = nx.to_numpy_array(graph, nodelist=order, dtype=np.float32)
    target = np.zeros((max(1, len(graph) - 1), m), dtype=np.float32)
    for row in range(1, len(graph)):
        count = min(row, m)
        target[row - 1, :count] = adjacency[row, row-count:row][::-1]
    return target


def make_batch(graphs, m, rng):
    targets = [encode_graph(g, m, rng) for g in graphs]
    lengths = torch.tensor([len(t) for t in targets])
    y = torch.zeros(len(graphs), int(lengths.max()), m)
    for i, target in enumerate(targets):
        y[i, :len(target)] = torch.from_numpy(target)
    return y, lengths


def teacher_forced_loss(node_model, edge_model, targets, lengths):
    """Loss only on real rows and predecessors; both RNN inputs are shifted."""
    batch, steps, width = targets.shape
    graph_inputs = torch.ones_like(targets)
    graph_inputs[:, 1:] = targets[:, :-1]
    node_model.reset_hidden()
    h = node_model(graph_inputs, lengths)
    row_mask = torch.arange(steps)[None, :] < lengths[:, None]
    row_h = h[row_mask]
    row_targets = targets[row_mask]
    edge_lengths = (torch.arange(steps)[None, :].expand(batch, -1)[row_mask] + 1).clamp(max=width)
    edge_inputs = torch.ones((*row_targets.shape, 1))
    edge_inputs[:, 1:, 0] = row_targets[:, :-1]
    edge_model.set_first_layer_hidden(row_h)
    logits = edge_model(edge_inputs, edge_lengths, return_logits=True).squeeze(-1)
    edge_mask = torch.arange(logits.shape[1])[None, :] < edge_lengths[:, None]
    losses = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, row_targets[:, :logits.shape[1]], reduction="none")
    return losses[edge_mask].sum(), int(edge_mask.sum())


def load_partitions(data_root, manifest, components, max_nodes):
    groups = {"train": [], "validation": []}
    stats = {}
    for partition, key in [("train", "train_parent_ids"), ("validation", "validation_parent_ids")]:
        stat = {"parents": len(manifest[key]), "examples": 0, "singletons": 0,
                "disconnected_parents_excluded": 0, "oversize_examples": 0, "undersize_examples": 0}
        for parent in manifest[key]:
            with (data_root / "train/graph_in" / f"{parent}.pickle").open("rb") as f:
                graph = nx.Graph(pickle.load(f))
            graph.remove_edges_from(list(nx.selfloop_edges(graph)))
            if not components and not nx.is_connected(graph):
                stat["disconnected_parents_excluded"] += 1
                continue
            parts = sorted(nx.connected_components(graph), key=lambda nodes: min(nodes)) if components else [set(graph)]
            for component_id, nodes in enumerate(parts):
                subgraph = graph.subgraph(nodes).copy()
                if len(nodes) > max_nodes:
                    stat["oversize_examples"] += 1
                    continue
                if len(nodes) == 1:
                    stat["singletons"] += 1
                    continue
                if not components and len(nodes) < 4:
                    stat["undersize_examples"] += 1
                    continue
                subgraph.graph.update(parent_graph_id=parent, component_id=component_id)
                groups[partition].append(subgraph)
        stat["examples"] = len(groups[partition])
        stats[partition] = stat
    if not all(groups.values()):
        raise ValueError("Both train and validation must contain eligible graphs")
    return groups, stats


@torch.no_grad()
def validate(node, edge, batches):
    node.eval(); edge.eval()
    total, count = 0.0, 0
    for targets, lengths in batches:
        loss, size = teacher_forced_loss(node, edge, targets, lengths)
        total += float(loss); count += size
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path, default=ROOT / "results/component_comparison/comparison.json")
    parser.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "results/generated_component_experiment")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["whole_graphs", "components"], required=True)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--init-checkpoint", type=pathlib.Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    manifest = json.loads(args.manifest.read_text())["manifest"]
    config = {"model": {"edge_model": "rnn", "GraphRNN": {"embedding_size": 32, "hidden_size": 64, "num_layers": 4},
                        "EdgeRNN": {"embedding_size": 8, "hidden_size": 16, "num_layers": 4}},
              "data": {"dataset": "swiss", "graph_dir": str(args.data_root / "train/graph_in"), "m": 12,
                       "bfs": True, "split_components": args.mode == "components", "max_nodes": 36},
              "train": {"steps": args.steps, "batch_size": 32, "lr": 0.003,
                        "lr_schedule_milestones": [2400, 3000], "lr_schedule_gamma": 0.3,
                        "seed": args.seed, "initialization": str(args.init_checkpoint) if args.init_checkpoint else "from_scratch"}}
    groups, stats = load_partitions(args.data_root, manifest, args.mode == "components", 36)
    print(json.dumps(stats), flush=True)
    node = MODELS.GraphLevelRNN(input_size=12, output_size=16, **config["model"]["GraphRNN"])
    edge = MODELS.EdgeLevelRNN(**config["model"]["EdgeRNN"])
    if args.init_checkpoint:
        state = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        node.load_state_dict(state["node_model"]); edge.load_state_dict(state["edge_model"])
    parameters = list(node.parameters()) + list(edge.parameters())
    optimizer = torch.optim.Adam(parameters, lr=config["train"]["lr"])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[2400, 3000], gamma=0.3)
    rng = np.random.default_rng(args.seed)
    validation_rng = np.random.default_rng(2026)
    validation_batches = [make_batch(groups["validation"][i:i+32], 12, validation_rng)
                          for i in range(0, len(groups["validation"]), 32)]
    out = args.out_dir / f"generator_{args.mode}_seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf"); history = []; started = time.monotonic(); loss_sum = 0.0
    for step in range(1, args.steps + 1):
        node.train(); edge.train()
        selected = rng.integers(0, len(groups["train"]), size=32)
        targets, lengths = make_batch([groups["train"][i] for i in selected], 12, rng)
        optimizer.zero_grad()
        loss, count = teacher_forced_loss(node, edge, targets, lengths)
        loss = loss / count
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 5.0)
        optimizer.step(); scheduler.step()
        loss_sum += float(loss.detach())
        if step % args.validate_every == 0 or step == args.steps:
            val_loss = validate(node, edge, validation_batches)
            history.append({"step": step, "train_nll": loss_sum / (args.validate_every if step % args.validate_every == 0 else step % args.validate_every),
                            "validation_nll": val_loss, "elapsed_seconds": time.monotonic() - started})
            loss_sum = 0.0
            checkpoint = {"config": config, "global_step": step,
                          "node_model": node.state_dict(), "edge_model": edge.state_dict(),
                          "validation_nll": val_loss, "stats": stats, "manifest": manifest}
            torch.save(checkpoint, out / "last.pt")
            if val_loss < best:
                best = val_loss
                torch.save(checkpoint, out / "best.pt")
            (out / "training.json").write_text(json.dumps({"config": config, "stats": stats, "history": history,
                                                           "best_validation_nll": best, "manifest": manifest}, indent=2) + "\n")
            print(f"{args.mode} step={step}/{args.steps} train_nll={history[-1]['train_nll']:.5f} val_nll={val_loss:.5f} elapsed={time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
