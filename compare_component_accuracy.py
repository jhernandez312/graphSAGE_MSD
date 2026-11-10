"""Matched, inference-faithful whole-graph versus component training experiment."""
import argparse
import json
import pathlib
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv

from msd_dataset import MSDFloorplanGraphDataset
from msd_model import Model
from msd_train import grouped_split
from utils import accuracy, classification_metrics
from visualize_inference import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path("results/component_comparison"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    for split in ("train", "test"):
        for folder in ("graph_in", "graph_out"):
            if not list((args.data_root / split / folder).glob("*.pickle")):
                parser.error(f"Missing graph files: {args.data_root / split / folder}")
    torch.set_num_threads(args.threads)
    previous_path = args.output_dir / "comparison.json"
    if previous_path.exists() and json.loads(previous_path.read_text()).get("input_ordering_version",1) != MSDFloorplanGraphDataset.input_ordering_version:
        parser.error("Existing outputs use legacy node ordering. Choose a new --output-dir to preserve them.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    report = {"data_root": str(args.data_root.resolve()), "epochs": args.epochs,
              "input_ordering_version": MSDFloorplanGraphDataset.input_ordering_version,
              "split_seed": args.split_seed, "seeds": args.seeds,
              "protocol": "Identical parent split, topology-only six-feature inputs, no output semantics; best validation accuracy checkpoint; test only after selection.",
              "runs": []}
    for components in (False, True):
        mode = "components" if components else "whole_graphs"
        datasets = {}
        for split in ("train", "test"):
            ds = MSDFloorplanGraphDataset(
                str(args.data_root / split / "graph_in"),
                str(args.data_root / split / "graph_out"),
                semantic_features="none", use_output_semantics=False,
                split_components=components,
            )
            datasets[split] = [ds[i] for i in range(len(ds))]
        indices, validation_indices = grouped_split(datasets["train"], 0.1, args.split_seed)
        train = [datasets["train"][i] for i in indices]
        val = [datasets["train"][i] for i in validation_indices]
        parent_ids = lambda items: sorted({int(d.graph_id.item()) for d in items})
        manifest = {"train_parent_ids": parent_ids(train), "validation_parent_ids": parent_ids(val),
                    "test_parent_ids": parent_ids(datasets["test"])}
        if set(manifest["train_parent_ids"] + manifest["validation_parent_ids"]) & set(manifest["test_parent_ids"]):
            raise ValueError("Training/test parent IDs overlap")
        if "manifest" in report and report["manifest"] != manifest:
            raise ValueError("Whole-graph and component parent splits differ")
        report["manifest"] = manifest
        print(f"{mode}: train={len(train)}, validation={len(val)}, test={len(datasets['test'])}", flush=True)
        val_loader = DataLoader(val, batch_size=128)
        test_loader = DataLoader(datasets["test"], batch_size=128)
        for seed in args.seeds:
            started = time.monotonic()
            # Explicit model seed also controls initialization for each repeat.
            model = Model(SAGEConv, 6, 9, seed=seed).to(device)
            loader = DataLoader(train, batch_size=128, shuffle=True,
                                generator=torch.Generator().manual_seed(seed))
            optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.8)
            best, best_epoch, state = -1, None, None
            history = []
            for epoch in range(1, args.epochs + 1):
                model.train()
                for batch in loader:
                    optimizer.zero_grad()
                    loss = torch.nn.functional.cross_entropy(model(batch.x, batch.edge_index), batch.y)
                    loss.backward()
                    optimizer.step()
                scheduler.step()
                score = accuracy(model, val_loader)
                history.append(score)
                if score > best:
                    best, best_epoch = score, epoch
                    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if epoch % 20 == 0 or epoch == 1:
                    print(f"{mode} seed={seed} epoch={epoch}: val={score:.4f}", flush=True)
            model.load_state_dict(state)
            metrics = classification_metrics(model, test_loader, 9)
            checkpoint = {"model_state_dict": state, "model_name": "sage", "n_hidden": 2,
                          "in_channels": 6, "out_channels": 9, "feature_mode": "structural",
                          "semantic_features": "none", "base_feature_dim": 6,
                          "semantic_feature_dim": 0, "split_components": components,
                          "best_val_acc": best, "best_epoch": best_epoch, "seed": seed}
            checkpoint["input_ordering_version"] = MSDFloorplanGraphDataset.input_ordering_version
            torch.save(checkpoint, args.output_dir / f"{mode}_seed_{seed}.pt")
            report["runs"].append({"mode": mode, "seed": seed, "best_epoch": best_epoch,
                                   "validation_accuracy": best, "validation_history": history,
                                   "metrics": metrics, "elapsed_seconds": time.monotonic() - started})
            (args.output_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
            print(f"{mode} seed={seed}: TEST accuracy={metrics['node_accuracy']:.6f} macro-F1={metrics['macro_f1']:.6f}", flush=True)

    # Same existing checkpoint, two input treatments: separate from retraining.
    old, config = load_model("results/best_model.pt", device)
    report["existing_checkpoint"] = {}
    for components in (False, True):
        ds = MSDFloorplanGraphDataset(str(args.data_root / "test/graph_in"),
                                     str(args.data_root / "test/graph_out"),
                                     semantic_features=config.get("semantic_features", "none"),
                                     use_output_semantics=False, split_components=components)
        report["existing_checkpoint"]["components" if components else "whole_graphs"] = classification_metrics(
            old, DataLoader(ds, batch_size=128), 9)
    summaries = {}
    for mode in ("whole_graphs", "components"):
        runs = [r for r in report["runs"] if r["mode"] == mode]
        summaries[mode] = {metric: {"mean": float(np.mean([r['metrics'][metric] for r in runs])),
                                    "std": float(np.std([r['metrics'][metric] for r in runs], ddof=1)) if len(runs) > 1 else None}
                           for metric in ("node_accuracy", "macro_f1", "mean_parent_accuracy")}
    report["summary"] = summaries
    report["accuracy_delta_percentage_points"] = 100 * (summaries["components"]["node_accuracy"]["mean"] - summaries["whole_graphs"]["node_accuracy"]["mean"])
    (args.output_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"summary": summaries, "accuracy_delta_percentage_points": report["accuracy_delta_percentage_points"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
