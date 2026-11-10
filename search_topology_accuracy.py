"""Validation-only search for exact and Bedroom/Livingroom-tolerant accuracy.

Train this first; evaluate_topology_accuracy_search.py opens test data only after
the selected ensembles and their member checkpoints have been frozen.
"""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from msd_dataset import MSDFloorplanGraphDataset
from msd_train import grouped_split
from topology_accuracy_model import (ROOM_GROUP, TopologyClassifier, room_loss,
                                     structural_features, load_topology_classifier)
from topology_augmentation import data_graph, perturb_graph, rebuild_topology


CANDIDATES = {
    "basic_balanced": dict(recipe="basic", legacy=True, width=16, depth=2, balance=.5),
    "basic_wide": dict(recipe="basic", legacy=True, width=64, depth=3),
    "rich_mlp": dict(recipe="rich", mlp=True, width=64),
    "rich_sage": dict(recipe="rich", width=48, depth=2),
    "rich_deep": dict(recipe="rich", width=64, depth=4),
    "rich_multi": dict(recipe="rich", width=48, depth=3, multi=True),
    "rich_balanced": dict(recipe="rich", width=48, depth=3, balance=.5),
    "rich_group": dict(recipe="rich", width=48, depth=3, group_weight=.75),
    "rich_noise": dict(recipe="rich", width=48, depth=3, noise=.35),
    "rich_multi_noise": dict(recipe="rich", width=48, depth=3, multi=True, noise=.35),
    "rich_group_noise": dict(recipe="rich", width=48, depth=3, group_weight=.75, noise=.35),
    "basic_noise": dict(recipe="basic", width=48, depth=3, noise=.35),
}
OBJECTIVES = ["exact", "tolerant", "robust_tolerant"]


def features_for(items, recipe):
    if recipe == "rich":
        return items
    result = []
    for d in items:
        v = d.clone()
        v.x = d.x[:, :6].clone()
        result.append(v)
    return result


def prepare_train(root, out):
    path = out / "training_data_v2.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    ds = MSDFloorplanGraphDataset(str(root / "train/graph_in"), str(root / "train/graph_out"),
                                 use_output_semantics=False, split_components=True)
    items = list(ds)
    train_indices, val_indices = grouped_split(items, .1, 42)
    train = [items[i] for i in train_indices]
    val = [items[i] for i in val_indices]
    manifest = {"train_parent_ids": sorted({int(d.graph_id) for d in train}),
                "validation_parent_ids": sorted({int(d.graph_id) for d in val})}
    # Verify identity with all previous experiments; never split sibling graphs.
    previous = Path("results/component_comparison/comparison.json")
    if previous.exists():
        old = json.loads(previous.read_text())["manifest"]
        assert all(old[k] == manifest[k] for k in manifest)
    rng_train = np.random.default_rng(20261028)
    rng_val = np.random.default_rng(20261029)
    banks = {}
    for split, originals, rng in [("train", train, rng_train), ("validation", val, rng_val)]:
        enriched, noisy = [], []
        for index, data in enumerate(originals):
            graph = data_graph(data)
            clean = data.clone()
            clean.x = structural_features(graph, "rich")
            enriched.append(clean)
            # A fixed train-only view per graph, with three corruption types and
            # two strengths. All features are rebuilt from the changed edges.
            noise_graph = perturb_graph(graph, ["drop", "add", "rewire"][index % 3],
                                        [.1, .2][(index // 3) % 2], rng)
            noisy_data = rebuild_topology(data, noise_graph)
            noisy_data.x = structural_features(noise_graph, "rich")
            noisy.append(noisy_data)
            if (index+1) % 1500 == 0:
                print(f"Prepared {split} {index+1}/{len(originals)}", flush=True)
        banks[split] = enriched
        banks[split + "_noise"] = noisy
    banks["manifest"] = manifest
    torch.save(banks, path)
    return banks


@torch.no_grad()
def probabilities(model, items):
    model.eval()
    return torch.cat([model(d.x, d.edge_index).softmax(1).cpu()
                      for d in DataLoader(items, batch_size=256)])


def scores(prob, target):
    pred = prob.argmax(1)
    exact = float((pred == target).float().mean())
    tolerant = float((ROOM_GROUP[pred] == ROOM_GROUP[target]).float().mean())
    cm = torch.bincount(target*9 + pred, minlength=81).reshape(9,9).float()
    tp = cm.diag()
    f1 = 2*tp/(cm.sum(0)+cm.sum(1)).clamp_min(1)
    return {"exact": exact, "tolerant": tolerant, "macro_f1": float(f1.mean())}


def train_one(name, config, seed, banks, out, epochs):
    record_path = out / f"{name}_seed_{seed}.json"
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record["epochs_requested"] != epochs or record["config"] != config:
            raise ValueError("Search configuration differs from saved run; use a new directory")
        return record
    started = time.monotonic()
    train = features_for(banks["train"], config["recipe"])
    val = features_for(banks["validation"], config["recipe"])
    val_noise = features_for(banks["validation_noise"], config["recipe"])
    train_noise = features_for(banks["train_noise"], config["recipe"]) if config.get("noise") else None
    all_x = torch.cat([d.x for d in train])
    mean, scale = all_x.mean(0), all_x.std(0).clamp_min(.001)
    # Keep the small original architecture recognizable, but standardize the
    # improved models using training data only.
    if config.get("legacy") and config["recipe"] == "basic":
        mean, scale = torch.zeros_like(mean), torch.ones_like(scale)
    model = TopologyClassifier(config, mean, scale, seed)
    counts = torch.bincount(torch.cat([d.y for d in train]), minlength=9).float()
    exponent = config.get("balance", 0)
    weights = (counts.sum() / counts.clamp_min(1)).pow(exponent) if exponent else None
    if weights is not None:
        weights = weights / weights.mean()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0001)
    val_y = torch.cat([d.y for d in val])
    best = {k:-1 for k in OBJECTIVES}
    checkpoints, history = {}, []
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs+1):
        examples = train
        if train_noise is not None:
            mask = rng.random(len(train)) < config["noise"]
            examples = [train_noise[i] if mask[i] else d for i,d in enumerate(train)]
        loader = DataLoader(examples, batch_size=128, shuffle=True,
                            generator=torch.Generator().manual_seed(seed*1000+epoch))
        model.train()
        for batch in loader:
            optimizer.zero_grad()
            loss = room_loss(model(batch.x, batch.edge_index), batch.y, weights,
                             config.get("group_weight", 0))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        scheduler.step()
        if epoch % 5 and epoch != 1:
            continue
        clean_p = probabilities(model, val)
        noisy_p = probabilities(model, val_noise)
        clean = scores(clean_p, val_y)
        noisy = scores(noisy_p, val_y)
        values = {"exact": clean["exact"], "tolerant": clean["tolerant"],
                  "robust_tolerant": .5*(clean["tolerant"]+noisy["tolerant"])}
        history.append({"epoch":epoch, "clean":clean, "noise":noisy})
        for objective, value in values.items():
            if value > best[objective]:
                best[objective] = value
                path = out / f"{name}_seed_{seed}_{objective}.pt"
                torch.save({"config":config, "seed":seed, "epoch":epoch,
                            "input_ordering_version":2, "feature_mean":mean,
                            "feature_scale":scale, "model_state_dict":model.state_dict(),
                            "validation":history[-1], "selection_objective":objective}, path)
                torch.save({"clean":clean_p,"noise":noisy_p}, path.with_suffix(".validation.pt"))
                checkpoints[objective] = str(path.resolve())
        if epoch % 30 == 0 or epoch == 1:
            print(f"{name} seed={seed} epoch={epoch}: exact={clean['exact']:.4f} "
                  f"tolerant={clean['tolerant']:.4f} noisy={noisy['tolerant']:.4f}", flush=True)
    record = {"candidate":name, "config":config, "seed":seed, "best_validation":best,
              "checkpoints":checkpoints, "history":history, "epochs_requested":epochs,
              "elapsed_seconds":time.monotonic()-started}
    record_path.write_text(json.dumps(record,indent=2)+"\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results/topology_accuracy_search_v2"))
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    banks = prepare_train(args.data_root, args.out_dir)
    report = {"input_ordering_version":2, "data_root":str(args.data_root.resolve()),
              "manifest":banks["manifest"], "allowed_equivalence":[["Bedroom","Livingroom"]],
              "selection_protocol":"12 configurations screened on seed 42; top 2 per objective repeated on seeds 43/44; select individual-seed and cross-seed probability ensembles using validation only. Test labels never enter this script. Previous test analysis informed the hypotheses, so this is not a pristine final holdout.",
              "epochs":args.epochs, "runs":[]}
    for name, config in CANDIDATES.items():
        report["runs"].append(train_one(name,config,42,banks,args.out_dir,args.epochs))
        (args.out_dir/"search.json").write_text(json.dumps(report,indent=2)+"\n")
    shortlisted = set()
    for objective in OBJECTIVES:
        ranked = sorted(report["runs"], key=lambda r:r["best_validation"][objective], reverse=True)
        shortlisted.update(r["candidate"] for r in ranked[:2])
    report["shortlisted"] = sorted(shortlisted)
    print(f"Repeating validation shortlist: {sorted(shortlisted)}", flush=True)
    for name in sorted(shortlisted):
        for seed in [43,44]:
            report["runs"].append(train_one(name,CANDIDATES[name],seed,banks,args.out_dir,args.epochs))
            (args.out_dir/"search.json").write_text(json.dumps(report,indent=2)+"\n")
    target = torch.cat([d.y for d in banks["validation"]])
    report["selected"] = {}
    report["validation_ensembles"] = []
    for objective in OBJECTIVES:
        choices = []
        # Compare three-seed ensembles per shortlisted architecture, plus an
        # ensemble of the two best architectures by their seed-42 validation.
        ensembles = {name:[r["checkpoints"][objective] for r in report["runs"] if r["candidate"]==name]
                     for name in sorted(shortlisted)}
        top_names = sorted(shortlisted, key=lambda name:next(r for r in report["runs"]
                           if r["candidate"]==name and r["seed"]==42)["best_validation"][objective], reverse=True)[:2]
        ensembles["top_two_architectures"] = sum([ensembles[n] for n in top_names],[])
        for name, paths in ensembles.items():
            ps = [torch.load(Path(p).with_suffix(".validation.pt"),weights_only=True) for p in paths]
            clean = scores(torch.stack([p["clean"] for p in ps]).mean(0), target)
            noisy = scores(torch.stack([p["noise"] for p in ps]).mean(0), target)
            value = (.5*(clean["tolerant"]+noisy["tolerant"]) if objective=="robust_tolerant" else clean[objective])
            item = {"objective":objective, "name":name, "checkpoints":paths,
                    "clean":clean, "noise":noisy, "selection_score":value}
            choices.append(item)
            report["validation_ensembles"].append(item)
        # Single-seed alternatives are eligible only on the same validation
        # objective; never choose a lucky seed using test performance.
        for r in report["runs"]:
            choices.append({"objective":objective,"name":f"{r['candidate']}_seed_{r['seed']}",
                            "checkpoints":[r["checkpoints"][objective]],
                            "selection_score":r["best_validation"][objective]})
        report["selected"][objective] = max(choices,key=lambda r:r["selection_score"])
        print("SELECTED",objective,report["selected"][objective],flush=True)
    report["selection_frozen"] = True
    (args.out_dir/"search.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
