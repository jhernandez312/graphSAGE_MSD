"""Select topology-only robust GraphSAGE settings using validation data only."""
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
from topology_augmentation import corruption_views
from utils import accuracy
from visualize_inference import load_model


PROFILES = {
    "light_noise": {"noise_probability": 0.25, "rates": [0.05, 0.1], "feature_dropout": 0.0, "feature_mask": None},
    "mild_noise": {"noise_probability": 0.5, "rates": [0.05, 0.1], "feature_dropout": 0.0, "feature_mask": None},
    "mixed_noise": {"noise_probability": 0.5, "rates": [0.05, 0.1, 0.2], "feature_dropout": 0.0, "feature_mask": None},
    "mixed_noise_feature_dropout": {"noise_probability": 0.5, "rates": [0.05, 0.1, 0.2], "feature_dropout": 0.2, "feature_mask": None},
    "mixed_noise_local_features": {"noise_probability": 0.5, "rates": [0.05, 0.1, 0.2], "feature_dropout": 0.0, "feature_mask": [1, 1, 1, 0, 0, 1]},
}


def finalize_selection(report):
    candidates = []
    all_profiles = []
    for profile in dict.fromkeys(r["profile"] for r in report["runs"]):
        runs = [r for r in report["runs"] if r["profile"] == profile]
        if sorted(r["seed"] for r in runs) != sorted(report["seeds"]):
            raise ValueError(f"Incomplete seed set for {profile}")
        score = float(np.mean([r["selected_validation"]["selection_score"] for r in runs]))
        all_profiles.append((score, profile))
        if all(r["clean_guardrail_met"] for r in runs):
            candidates.append((score, profile))
    baseline_score = float(np.mean([r["selection_score"] for r in report["baseline"]]))
    winner_score, winner = max(candidates) if candidates else max(all_profiles)
    selected = winner if candidates and winner_score > baseline_score else "baseline"
    report.update(selected_profile=selected, eligible_robust_profile_exists=bool(candidates),
                  highest_scoring_robust_profile=winner,
                  selection_score=winner_score if selected != "baseline" else baseline_score,
                  test_data_used_for_selection=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/topology_robustness"))
    parser.add_argument("--baseline-dir", type=pathlib.Path, default=pathlib.Path("results/component_comparison"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--profiles", nargs="+", choices=list(PROFILES), default=list(PROFILES))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(pathlib.Path("results/component_comparison/comparison.json").read_text())["manifest"]
    ds = MSDFloorplanGraphDataset(str(args.data_root / "train/graph_in"), str(args.data_root / "train/graph_out"),
                                 semantic_features="none", use_output_semantics=False, split_components=True)
    train_parents = set(manifest["train_parent_ids"])
    validation_parents = set(manifest["validation_parent_ids"])
    if train_parents & validation_parents:
        raise ValueError("Overlapping parent splits")
    items = list(ds)
    for seed in args.seeds:
        _, baseline_config = load_model(args.baseline_dir / f"components_seed_{seed}.pt", torch.device("cpu"))
        if baseline_config.get("input_ordering_version", 1) != ds.input_ordering_version:
            raise ValueError("Baseline checkpoints use legacy node ordering. Retrain the clean comparison into a new directory, then pass it with --baseline-dir.")
    train = [d for d in items if int(d.graph_id.item()) in train_parents]
    validation = [d for d in items if int(d.graph_id.item()) in validation_parents]
    if len(train)+len(validation) != len(items):
        raise ValueError("Unmanifested training parents")
    print(f"Training components={len(train)}, validation components={len(validation)}. No test graphs loaded.", flush=True)
    kinds = ["drop", "add", "rewire"]
    rates = [0.05, 0.1, 0.2]
    train_banks = corruption_views(train, kinds, rates, seed=20261022)
    validation_banks = corruption_views(validation, kinds, rates, seed=20261023)
    clean_loader = DataLoader(validation, batch_size=1024)
    noisy_loader = DataLoader([d for bank in validation_banks for d in bank["items"]], batch_size=1024)
    report = {"protocol": "Topology-only; fixed parent split; clean/noisy training mixture; feature recomputation; nine deterministic corruption views per training component. Selection uses validation only.",
              "manifest": manifest, "epochs": args.epochs, "seeds": args.seeds,
              "augmentation_seed": 20261022, "validation_corruption_seed": 20261023,
              "corruption_kinds": kinds, "corruption_rates": rates,
              "selection_rule": "Best epoch maximizing 0.5*(clean validation accuracy + mean corrupted validation accuracy), subject to clean validation accuracy no more than 1 percentage point below its same-seed baseline. Select the profile with highest three-seed mean of that score, eligible in every seed.",
              "baseline": [], "runs": [], "profiles": PROFILES}
    report["baseline_dir"] = str(args.baseline_dir)
    report["input_ordering_version"] = ds.input_ordering_version
    selection_path = args.out_dir / "validation_selection.json"
    if selection_path.exists():
        existing = json.loads(selection_path.read_text())
        for key in ["manifest", "epochs", "seeds", "augmentation_seed", "validation_corruption_seed", "input_ordering_version"]:
            if existing.get(key, 1) != report[key]:
                raise ValueError(f"Existing selection differs in {key}; choose a new output directory")
        report["runs"] = existing["runs"]
    baseline_by_seed = {}
    for seed in args.seeds:
        model, _ = load_model(args.baseline_dir / f"components_seed_{seed}.pt", torch.device("cpu"))
        clean = accuracy(model, clean_loader); noisy = accuracy(model, noisy_loader)
        baseline_by_seed[seed] = clean
        report["baseline"].append({"seed": seed, "clean_validation_accuracy": clean,
                                    "noisy_validation_accuracy": noisy, "selection_score": (clean+noisy)/2})
    for profile_name in args.profiles:
        profile = PROFILES[profile_name]
        banks = [bank["items"] for bank in train_banks if bank["rate"] in profile["rates"]]
        for seed in args.seeds:
            if any(r["profile"] == profile_name and r["seed"] == seed for r in report["runs"]):
                continue
            started = time.monotonic()
            model = Model(SAGEConv, 6, 9, seed=seed, feature_mask=profile["feature_mask"], feature_dropout=profile["feature_dropout"])
            optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.8)
            rng = np.random.default_rng(seed)
            loader_generator = torch.Generator().manual_seed(seed)
            best = -1.0; best_any = -1.0; state = None; fallback_state = None; best_row = None; fallback_row = None
            history = []
            for epoch in range(1, args.epochs+1):
                selections = rng.integers(0, len(banks), size=len(train))
                noisy = rng.random(len(train)) < profile["noise_probability"]
                epoch_items = [banks[selections[i]][i] if noisy[i] else train[i] for i in range(len(train))]
                loader = DataLoader(epoch_items, batch_size=128, shuffle=True, generator=loader_generator)
                model.train()
                for batch in loader:
                    optimizer.zero_grad()
                    loss = torch.nn.functional.cross_entropy(model(batch.x, batch.edge_index), batch.y)
                    loss.backward(); optimizer.step()
                scheduler.step()
                clean = accuracy(model, clean_loader); corrupted = accuracy(model, noisy_loader)
                score = (clean+corrupted)/2
                eligible = clean >= baseline_by_seed[seed]-0.01
                row = {"epoch": epoch, "clean_validation_accuracy": clean, "noisy_validation_accuracy": corrupted,
                       "selection_score": score, "clean_guardrail_met": eligible}
                history.append(row)
                if score > best_any:
                    best_any = score; fallback_row = row
                    fallback_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if eligible and score > best:
                    best = score; best_row = row
                    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if epoch == 1 or epoch % 20 == 0:
                    print(f"{profile_name} seed={seed} epoch={epoch}: clean val={clean:.4f}, noisy val={corrupted:.4f}, eligible={eligible}", flush=True)
            eligible_run = state is not None
            selected = best_row if eligible_run else fallback_row
            checkpoint = {"model_state_dict": state if eligible_run else fallback_state, "model_name": "sage",
                          "n_hidden": 2, "in_channels": 6, "out_channels": 9, "feature_mode": "structural",
                          "semantic_features": "none", "base_feature_dim": 6, "semantic_feature_dim": 0,
                          "split_components": True, "seed": seed, "feature_mask": profile["feature_mask"],
                          "feature_dropout": profile["feature_dropout"], "robustness_profile": profile_name,
                          "augmentation": profile, "validation_selection": selected, "clean_guardrail_met": eligible_run}
            checkpoint["input_ordering_version"] = ds.input_ordering_version
            path = args.out_dir / f"{profile_name}_seed_{seed}.pt"
            torch.save(checkpoint, path)
            report["runs"].append({"profile": profile_name, "seed": seed, "checkpoint": str(path),
                                   "selected_validation": selected, "clean_guardrail_met": eligible_run,
                                   "history": history, "elapsed_seconds": time.monotonic()-started})
            (args.out_dir / "validation_selection.json").write_text(json.dumps(report, indent=2)+"\n")
            print(f"Finished {profile_name} seed={seed}: {selected}, elapsed={time.monotonic()-started:.1f}s", flush=True)
    finalize_selection(report)
    (args.out_dir / "validation_selection.json").write_text(json.dumps(report, indent=2)+"\n")
    print(f"SELECTED using validation only: {report['selected_profile']} (score={report['selection_score']:.5f})", flush=True)


if __name__ == "__main__":
    main()
