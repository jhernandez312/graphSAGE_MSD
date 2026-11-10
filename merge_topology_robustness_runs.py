"""Merge separate validation-only profile sweeps, then apply the same selection rule."""
import argparse
import json
import pathlib

from train_topology_robustness import finalize_selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=pathlib.Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("results/topology_robustness"))
    args = parser.parse_args()
    reports = [json.loads((p / "validation_selection.json").read_text()) for p in args.sources]
    merged = reports[0].copy()
    merged["runs"] = []; merged["profiles"] = {}
    seen = set()
    for report in reports:
        for key in ["manifest", "epochs", "seeds", "augmentation_seed", "validation_corruption_seed", "baseline", "input_ordering_version"]:
            if report.get(key, 1) != merged.get(key, 1):
                raise ValueError(f"Incompatible validation sweeps: {key}")
        merged["profiles"].update(report["profiles"])
        for run in report["runs"]:
            key = (run["profile"], run["seed"])
            if key in seen:
                raise ValueError(f"Duplicate training run: {key}")
            if not pathlib.Path(run["checkpoint"]).is_file():
                raise ValueError(f"Missing checkpoint: {run['checkpoint']}")
            seen.add(key); merged["runs"].append(run)
    merged["selection_sources"] = [str(p) for p in args.sources]
    finalize_selection(merged)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "validation_selection.json").write_text(json.dumps(merged, indent=2)+"\n")
    print("Validation-only selected profile:", merged["selected_profile"])


if __name__ == "__main__":
    main()
