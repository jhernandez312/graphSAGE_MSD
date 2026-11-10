import argparse
import json
import pathlib

import torch
from torch_geometric.loader import DataLoader

from msd_dataset import MSDFloorplanGraphDataset, ROOM_NAMES
from utils import classification_metrics
from visualize_inference import load_model


def class_name(class_id):
    if 0 <= class_id < len(ROOM_NAMES):
        return ROOM_NAMES[class_id]
    return str(class_id)


def print_report(metrics):
    print(f"Evaluated graphs: {metrics['num_graphs']}")
    print(f"Evaluated nodes: {metrics['num_nodes']}")
    print(f"Overall node accuracy: {metrics['node_accuracy']:.6f}")
    print(f"Mean per-example accuracy: {metrics['mean_graph_accuracy']:.6f}")
    print(f"Mean per-floorplan accuracy: {metrics['mean_parent_accuracy']:.6f}")
    print(f"Macro precision: {metrics['macro_precision']:.6f}")
    print(f"Macro recall: {metrics['macro_recall']:.6f}")
    print(f"Macro F1: {metrics['macro_f1']:.6f}")
    print(
        "Output-derived test features: "
        f"{'enabled' if metrics['output_derived_features'] else 'disabled'}"
    )

    print("\nPer-class metrics")
    print(f"{'Class':<18} {'Support':>8} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    for class_id, support in enumerate(metrics["support"]):
        if support == 0:
            continue
        print(
            f"{class_name(class_id):<18} {support:>8d} "
            f"{metrics['precision'][class_id]:>10.4f} "
            f"{metrics['recall'][class_id]:>10.4f} "
            f"{metrics['f1'][class_id]:>10.4f}"
        )

    print("\nConfusion matrix (rows=true, columns=predicted)")
    print(
        "Class order: "
        + ", ".join(
            f"{class_id}={class_name(class_id)}"
            for class_id in range(len(metrics["confusion_matrix"]))
        )
    )
    for row in metrics["confusion_matrix"]:
        print(" ".join(f"{value:6d}" for value in row))


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained room classifier without changing training."
    )
    parser.add_argument("--model-path", required=True, help="Path to a trained checkpoint")
    parser.add_argument("--graph-in-dir", required=True, help="Directory containing test graph inputs")
    parser.add_argument("--graph-out-dir", required=True, help="Directory containing test labels")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-json", help="Optional path for the complete metrics report")
    parser.add_argument("--split-components", action=argparse.BooleanOptionalAction, default=None,
                        help="Override checkpoint component policy (old checkpoints default to whole graphs)")
    parser.add_argument(
        "--allow-output-derived-features",
        action="store_true",
        help=(
            "Allow semantic inputs to use graph_out geometry/room types. "
            "Disabled by default to keep test labels separate from model inputs."
        ),
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(args.model_path, device)
    dataset = MSDFloorplanGraphDataset(
        graph_in_dir=args.graph_in_dir,
        graph_out_dir=args.graph_out_dir,
        keep_non_rooms=checkpoint.get("keep_non_rooms", False),
        num_zoning_types=checkpoint.get("num_zoning_types"),
        feature_mode=checkpoint.get("feature_mode", "structural"),
        semantic_features=checkpoint.get("semantic_features", "none"),
        use_output_semantics=args.allow_output_derived_features,
        split_components=(checkpoint.get("split_components", False)
                          if args.split_components is None else args.split_components),
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    metrics = classification_metrics(model, dataloader, checkpoint["out_channels"])
    metrics["output_derived_features"] = args.allow_output_derived_features
    metrics["input_ordering_version"] = dataset.input_ordering_version
    metrics["checkpoint_training_input_ordering_version"] = checkpoint.get("input_ordering_version", 1)
    metrics["split_components"] = dataset.split_components
    metrics["skipped_unlabeled_components"] = dataset.skipped_unlabeled_components
    print_report(metrics)

    if args.output_json:
        output_path = pathlib.Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved metrics to {output_path}")


if __name__ == "__main__":
    main()
