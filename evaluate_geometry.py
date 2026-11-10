import argparse
import json
import pathlib
import pickle

import networkx as nx
import numpy as np
import torch
from shapely.geometry import Polygon
from torch_geometric.data import Data


def load_node_geometry(path):
    graph_path = pathlib.Path(path)
    if graph_path.suffix in {".pickle", ".pkl"}:
        with graph_path.open("rb") as stream:
            graph = pickle.load(stream)
        if not isinstance(graph, nx.Graph):
            raise ValueError(f"{path} does not contain a NetworkX graph.")
        return {
            node_id: attributes["geometry"]
            for node_id, attributes in graph.nodes(data=True)
            if attributes.get("geometry") is not None
        }

    if graph_path.suffix == ".pt":
        payload = torch.load(graph_path, map_location="cpu", weights_only=False)
        data = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(data, Data):
            raise ValueError(f"{path} does not contain a PyG Data object.")
        geometries = getattr(data, "geometry", None)
        if geometries is None:
            raise ValueError(
                f"{path} has no geometry. The current GraphRNN output contains only topology."
            )
        node_ids = getattr(data, "original_node_ids", torch.arange(data.num_nodes))
        if torch.is_tensor(node_ids):
            node_ids = node_ids.tolist()
        if torch.is_tensor(geometries):
            geometries = geometries.tolist()
        if len(geometries) != len(node_ids):
            raise ValueError("Geometry count does not match the number of graph nodes.")
        return dict(zip(node_ids, geometries))

    raise ValueError("Geometry inputs must be NetworkX .pickle/.pkl or PyG .pt files.")


def make_polygon(points, node_id, source):
    polygon = points if isinstance(points, Polygon) else Polygon(points)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    if polygon.is_empty or polygon.area <= 0:
        raise ValueError(f"Node {node_id} in {source} has invalid polygon geometry.")
    return polygon


def geometry_metrics(generated_path, reference_path):
    generated_geometry = load_node_geometry(generated_path)
    reference_geometry = load_node_geometry(reference_path)
    shared_node_ids = sorted(set(generated_geometry) & set(reference_geometry), key=str)
    if not shared_node_ids:
        raise ValueError("The generated and reference graphs have no matching node IDs.")

    reference_polygons = {
        node_id: make_polygon(reference_geometry[node_id], node_id, reference_path)
        for node_id in shared_node_ids
    }
    generated_polygons = {
        node_id: make_polygon(generated_geometry[node_id], node_id, generated_path)
        for node_id in shared_node_ids
    }

    bounds = np.array([polygon.bounds for polygon in reference_polygons.values()])
    graph_diagonal = float(
        np.hypot(bounds[:, 2].max() - bounds[:, 0].min(), bounds[:, 3].max() - bounds[:, 1].min())
    )
    graph_diagonal = max(graph_diagonal, 1e-12)

    node_metrics = []
    for node_id in shared_node_ids:
        generated = generated_polygons[node_id]
        reference = reference_polygons[node_id]
        union_area = generated.union(reference).area
        intersection_area = generated.intersection(reference).area
        iou = intersection_area / union_area if union_area > 0 else 0.0
        relative_area_error = abs(generated.area - reference.area) / reference.area
        centroid_distance = generated.centroid.distance(reference.centroid)
        node_metrics.append(
            {
                "node_id": node_id,
                "polygon_iou": iou,
                "relative_area_error": relative_area_error,
                "centroid_distance": centroid_distance,
                "normalized_centroid_distance": centroid_distance / graph_diagonal,
            }
        )

    return {
        "matched_nodes": len(shared_node_ids),
        "generated_nodes_with_geometry": len(generated_geometry),
        "reference_nodes_with_geometry": len(reference_geometry),
        "missing_generated_node_ids": sorted(
            set(reference_geometry) - set(generated_geometry), key=str
        ),
        "extra_generated_node_ids": sorted(
            set(generated_geometry) - set(reference_geometry), key=str
        ),
        "mean_polygon_iou": float(np.mean([item["polygon_iou"] for item in node_metrics])),
        "mean_relative_area_error": float(
            np.mean([item["relative_area_error"] for item in node_metrics])
        ),
        "mean_centroid_distance": float(
            np.mean([item["centroid_distance"] for item in node_metrics])
        ),
        "mean_normalized_centroid_distance": float(
            np.mean([item["normalized_centroid_distance"] for item in node_metrics])
        ),
        "per_node": node_metrics,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare real polygon geometry attached to corresponding graph nodes."
    )
    parser.add_argument("--generated-graph", required=True)
    parser.add_argument("--reference-graph", required=True)
    parser.add_argument("--output-json")
    args = parser.parse_args()

    try:
        metrics = geometry_metrics(args.generated_graph, args.reference_graph)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Matched nodes: {metrics['matched_nodes']}")
    print(f"Mean polygon IoU: {metrics['mean_polygon_iou']:.6f}")
    print(f"Mean relative area error: {metrics['mean_relative_area_error']:.6f}")
    print(
        "Mean normalized centroid distance: "
        f"{metrics['mean_normalized_centroid_distance']:.6f}"
    )

    if args.output_json:
        output_path = pathlib.Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Saved geometry metrics to {output_path}")


if __name__ == "__main__":
    main()
