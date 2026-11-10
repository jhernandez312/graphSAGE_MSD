import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
from torch_geometric.utils import to_networkx
import networkx as nx
from msd_dataset import ROOM_NAMES

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

def visualize(d, bbs=None):
    G = to_networkx(d, to_undirected=True)
    plt.figure(figsize=(7,7))
    plt.axis('off')
    labels = {
        i: ROOM_NAMES[int(d.y[i])] if int(d.y[i]) < len(ROOM_NAMES) else str(int(d.y[i]))
        for i in range(len(d.y))
    }
    c = plt.get_cmap('Dark2').colors
    color = [c[i] for i in d.y]
    nx.draw_networkx(G, pos=nx.spring_layout(G, seed=42), with_labels=True, labels=labels, node_color=color, cmap='Dark2')
    plt.show()
    if bbs is not None:
        plt.figure(figsize=(7,7))
        for i, (xmin, ymin, xmax, ymax) in enumerate(bbs):
            rect = patches.Rectangle((xmin, ymin), xmax-xmin, ymax-ymin, edgecolor='k', facecolor=c[d.y[i]], alpha=0.9)
            plt.gca().add_patch(rect)
        plt.show()

@torch.no_grad()
def accuracy(model, dataloader):
    correct = 0
    num_nodes = 0
    model.to(device)
    model.eval()
    for data in dataloader:
        data = data.to(device)
        out = model(data.x, data.edge_index)
        pred = out.argmax(1)
        correct += (pred == data.y).sum().item()
        num_nodes += data.y.numel()
    if num_nodes == 0:
        raise ValueError("Cannot calculate accuracy for an empty set of labels.")
    return correct / num_nodes


@torch.no_grad()
def classification_metrics(model, dataloader, num_classes):
    """Return node-, graph-, and class-level classification metrics."""
    model.to(device)
    model.eval()

    confusion = torch.zeros((num_classes, num_classes), dtype=torch.long)
    graph_accuracies = []
    parent_counts = {}

    for data in dataloader:
        data = data.to(device)
        out = model(data.x, data.edge_index)
        pred = out.argmax(dim=1)
        target = data.y

        if target.numel() != data.num_nodes:
            raise ValueError("Expected exactly one room-type label per node.")
        if torch.any(target < 0) or torch.any(target >= num_classes):
            raise ValueError("A target room type falls outside the model's class range.")

        encoded = target * num_classes + pred
        batch_confusion = torch.bincount(
            encoded, minlength=num_classes * num_classes
        ).reshape(num_classes, num_classes)
        confusion += batch_confusion.cpu()

        batch_index = getattr(data, "batch", None)
        if batch_index is None:
            batch_index = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
        for graph_index in range(int(batch_index.max().item()) + 1):
            mask = batch_index == graph_index
            graph_accuracies.append((pred[mask] == target[mask]).float().mean().item())
            parent_ids = getattr(data, "parent_graph_id", None)
            parent_id = (int(parent_ids[graph_index].item()) if parent_ids is not None
                         else len(graph_accuracies) - 1)
            counts = parent_counts.setdefault(parent_id, [0, 0])
            counts[0] += int((pred[mask] == target[mask]).sum().item())
            counts[1] += int(mask.sum().item())

    total = int(confusion.sum().item())
    if total == 0:
        raise ValueError("Cannot evaluate an empty set of labels.")

    true_positive = confusion.diag().to(torch.float)
    support = confusion.sum(dim=1).to(torch.float)
    predicted_count = confusion.sum(dim=0).to(torch.float)
    precision = torch.where(predicted_count > 0, true_positive / predicted_count, 0.0)
    recall = torch.where(support > 0, true_positive / support, 0.0)
    f1 = torch.where(
        precision + recall > 0,
        2 * precision * recall / (precision + recall),
        0.0,
    )
    present = support > 0

    return {
        "node_accuracy": true_positive.sum().item() / total,
        "mean_graph_accuracy": float(np.mean(graph_accuracies)),
        "mean_parent_accuracy": float(np.mean([c / n for c, n in parent_counts.values()])),
        "num_parent_graphs": len(parent_counts),
        "macro_precision": precision[present].mean().item(),
        "macro_recall": recall[present].mean().item(),
        "macro_f1": f1[present].mean().item(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.to(torch.long).tolist(),
        "confusion_matrix": confusion.tolist(),
        "num_nodes": total,
        "num_graphs": len(graph_accuracies),
    }
