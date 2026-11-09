"""Score forecasts with average and final displacement error (ADE and FDE), in metres."""

from collections.abc import Callable

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

BATCH_SIZE = 512


def summarize(distances: torch.Tensor, present: torch.Tensor) -> dict[str, float]:
    """Compute ADE over recorded future frames and FDE over recorded final frames."""
    return {
        "ade": distances[present].mean().item(),
        "fde": distances[:, -1][present[:, -1]].mean().item(),
    }


@torch.no_grad()
def score_matches(
    predict: Callable, graphs_by_match: dict[str, list[Data]], device: str
) -> dict[str, dict[str, float]]:
    """Return ADE and FDE for each match and for all matches together."""
    errors = {}
    for match_id, graphs in graphs_by_match.items():
        distances, present = [], []
        for batch in DataLoader(graphs, batch_size=BATCH_SIZE):
            batch = batch.to(device)
            distances.append(torch.linalg.norm(predict(batch) - batch.y, dim=-1).cpu())
            present.append(batch.y_present.cpu())
        errors[match_id] = torch.cat(distances), torch.cat(present)
    errors["all"] = (
        torch.cat([distances for distances, _ in errors.values()]),
        torch.cat([present for _, present in errors.values()]),
    )
    return {name: summarize(*pair) for name, pair in errors.items()}
