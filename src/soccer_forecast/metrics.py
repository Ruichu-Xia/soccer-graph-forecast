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


def score(forecast: torch.Tensor, real: torch.Tensor, present: torch.Tensor) -> dict[str, float]:
    """Compute ADE, FDE, and travel for displacements of shape (players, 10, 2).

    Travel is the mean forecast distance to the final position over the mean real one;
    below 1 means the forecasts are cautious.
    """
    final = present[:, -1]
    travel = forecast[final, -1].norm(dim=-1).mean() / real[final, -1].norm(dim=-1).mean()
    return {**summarize((forecast - real).norm(dim=-1), present), "travel": travel.item()}


@torch.no_grad()
def score_matches(
    predict: Callable, graphs_by_match: dict[str, list[Data]], device: str
) -> dict[str, dict[str, float]]:
    """Return ADE, FDE, and travel for each match and for all matches together."""
    outcomes = {}
    for match_id, graphs in graphs_by_match.items():
        parts = []
        for batch in DataLoader(graphs, batch_size=BATCH_SIZE):
            batch = batch.to(device)
            parts.append((predict(batch).cpu(), batch.y.cpu(), batch.y_present.cpu()))
        outcomes[match_id] = [torch.cat(part) for part in zip(*parts)]
    outcomes["all"] = [torch.cat(part) for part in zip(*outcomes.values())]
    return {name: score(*outcome) for name, outcome in outcomes.items()}


@torch.no_grad()
def path_stats(model, graphs: list[Data], device: str) -> dict:
    """Score every path of a several-path model.

    Returns best-of-paths ADE and FDE (each player's closest path, picked using the real
    future, so an optimistic score), how often the most likely path is the closest one, and
    how often each path is the closest one.
    """
    parts = []
    for batch in DataLoader(graphs, batch_size=BATCH_SIZE):
        batch = batch.to(device)
        paths, scores = model.forward_paths(batch)
        present = batch.y_present[:, None]  # (players, 1, 10)
        distance = (paths - batch.y[:, None]).norm(dim=-1) * present  # (players, paths, 10)
        parts.append((distance.sum(dim=-1), distance[..., -1], present[:, 0], scores.argmax(dim=1)))
    totals, finals, present, likely = (torch.cat(part).cpu() for part in zip(*parts))

    has_future = present.any(dim=-1)
    closest = totals.argmin(dim=1)[has_future]
    usage = closest.bincount(minlength=totals.shape[1]) / len(closest)
    return {
        "min_ade": (totals.min(dim=1).values.sum() / present.sum()).item(),
        "min_fde": finals.min(dim=1).values[present[:, -1]].mean().item(),
        "likely_is_closest": (likely[has_future] == closest).float().mean().item(),
        "path_usage": usage.tolist(),
    }
