"""Decide who gets messages from whom, and package each window as a graph."""

import numpy as np
import torch
from torch_geometric.data import Data

from soccer_forecast.data import load_windows


def neighbor_count(setting: str) -> int | None:
    """Turn a --neighbors setting, "all" or a number, into the k of nearest_neighbor_edges."""
    return None if setting == "all" else int(setting)


def nearest_neighbor_edges(positions: torch.Tensor, k: int | None) -> torch.Tensor:
    """Return edges (2, edges) running from each player's k nearest players to that player.

    k=0 gives no edges, and k=None connects every player to all the others.
    """
    n_players = len(positions)
    k = n_players - 1 if k is None else min(k, n_players - 1)
    distances = torch.cdist(positions, positions)
    distances.fill_diagonal_(torch.inf)
    senders = distances.topk(k, largest=False).indices.flatten()
    receivers = torch.arange(n_players).repeat_interleave(k)
    return torch.stack([senders, receivers])


def to_graph(window: dict[str, np.ndarray], k: int | None) -> Data:
    """Package one window as a graph, with motion measured from each player's position now.

    Measuring from "now" makes the prediction target each player's displacement, so the
    error against it is the same as the error in final position.
    """
    now = torch.from_numpy(window["history"][:, -1])  # (players, 2), always recorded
    history = torch.from_numpy(window["history"]) - now[:, None]  # (players, 10, 2)
    future = torch.from_numpy(window["future"]) - now[:, None]  # (players, 10, 2)
    return Data(
        now=now,
        history=history.nan_to_num(),
        history_present=history[..., 0].isfinite(),
        y=future.nan_to_num(),
        y_present=future[..., 0].isfinite(),
        team=torch.from_numpy(window["team"]),
        goalkeeper=torch.from_numpy(window["goalkeeper"]),
        ball=torch.from_numpy(window["ball"])[None],  # (1, 10, 2)
        edge_index=nearest_neighbor_edges(now, k),
        num_nodes=len(now),
    )


def mirror(batch):
    """Flip a batch top to bottom (y becomes -y), which leaves the game itself unchanged.

    Distances do not change, so the edges stay valid.
    """
    flip = batch.now.new_tensor([1.0, -1.0])
    batch = batch.clone()
    for name in ("now", "history", "y", "ball"):
        batch[name] = batch[name] * flip
    return batch


def load_graphs(match_ids, k: int | None, hold_ball: bool) -> list[Data]:
    """Load every window of the given matches as a graph."""
    return [
        to_graph(window, k)
        for match_id in match_ids
        for window in load_windows(match_id, hold_ball)
    ]
