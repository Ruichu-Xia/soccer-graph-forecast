"""Decide which players are connected, and package each window as a graph."""

import copy

import numpy as np
import torch
from torch_geometric.data import Data

from soccer_forecast.data import FPS, N_FUTURE, N_OBSERVED, SAMPLE_EVERY, load_windows

POSITIONS = ("now", "history", "y", "y_fine", "ball", "ball_y")  # what a flip of the pitch changes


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
    history = torch.from_numpy(window["history"]) - now[:, None]  # (players, observed, 2)
    future = torch.from_numpy(window["future"]) - now[:, None]  # (players, future, 2)
    graph = Data(
        now=now,
        history=history.nan_to_num(),
        history_present=history[..., 0].isfinite(),
        y=future.nan_to_num(),
        y_present=future[..., 0].isfinite(),
        team=torch.from_numpy(window["team"]),
        goalkeeper=torch.from_numpy(window["goalkeeper"]),
        ball=torch.from_numpy(window["ball"])[None],  # (1, observed, 2)
        edge_index=nearest_neighbor_edges(now, k),
        num_nodes=len(now),
    )
    if "future_fine" in window:  # every frame of the future, as extra training targets
        fine = torch.from_numpy(window["future_fine"]) - now[:, None]
        graph.y_fine, graph.y_fine_present = fine.nan_to_num(), fine[..., 0].isfinite()
    return graph


def mirror(batch):
    """Flip a batch top to bottom (y becomes -y), which leaves the game itself unchanged.

    Distances do not change, so the edges stay valid.
    """
    flip = batch.now.new_tensor([1.0, -1.0])
    batch = copy.copy(batch)  # shares every tensor it does not replace
    for name in POSITIONS:
        if name in batch:
            batch[name] = batch[name] * flip
    return batch


def swap_ends(batch):
    """Flip a batch end to end (x becomes -x) and swap the team labels.

    Team 0 defends the left end and team 1 the right, so the flipped game is as valid as the
    real one. Distances do not change, so the edges stay valid.
    """
    flip = batch.now.new_tensor([-1.0, 1.0])
    batch = copy.copy(batch)  # shares every tensor it does not replace
    for name in POSITIONS:
        if name in batch:
            batch[name] = batch[name] * flip
    batch.team = 1 - batch.team
    return batch


def window_settings(config: dict) -> dict:
    """Return the window settings a run trained with, in the form load_graphs takes.

    Runs from before a setting existed lack it, and get the value that setting had then.
    """
    return {
        "n_observed": config.get("observed", N_OBSERVED),
        "n_future": config.get("future", N_FUTURE),
        "history_every": config.get("history_every", SAMPLE_EVERY),
        "future_every": config.get("future_every", SAMPLE_EVERY),
    }


def load_graphs(
    match_ids, k: int | None, hold_ball: bool, n_observed: int = N_OBSERVED,
    n_future: int = N_FUTURE, stride: int = FPS, history_every: int = SAMPLE_EVERY,
    future_every: int = SAMPLE_EVERY,
) -> list[Data]:
    """Load every window of the given matches as a graph."""
    return [
        to_graph(window, k)
        for match_id in match_ids
        for window in load_windows(match_id, hold_ball, n_observed, n_future, stride,
                                   history_every, future_every)
    ]
