"""What-if analysis: move players and measure how each player's forecast changes."""

import numpy as np
import torch
from torch_geometric.data import Batch

from soccer_forecast.graphs import to_graph

# Unit moves along the pitch's length and width. Averaging over all four cancels out
# any preference the model has for one direction.
DIRECTIONS = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.float32)
DISTANCE_BINS = [0, 5, 10, 20, 40, np.inf]  # metres from a player to the nearest mover, now


def groups_to_move(team: np.ndarray, group: str) -> list[np.ndarray]:
    """Return the groups moved in turn: each player alone ("player") or each team ("team")."""
    if group == "player":
        return [np.array([player]) for player in range(len(team))]
    return [np.flatnonzero(team == side) for side in np.unique(team)]


def moved(window: dict[str, np.ndarray], movers: np.ndarray, offset: np.ndarray) -> dict:
    """Return a copy of the window with the movers' whole observed paths shifted by offset.

    Each path keeps its shape, so only where the players are changes, not how they move.
    """
    history = window["history"].copy()
    history[movers] += offset
    return {**window, "history": history}


@torch.no_grad()
def influence(predict, window: dict[str, np.ndarray], k: int | None, move: float, groups):
    """Move each group in turn by `move` metres, in each direction, and re-forecast.

    Returns two (groups, players) tensors, averaged over the four directions:
    - shift: mean distance between the original and new forecast over the next 2 s, in metres.
    - follow: mean change along the move direction, divided by the move; 1 means following
      one-for-one, and below 0 means moving away.
    Entries for the moved players themselves describe their own forecast motion.
    """
    n_players = len(window["history"])
    variants = [window] + [
        moved(window, movers, move * direction)
        for movers in groups
        for direction in DIRECTIONS
    ]
    batch = Batch.from_data_list([to_graph(variant, k) for variant in variants])
    displacements = predict(batch).view(len(variants), n_players, -1, 2)
    change = displacements[1:] - displacements[0]  # (groups * directions, players, steps, 2)
    change = change.view(len(groups), len(DIRECTIONS), n_players, -1, 2)

    shift = change.norm(dim=-1).mean(dim=(1, 3))
    along = (change * torch.from_numpy(DIRECTIONS)[None, :, None, None]).sum(dim=-1)
    follow = along.mean(dim=(1, 3)) / move
    return shift, follow
