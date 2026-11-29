"""Chain 2-second forecasts into longer ones.

The model only forecasts 2 s. To look further ahead, each forecast becomes the players' history
for the next one. The ball is not forecast, so every 2 s step reads the real ball up to its own
"now". A chained forecast therefore answers: where do the players go, given where the ball
actually went?
"""

import numpy as np
import torch
from torch_geometric.data import Batch

from soccer_forecast.data import N_FUTURE, SAMPLE_EVERY, cut_window
from soccer_forecast.graphs import to_graph

CHUNK_FRAMES = N_FUTURE * SAMPLE_EVERY  # one 2-second forecast, in frames


@torch.no_grad()
def roll_out(
    predict, half: dict[str, np.ndarray], start: int, hold_ball: bool, k: int | None, chunks: int
) -> np.ndarray | None:
    """Chain forecasts from the window at start; return positions (players, 10 * chunks, 2).

    Returns None if the first window or the ball at any later step is unusable.
    """
    window = cut_window(half, start, hold_ball)
    if window is None:
        return None
    forecasts = []
    for chunk in range(chunks):
        if chunk > 0:
            later = cut_window(half, start + chunk * CHUNK_FRAMES, hold_ball)
            if later is None:
                return None
            # Keep the first window's players, give them their last forecast as history, and
            # read the real ball. The stale "future" is unused: predict never reads targets.
            window = {**window, "history": forecasts[-1], "ball": later["ball"]}
        batch = Batch.from_data_list([to_graph(window, k)])
        forecasts.append((batch.now[:, None] + predict(batch)).numpy())
    return np.concatenate(forecasts, axis=1)
