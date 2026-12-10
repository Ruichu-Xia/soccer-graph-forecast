"""Break validation error down by player role, distance to the ball, and speed.

Scores the fitted-line baseline and each given run on the same players, prints ADE per group,
and saves the table to outputs/subsets.json.
"""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from soccer_forecast.data import VAL_MATCHES
from soccer_forecast.graphs import load_graphs, neighbor_count, window_settings
from soccer_forecast.model import fitted_line, load_trained, recent_velocity

OUTPUT_DIR = Path("outputs")
STEPS_PER_SECOND = 5
BALL_BINS = [0, 5, 15, 30, np.inf]  # metres from the ball, now
SPEED_BINS = [0, 2, 4, np.inf]  # metres per second over the last second


@torch.no_grad()
def player_errors(predict, graphs) -> dict[str, np.ndarray]:
    """Return each player's summed error, recorded future frames, distance to ball, speed, role."""
    parts = []
    for batch in DataLoader(graphs, batch_size=512):
        distance = (predict(batch) - batch.y).norm(dim=-1) * batch.y_present
        parts.append({
            "error": distance.sum(dim=-1),
            "frames": batch.y_present.sum(dim=-1),
            "to_ball": (batch.ball[batch.batch, -1] - batch.now).norm(dim=-1),
            "speed": recent_velocity(batch).norm(dim=-1) * STEPS_PER_SECOND,
            "goalkeeper": batch.goalkeeper,
        })
    return {name: torch.cat([part[name] for part in parts]).numpy() for name in parts[0]}


def groups(players: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return which players fall in each group, keyed by the group's label."""
    keep = {"outfield": ~players["goalkeeper"], "goalkeeper": players["goalkeeper"]}
    for name, bins, unit in [("to_ball", BALL_BINS, "m from ball"), ("speed", SPEED_BINS, "m/s")]:
        for low, high in pairwise(bins):
            keep[f"{low:g}-{high:g} {unit}"] = (players[name] >= low) & (players[name] < high)
    return keep


def main() -> None:
    """Score every model on every group and save the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True,
                        help="run folders in outputs/; one in another folder is given as a path")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "subsets.json")
    args = parser.parse_args()

    graphs = load_graphs(VAL_MATCHES, k=0, hold_ball=True)
    models = {"fitted line": (fitted_line, graphs)}
    for run in args.runs:
        run_dir = Path(run) if Path(run).is_dir() else OUTPUT_DIR / run
        model, config = load_trained(run_dir)
        k = neighbor_count(config["neighbors"])
        models[run_dir.name] = (model, load_graphs(VAL_MATCHES, k, config["ball"] == "held",
                                                   **window_settings(config)))

    errors = {name: player_errors(*model) for name, model in models.items()}
    # Every model sees the same players in the same order, so one set of groups fits all.
    frames = errors["fitted line"]["frames"]
    assert all((players["frames"] == frames).all() for players in errors.values())
    keep = groups(errors["fitted line"])
    table = {label: {"share": frames[mask].sum() / frames.sum()} for label, mask in keep.items()}
    for name, players in errors.items():
        for label, mask in keep.items():
            table[label][name] = players["error"][mask].sum() / players["frames"][mask].sum()

    names = list(errors)
    print(f"{'group':18s}  share  " + "  ".join(f"{name[:28]:>28s}" for name in names))
    for label, row in table.items():
        values = "  ".join(f"{row[name]:28.3f}" for name in names)
        print(f"{label:18s}  {row['share']:5.2f}  {values}")
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({label: {k: float(v) for k, v in row.items()}
                               for label, row in table.items()}, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
