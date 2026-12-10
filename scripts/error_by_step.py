"""Measure the error at each 0.2 s step ahead, for the simple baselines and for trained runs.

A model trained to forecast 5 s is scored at every step up to 5 s, one trained for 2 s up to
2 s. Runs whose folder names differ only in the seed are averaged. Every setting is scored on
exactly the same validation windows and players.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from soccer_forecast.data import (
    DFL_GRID_VAL_MATCHES,
    DFL_VAL_MATCHES,
    TEST_MATCHES,
    VAL_MATCHES,
)
from soccer_forecast.graphs import load_graphs, neighbor_count, window_settings
from soccer_forecast.metrics import BATCH_SIZE
from soccer_forecast.model import fitted_line, keep_moving, load_trained, stand_still

BASELINES = {"stand still": stand_still, "keep moving": keep_moving, "fitted line": fitted_line}
SPLITS = {"val": VAL_MATCHES, "test": TEST_MATCHES, "dfl-val": DFL_VAL_MATCHES,
          "dfl-grid-val": DFL_GRID_VAL_MATCHES}


@torch.no_grad()
def error_by_step(predict, graphs, device: str) -> list[float]:
    """Return the mean distance between forecast and real position at each step ahead."""
    total, count = 0, 0
    for batch in DataLoader(graphs, batch_size=BATCH_SIZE):
        batch = batch.to(device)
        distance = (predict(batch) - batch.y).norm(dim=-1)  # (players, steps)
        total = total + (distance * batch.y_present).sum(dim=0)
        count = count + batch.y_present.sum(dim=0)
    return (total / count).tolist()


def main() -> None:
    """Score the baselines and every given run step by step, and save the curves."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--runs", nargs="*", default=[], help="run folders to score")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--steps", type=int, default=25, help="steps to score the baselines over")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    matches = SPLITS[args.split]
    graphs = {}

    def graphs_for(k, hold_ball, config):
        """Return the split's graphs for one setting, building them on first use."""
        windows = window_settings(config)
        key = (k, hold_ball, *windows.values())
        if key not in graphs:
            graphs[key] = load_graphs(matches, k, hold_ball, **windows)
        return graphs[key]

    curves = {name: error_by_step(predict, graphs_for(0, True, {"future": args.steps}), "cpu")
              for name, predict in BASELINES.items()}
    by_version = defaultdict(list)
    for run in args.runs:
        model, config = load_trained(args.runs_dir / run)
        run_graphs = graphs_for(neighbor_count(config["neighbors"]), config["ball"] == "held",
                                config)
        by_version[run.rsplit("_seed-", 1)[0]].append(
            error_by_step(model.to(device), run_graphs, device))
    for version, runs in by_version.items():
        curves[version] = np.mean(runs, axis=0).tolist()
        print(f"{version}: {len(runs)} seeds, error at the last step {curves[version][-1]:.3f} m")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"split": args.split, "seconds_per_step": 0.2,
                                    "error_by_step": curves}, indent=2))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
