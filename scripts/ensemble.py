"""Score the average of several trained runs' forecasts, next to each run alone.

Averaging the forecasts of models that differ only in their random seed is a standard way to
lower error at no training cost. Every run sees the same windows and players in the same
order, so their forecasts can be averaged position by position.
"""

import argparse
import json
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from soccer_forecast.data import (
    DFL_GRID_VAL_MATCHES,
    DFL_VAL_MATCHES,
    TEST_MATCHES,
    VAL_MATCHES,
)
from soccer_forecast.graphs import load_graphs, mirror, neighbor_count, swap_ends, window_settings
from soccer_forecast.metrics import BATCH_SIZE, score
from soccer_forecast.model import load_trained

SPLITS = {"val": VAL_MATCHES, "test": TEST_MATCHES, "dfl-val": DFL_VAL_MATCHES,
          "dfl-grid-val": DFL_GRID_VAL_MATCHES}


def forecast_with_flips(model, batch) -> torch.Tensor:
    """Average a model's forecasts over the pitch's four mirror images, each flipped back.

    The game is the same top to bottom and, with the teams swapped, end to end, so the four
    forecasts are four opinions about the same moment.
    """
    total = 0
    for flip_y in (False, True):
        for flip_x in (False, True):
            view = mirror(batch) if flip_y else batch
            view = swap_ends(view) if flip_x else view
            sign = batch.now.new_tensor([-1.0 if flip_x else 1.0, -1.0 if flip_y else 1.0])
            total = total + model(view) * sign
    return total / 4


@torch.no_grad()
def forecasts(model, graphs, device: str, flips: bool = False) -> torch.Tensor:
    """Return a model's forecasts for every player of every graph, (players, steps, 2)."""
    parts = []
    for batch in DataLoader(graphs, batch_size=BATCH_SIZE):
        batch = batch.to(device)
        parts.append((forecast_with_flips(model, batch) if flips else model(batch)).cpu())
    return torch.cat(parts)


def main() -> None:
    """Score each run and the average of all of them, per match and over all matches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--runs", nargs="+", required=True, help="run folders to average")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--flips", action="store_true",
                        help="also average each model over the pitch's four mirror images")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    scores = {}
    for match in SPLITS[args.split]:
        runs, real, present = [], None, None
        for run in args.runs:
            model, config = load_trained(args.runs_dir / run)
            graphs = load_graphs([match], neighbor_count(config["neighbors"]),
                                 config["ball"] == "held", **window_settings(config))
            runs.append(forecasts(model.to(device), graphs, device, args.flips))
            real = torch.cat([graph.y for graph in graphs])
            present = torch.cat([graph.y_present for graph in graphs])
        scores[match] = {"runs": runs, "real": real, "present": present}

    real = torch.cat([s["real"] for s in scores.values()])
    present = torch.cat([s["present"] for s in scores.values()])
    by_run = [torch.cat([s["runs"][i] for s in scores.values()]) for i in range(len(args.runs))]
    result = {run: score(forecast, real, present) for run, forecast in zip(args.runs, by_run)}
    result["average of all"] = score(torch.stack(by_run).mean(dim=0), real, present)
    for name, row in result.items():
        print(f"ADE {row['ade']:.4f}  FDE {row['fde']:.4f}  travel {row['travel']:.2f}  {name}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"split": args.split, "scores": result}, indent=2))


if __name__ == "__main__":
    main()
