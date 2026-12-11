"""Measure how fast a simulation drifts from what really happened.

From validation moments spread through both matches, the model is rolled forward on its own
output (soccer_forecast.simulate.simulate) and every player's simulated position is compared with
their real one, every 0.2 s. Three comparisons are scored on the same moments and players:

- "drawn": the same simulation with who acts, when and what drawn by their chances (and each
  player's path, if the model forecasts several), as one of many possible futures.
- "real ball": the same roll-forward for the players, but told the real ball and the real latest
  event every second (simulate.follow). The gap to it is the cost of guessing the ball.
- "fitted line": each player keeps the damped straight line fitted to their last second.
- "stand still": nobody moves.

It also reports how far simulated players travel compared with real ones, how many actions a
simulation has compared with the recording, and how many actions were put off because the ball
could not have reached the player in time.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from soccer_forecast.actions import OTHER, label_window, load_events, load_run
from soccer_forecast.data import (
    FPS,
    SAMPLE_EVERY,
    VAL_MATCHES,
    cut_window,
    load_half,
    sample,
    window_starts,
)
from soccer_forecast.graphs import neighbor_count, to_graph
from soccer_forecast.model import extrapolate, fitted_velocity
from soccer_forecast.simulate import follow, simulate

RESULTS = Path("results/actions")
TOUCH = ("last_actor", "last_kind", "age")


def main() -> None:
    """Roll the moments forward, score them, and save the averages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RESULTS / "runs" / "joint_all_touch_w01")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--every", type=float, default=20.0,
                        help="seconds between the moments a simulation starts from")
    parser.add_argument("--out", default=None, help="file name in results/actions/ "
                        "(default: simulation.json)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, heads, _, config = load_run(args.run)
    model, heads = model.to(args.device), heads.to(args.device)
    k = neighbor_count(config["neighbors"])
    frames, steps = config["observed"], round(args.seconds * FPS / SAMPLE_EVERY)
    ahead = SAMPLE_EVERY * np.arange(1, steps + 1)  # the frames scored, counted from "now"

    names = ("simulated", "drawn", "real ball", "fitted line", "stand still")
    errors = {name: [] for name in names}
    present, real_travelled, real_actions = [], [], []
    travelled, actions = {"simulated": [], "drawn": []}, {"simulated": [], "drawn": []}
    put_off = []  # actions the ball could not have reached in time, in the simulated version
    started = time.time()
    for match in VAL_MATCHES:
        for half_name in ("1st", "2nd"):
            half, events = load_half(match, half_name), load_events(match, half_name)
            for start in window_starts(len(half["positions"]), round(args.every * FPS)):
                window = cut_window(half, start, True, model.n_future, frames, 1)
                if window is None or window["frame"] + ahead[-1] >= len(half["positions"]):
                    continue
                label = label_window(window, events)
                touch = {name: label[name] for name in TOUCH}
                followed = follow(model, heads, half, events, start, window, k, args.seconds,
                                  args.device)
                if followed is None:
                    continue
                run = simulate(model, heads, window, touch, k, args.seconds, args.device)
                drawn = simulate(model, heads, window, touch, k, args.seconds, args.device,
                                 torch.Generator().manual_seed(len(real_actions)))

                now = window["history"][:, -1].astype(np.float64)
                real = sample(half["positions"], window["frame"] + ahead)[:, window["tracks"]]
                real = real.swapaxes(0, 1).astype(np.float64)  # (players, steps, 2)
                velocity = fitted_velocity(Batch.from_data_list([to_graph(window, k)]),
                                           model.rate)
                line = now[:, None] + extrapolate(velocity, steps).numpy()
                paths = {"simulated": run["positions"][:, frames - 1 + ahead],
                         "drawn": drawn["positions"][:, frames - 1 + ahead],
                         "real ball": followed["positions"][:, frames - 1 + ahead],
                         "fitted line": line,
                         "stand still": np.repeat(now[:, None], steps, axis=1)}
                seen = np.isfinite(real[..., 0])
                for name, path in paths.items():
                    errors[name].append(np.linalg.norm(path - real, axis=-1))
                present.append(seen)
                for name, version in (("simulated", run), ("drawn", drawn)):
                    travelled[name].append(np.linalg.norm(paths[name] - now[:, None], axis=-1))
                    actions[name].append(len(version["events"]))
                real_travelled.append(np.linalg.norm(real - now[:, None], axis=-1))
                put_off.append(run["put_off"])
                later = (events["frame"] > window["frame"]) & (
                    events["frame"] <= window["frame"] + ahead[-1])
                real_actions.append(int((later & (events["kind"] != OTHER)).sum()))

    present, real_travelled = np.concatenate(present), np.concatenate(real_travelled)
    travelled = {name: np.concatenate(parts) for name, parts in travelled.items()}
    marks = [second * FPS // SAMPLE_EVERY - 1 for second in range(2, int(args.seconds) + 1, 2)]
    scores = {
        "run": args.run.name, "moments": len(real_actions), "seconds": args.seconds,
        "seconds_ahead": [(mark + 1) * SAMPLE_EVERY / FPS for mark in marks],
        "error_m": {name: [float(np.concatenate(parts)[:, mark][present[:, mark]].mean())
                           for mark in marks] for name, parts in errors.items()},
        "travel_of_real": {name: [float(part[:, mark][present[:, mark]].mean()
                                        / real_travelled[:, mark][present[:, mark]].mean())
                                  for mark in marks] for name, part in travelled.items()},
        "actions_per_10_s": {**{name: float(np.mean(counts) * 10 / args.seconds)
                                for name, counts in actions.items()},
                             "real": float(np.mean(real_actions) * 10 / args.seconds)},
        "put_off_per_10_s": float(np.mean(put_off) * 10 / args.seconds),
    }
    out = RESULTS / (args.out or "simulation.json")
    out.write_text(json.dumps(scores, indent=2))
    print(f"{scores['moments']} moments, {time.time() - started:.0f} s")
    print("seconds ahead   " + "  ".join(f"{s:6.0f}" for s in scores["seconds_ahead"]))
    for name, row in scores["error_m"].items():
        print(f"{name:14s}  " + "  ".join(f"{value:6.2f}" for value in row))
    for name, row in scores["travel_of_real"].items():
        print(f"travel, {name:9s}" + "  ".join(f"{value:6.2f}" for value in row))
    print("actions per 10 s:", {k_: round(v, 2) for k_, v in scores["actions_per_10_s"].items()},
          "| put off because the ball could not be there:", round(scores["put_off_per_10_s"], 2))


if __name__ == "__main__":
    main()
