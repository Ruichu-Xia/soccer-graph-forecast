"""Move players and measure how much the other players' forecasts change.

Moves each player alone (--group player) or each whole team (--group team) on every validation
window, prints the average effect on players outside the moved group by distance, team, and
whether the group holds the player nearest the ball, and saves every group-player pair to the
run's folder.
"""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from soccer_forecast.data import VAL_MATCHES, load_windows
from soccer_forecast.graphs import neighbor_count, window_settings
from soccer_forecast.model import load_trained
from soccer_forecast.what_if import DISTANCE_BINS, groups_to_move, influence

OUTPUT_DIR = Path("outputs")


def parse_args() -> argparse.Namespace:
    """Read which trained model to probe, what to move, and how far."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="neighbors-all_ball-held_seed-0",
                        help="run folder in outputs/")
    parser.add_argument("--group", choices=["player", "team"], default="player",
                        help="move one player at a time, or one whole team at a time")
    parser.add_argument("--move", type=float, default=1.0, help="metres to move the group")
    parser.add_argument("--runs-dir", type=Path, default=OUTPUT_DIR, help="where the run is")
    return parser.parse_args()


def window_pairs(window: dict[str, np.ndarray], groups, shift, follow):
    """Describe every pair of a moved group and a player outside it in one window.

    Also returns the moved players' own forecast shifts.
    """
    now = window["history"][:, -1]  # (players, 2)
    in_group = np.zeros((len(groups), len(now)), dtype=bool)
    for g, movers in enumerate(groups):
        in_group[g, movers] = True
    distance = np.linalg.norm(now[:, None] - now[None], axis=-1)
    to_nearest_mover = np.where(in_group[:, :, None], distance[None], np.inf).min(axis=1)
    group_team = np.array([window["team"][movers[0]] for movers in groups])
    nearest_ball = np.linalg.norm(now - window["ball"][-1], axis=-1).argmin()
    others = ~in_group  # (groups, players)
    pairs = {
        "shift": shift.numpy()[others],
        "follow": follow.numpy()[others],
        "distance": to_nearest_mover[others],
        "same_team": (window["team"][None] == group_team[:, None])[others],
        "mover_nearest_ball": np.broadcast_to(in_group[:, [nearest_ball]], others.shape)[others],
    }
    return pairs, shift.numpy()[in_group]


def describe(name: str, pairs: dict[str, np.ndarray], keep: np.ndarray) -> str:
    """Format the mean shift in cm and the mean follow in % for the kept pairs."""
    shift = 100 * pairs["shift"][keep].mean()
    follow = 100 * pairs["follow"][keep].mean()
    return f"{name:>19s}  {shift:6.2f} cm  follow {follow:+5.1f}%  ({keep.sum()} pairs)"


def main() -> None:
    """Probe the model on every validation window, print a summary, and save the pairs."""
    args = parse_args()
    run_dir = args.runs_dir / args.run
    model, config = load_trained(run_dir)
    k = neighbor_count(config["neighbors"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    def predict(batch) -> torch.Tensor:
        """Forecast on the fastest device and hand the result back on the CPU."""
        return model(batch.to(device)).cpu()

    parts, own_shift = [], []
    for match_id in VAL_MATCHES:
        for window in load_windows(match_id, hold_ball=config["ball"] == "held",
                                   **window_settings(config)):
            groups = groups_to_move(window["team"], args.group)
            shift, follow = influence(predict, window, k, args.move, groups)
            pairs, own = window_pairs(window, groups, shift, follow)
            parts.append(pairs)
            own_shift.append(own)
    pairs = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    out = run_dir / f"what_if_{args.group}_move-{args.move:g}.npz"
    np.savez(out, **pairs)

    print(f"{args.run}: each {args.group} moved {args.move:g} m, {len(parts)} validation windows")
    print("Change in the forecast of a player outside the moved group, over the next 2 s:")
    for low, high in pairwise(DISTANCE_BINS):
        near = (pairs["distance"] >= low) & (pairs["distance"] < high)
        print(f"{low:g}-{high:g} m from the nearest mover")
        for name, keep in [("teammates", near & pairs["same_team"]),
                           ("opponents", near & ~pairs["same_team"])]:
            if keep.any():
                print(describe(name, pairs, keep))
    print("Overall")
    print(describe("all pairs", pairs, np.ones_like(pairs["same_team"])))
    print(describe("movers nearest ball", pairs, pairs["mover_nearest_ball"]))
    print(describe("other movers", pairs, ~pairs["mover_nearest_ball"]))
    print(f"Moved players' own forecasts: {100 * np.concatenate(own_shift).mean():.2f} cm")
    print(f"Saved every pair to {out}")


if __name__ == "__main__":
    main()
