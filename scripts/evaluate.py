"""Score the simple baselines, and optionally trained runs, on the validation or test matches.

The test matches are scored once, after every choice is frozen on the validation matches.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from soccer_forecast.data import (
    DFL_GRID_VAL_MATCHES,
    DFL_VAL_MATCHES,
    TEST_MATCHES,
    VAL_MATCHES,
)
from soccer_forecast.graphs import load_graphs, neighbor_count, window_settings
from soccer_forecast.metrics import score_matches
from soccer_forecast.model import fitted_line, keep_moving, load_trained, stand_still

BASELINES = {"stand still": stand_still, "keep moving": keep_moving, "fitted line": fitted_line}
SPLITS = {"val": VAL_MATCHES, "test": TEST_MATCHES, "dfl-val": DFL_VAL_MATCHES,
          "dfl-grid-val": DFL_GRID_VAL_MATCHES}
OUTPUT_DIR = Path("outputs")


def parse_args() -> argparse.Namespace:
    """Read which matches to score and which trained runs to score besides the baselines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val", help="matches to score")
    parser.add_argument("--runs", nargs="*", default=[], help="run folders in outputs/ to score")
    parser.add_argument("--runs-dir", type=Path, default=OUTPUT_DIR, help="where the runs are")
    parser.add_argument("--out", type=Path, default=None,
                        help="where to save the scores; default outputs/scores_<split>.json")
    return parser.parse_args()


def describe(name: str, results: dict[str, dict[str, float]]) -> str:
    """Format one row: ADE, FDE, and travel per match and for all matches together."""
    scores = "  ".join(
        f"{match}: ADE {r['ade']:.3f} FDE {r['fde']:.3f} travel {r['travel']:.2f}"
        for match, r in results.items()
    )
    return f"{name:12s} {scores}"


def main() -> None:
    """Print each baseline's and run's scores, and save them with the code version."""
    args = parse_args()
    matches = SPLITS[args.split]
    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    graphs = {}  # built once per graph and window setting, then shared by every run that uses it

    def graphs_for(k: int | None, hold_ball: bool, config: dict | None = None) -> dict:
        """Return the split's graphs for one setting, building them on first use."""
        windows = window_settings(config or {})
        key = (k, hold_ball, *windows.values())
        if key not in graphs:
            graphs[key] = {m: load_graphs([m], k, hold_ball, **windows) for m in matches}
        return graphs[key]

    scores = {}
    for name, predict in BASELINES.items():
        scores[name] = score_matches(predict, graphs_for(0, True), device="cpu")
        print(describe(name, scores[name]))
    for run in args.runs:
        model, config = load_trained(args.runs_dir / run)
        run_graphs = graphs_for(neighbor_count(config["neighbors"]), config["ball"] == "held",
                                config)
        scores[run] = score_matches(model.to(device), run_graphs, device)
        print(describe(run, scores[run]))

    commit = subprocess.run(["git", "describe", "--always", "--dirty"],
                            capture_output=True, text=True, check=True).stdout.strip()
    out = args.out or OUTPUT_DIR / f"scores_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {"command": " ".join(sys.argv), "commit": commit, "scores": scores}
    out.write_text(json.dumps(record, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
