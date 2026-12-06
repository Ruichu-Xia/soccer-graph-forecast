"""Summarise every saved what-if probe into one small file, results/what_if_summary.json.

The probes' pair files in outputs/ are large (up to 70 MB each); this keeps what the figures and
the write-up need: the mean change in centimetres by distance band, by team, and overall.
"""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from soccer_forecast.what_if import DISTANCE_BINS

OUTPUT_DIR = Path("outputs")
SUMMARY = Path("results") / "what_if_summary.json"


def summarize(pairs: dict[str, np.ndarray]) -> dict:
    """Mean change (cm) and follow (%) of players outside the moved group, overall and by group."""
    shift, follow = 100 * pairs["shift"], 100 * pairs["follow"]
    same = pairs["same_team"]
    bands = {}
    for low, high in pairwise(DISTANCE_BINS):
        near = (pairs["distance"] >= low) & (pairs["distance"] < high)
        bands[f"{low:g}-{high:g}"] = float(shift[near].mean())
    return {
        "shift_cm": float(shift.mean()),
        "follow_percent": float(follow.mean()),
        "shift_cm_by_distance": bands,
        "shift_cm_teammates": float(shift[same].mean()) if same.any() else None,
        "shift_cm_opponents": float(shift[~same].mean()),
        "pairs": len(shift),
    }


def main() -> None:
    """Summarise each run's probes and write one JSON keyed by run, then by probe."""
    summary = {}
    for path in sorted(OUTPUT_DIR.glob("*/what_if_*.npz")):
        with np.load(path, allow_pickle=False) as pairs:
            probe = path.stem.removeprefix("what_if_")  # e.g. player_move-1
            summary.setdefault(path.parent.name, {})[probe] = summarize(dict(pairs))
    SUMMARY.write_text(json.dumps(summary, indent=2))
    print(f"Summarised {sum(len(p) for p in summary.values())} probes of {len(summary)} runs "
          f"into {SUMMARY}")


if __name__ == "__main__":
    main()
