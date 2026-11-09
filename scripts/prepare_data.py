"""Turn each downloaded half into one compact array file in data/processed/."""

from pathlib import Path

import numpy as np

from soccer_forecast.data import PROCESSED_DIR, read_half

RAW_DIR = Path("data/raw")


def main() -> None:
    """Process every half found in the raw data folder."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(RAW_DIR.glob("gsr/*/*.json")):
        match_id, half = path.stem.split("_")
        arrays = read_half(RAW_DIR, match_id, half)
        np.savez_compressed(PROCESSED_DIR / f"{path.stem}.npz", **arrays)
        print(f"{path.stem}: {arrays['positions'].shape[0]} frames, "
              f"{arrays['positions'].shape[1]} tracks, {len(arrays['event_frames'])} events")


if __name__ == "__main__":
    main()
