"""Write a page that plays a stretch of one validation half with each model's forecasts.

Open the page in a browser. Each real player moves along their actual path, and each model's
"ghost" of that player moves along the model's forecast. Forecasts longer than 2 s chain the
model's 2 s forecasts, feeding in the real ball (see soccer_forecast/rollout.py).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from soccer_forecast.data import (
    FPS,
    N_FUTURE,
    N_OBSERVED,
    SAMPLE_EVERY,
    VAL_MATCHES,
    cut_window,
    load_half,
    window_starts,
)
from soccer_forecast.graphs import neighbor_count
from soccer_forecast.metrics import summarize
from soccer_forecast.model import Forecaster, fitted_line, load_trained
from soccer_forecast.rollout import CHUNK_FRAMES, roll_out

OUTPUT_DIR = Path("outputs")
TEMPLATE = Path(__file__).with_name("viewer.html")
BASELINE = "Fitted line"
FINAL = "hidden-size-128_rounds-3_aggregation-attention_loss-distance"
DEFAULT_RUNS = [f"neighbors-{n}_ball-held_{FINAL}_seed-0" for n in ("0", "8", "all")]
MAX_RUNS = 3  # beyond three, line colors get hard to tell apart where paths overlap
CHUNK_SECONDS = CHUNK_FRAMES // FPS


def parse_args() -> argparse.Namespace:
    """Read which runs to compare and which stretch of play to show."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS,
                        help=f"run folders in outputs/ to compare, at most {MAX_RUNS}")
    parser.add_argument("--seconds", type=int, default=4,
                        help=f"how far ahead to forecast, a multiple of {CHUNK_SECONDS}")
    parser.add_argument("--match", choices=VAL_MATCHES, default=VAL_MATCHES[0])
    parser.add_argument("--half", choices=["1st", "2nd"], default="1st")
    parser.add_argument("--start", type=float, default=10.0, help="minute of the half to start at")
    parser.add_argument("--minutes", type=float, default=3.0)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "viewer.html")
    args = parser.parse_args()
    if len(args.runs) > MAX_RUNS:
        parser.error(f"compare at most {MAX_RUNS} runs at a time")
    if args.seconds <= 0 or args.seconds % CHUNK_SECONDS:
        parser.error(f"--seconds must be a positive multiple of {CHUNK_SECONDS}")
    return args


def label(run: str, config: dict, shared: set[str]) -> str:
    """Name a run for the page, e.g. "Nearest 4" or "Everyone, original ball, rounds-1".

    Settings in `shared`, which every compared run has, are left out of the name.
    """
    neighbors = config["neighbors"]
    parts = [{"0": "No other players", "all": "Everyone"}.get(neighbors, f"Nearest {neighbors}")]
    if config["ball"] == "original":
        parts.append("original ball")
    # Settings changed from their defaults, as named by train.py.
    parts += [part for part in run.split("_")[2:-1] if part not in shared]
    if config["seed"] != 0:
        parts.append(f"seed {config['seed']}")
    return ", ".join(parts)


def load_runs(names: list[str]) -> dict[str, tuple[Forecaster, bool, int | None]]:
    """Load the trained models, keyed by label, with their ball version and neighbor count."""
    shared = set.intersection(*(set(name.split("_")[2:-1]) for name in names))
    runs = {}
    for name in names:
        model, config = load_trained(OUTPUT_DIR / name)
        k = neighbor_count(config["neighbors"])
        runs[label(name, config, shared)] = (model, config["ball"] == "held", k)
    return runs


def rounded(values, decimals: int = 1) -> list:
    """Round metres for the page, to 10 cm by default. NaN stays NaN, which is valid JavaScript."""
    return np.round(np.asarray(values, dtype=np.float64), decimals).tolist()


def error_every_chunk(errors: torch.Tensor, present: torch.Tensor, chunks: int) -> list[float]:
    """Return the mean distance at the end of each 2 s forecast in the chain."""
    ends = N_FUTURE * np.arange(1, chunks + 1) - 1
    return [errors[:, end][present[:, end]].mean().item() for end in ends]


def main() -> None:
    """Run every model on each window of the stretch and write the page."""
    args = parse_args()
    chunks = args.seconds // CHUNK_SECONDS
    steps = chunks * N_FUTURE
    half = load_half(args.match, args.half)
    runs = load_runs(args.runs)
    models = {BASELINE: (fitted_line, True, 0), **runs}

    first, last = (int(minute * 60 * FPS) for minute in (args.start, args.start + args.minutes))
    span = SAMPLE_EVERY * (N_OBSERVED + steps - 1)  # frames from a window's start to its end
    starts = [s for s in window_starts(len(half["positions"]))
              if first <= s < last and s + span < len(half["positions"])]

    windows, all_errors = [], {name: [] for name in models}
    for start in starts:
        cut = cut_window(half, start, hold_ball=True, n_future=steps)
        forecasts = {name: roll_out(predict, half, start, hold_ball, k, chunks)
                     for name, (predict, hold_ball, k) in models.items()}
        # Keep only windows every model can forecast, so all models are scored on the same ones.
        if cut is None or any(forecast is None for forecast in forecasts.values()):
            continue
        present = torch.from_numpy(np.isfinite(cut["future"][..., 0]))
        frames = start + SAMPLE_EVERY * np.arange(N_OBSERVED + steps)
        window = {
            "time": int(frames[N_OBSERVED - 1]) / FPS,
            "team": cut["team"].tolist(),
            "past": rounded(cut["history"]),
            "future": rounded(cut["future"]),
            "ball": rounded(half["ball"][frames]),  # the released track, shown for context
            "forecasts": {}, "ade": {}, "player_ade": {},
        }
        for name, forecast in forecasts.items():
            # Distances at missing samples become 0 here and are left out by `present`.
            errors = torch.linalg.norm(torch.from_numpy(forecast - cut["future"]), dim=-1)
            errors = errors.nan_to_num()
            window["forecasts"][name] = rounded(forecast)
            window["ade"][name] = summarize(errors, present)["ade"]
            player_ade = (errors * present).sum(1) / present.sum(1)  # NaN for an unrecorded player
            window["player_ade"][name] = rounded(player_ade, decimals=2)
            all_errors[name].append((errors, present))
        windows.append(window)

    if not windows:
        raise ValueError("no usable windows in that stretch; try another --start")
    stretch = {name: [torch.cat(parts) for parts in zip(*pairs)]
               for name, pairs in all_errors.items()}
    stretch_ade = {name: summarize(*pair)["ade"] for name, pair in stretch.items()}
    chunk_errors = {name: error_every_chunk(*pair, chunks) for name, pair in stretch.items()}
    page = {"match": args.match, "half": args.half, "baseline": BASELINE, "runs": list(runs),
            "names": list(models), "seconds": args.seconds, "chunk_seconds": CHUNK_SECONDS,
            "steps": steps, "stretch_ade": stretch_ade, "chunk_errors": chunk_errors,
            "windows": windows}
    data = json.dumps(page, separators=(",", ":"))
    args.out.write_text(TEMPLATE.read_text().replace("__DATA__", data))

    print(f"wrote {args.out} with {len(windows)} windows, each forecasting {args.seconds} s")
    width = max(len(name) for name in [*models, "error in metres at"])
    marks = "".join(f"{(c + 1) * CHUNK_SECONDS:>5d} s" for c in range(chunks))
    print(f"  {'error in metres at':{width}s}{marks}   ADE")
    for name in models:
        values = "".join(f"{error:7.2f}" for error in chunk_errors[name])
        print(f"  {name:{width}s}{values} {stretch_ade[name]:5.2f}")


if __name__ == "__main__":
    main()
