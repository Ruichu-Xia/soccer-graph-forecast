"""Train the forecasting model and score it on the validation matches."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from soccer_forecast.data import (
    DFL_GRID_TRAIN_MATCHES,
    DFL_GRID_VAL_MATCHES,
    DFL_TRAIN_MATCHES,
    DFL_VAL_MATCHES,
    FPS,
    N_FUTURE,
    N_OBSERVED,
    SAMPLE_EVERY,
    TRAIN_MATCHES,
    VAL_MATCHES,
)
from soccer_forecast.graphs import load_graphs, mirror, neighbor_count, swap_ends, window_settings
from soccer_forecast.metrics import path_stats, score_matches
from soccer_forecast.model import LIBRARY_LAYERS, build_model, path_loss

NAMED_SETTINGS = ("neighbors", "ball", "seed")  # always in a run's name
UNNAMED_SETTINGS = ("output_dir", "device")  # where a run goes, not what it is
# Training and validation matches by --data. "both" trains on both datasets and still picks
# its best epoch on the SoccerTrack validation matches; "both-grid" does the same with the DFL
# positions rounded to SoccerTrack's grid.
DATASETS = {
    "soccertrack": (TRAIN_MATCHES, VAL_MATCHES),
    "dfl": (DFL_TRAIN_MATCHES, DFL_VAL_MATCHES),
    "dfl-grid": (DFL_GRID_TRAIN_MATCHES, DFL_GRID_VAL_MATCHES),
    "both": (TRAIN_MATCHES + DFL_TRAIN_MATCHES, VAL_MATCHES),
    "both-grid": (TRAIN_MATCHES + DFL_GRID_TRAIN_MATCHES, VAL_MATCHES),
}


def parse_args() -> tuple[argparse.Namespace, str]:
    """Read the run's settings from the command line and name the run after them.

    The name holds the graph, the ball, every other setting changed from its default, and the
    seed, so runs with different settings never share a folder.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neighbors", default="4", help="how many nearby players each player is "
                        "connected to: 0, a number, or 'all'")
    parser.add_argument("--ball", choices=["held", "original"], default="held")
    parser.add_argument("--epochs", type=int, default=40)  # validation error is flat after ~40
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--aggregation", choices=["mean", "attention"], default="mean",
                        help="average the messages a player receives, or weigh them by attention")
    parser.add_argument("--paths", type=int, default=1, help="paths forecast per player")
    parser.add_argument("--loss", choices=["squared", "distance"], default="squared",
                        help="train on squared distance or distance from the real position")
    parser.add_argument("--mirror", action="store_true",
                        help="flip half the training batches top to bottom")
    parser.add_argument("--observed", type=int, default=N_OBSERVED,
                        help="how many samples of history the model sees: 0.2 s apart, or "
                        "one frame apart with --history-every 1")
    parser.add_argument("--history-every", type=int, choices=[1, SAMPLE_EVERY],
                        default=SAMPLE_EVERY, help="frames between history samples: 5 for the "
                        "usual 5 Hz, or 1 for every recorded frame (then 2 s is --observed 46)")
    parser.add_argument("--future-every", type=int, choices=[1, SAMPLE_EVERY],
                        default=SAMPLE_EVERY, help="1 also trains on every frame of the future; "
                        "forecasts are still scored every 0.2 s")
    parser.add_argument("--future", type=int, default=N_FUTURE,
                        help="how many 0.2 s steps the model forecasts")
    parser.add_argument("--stride", type=int, default=FPS,
                        help="frames between training windows; validation is always one a second")
    parser.add_argument("--schedule", choices=["constant", "cosine"], default="constant",
                        help="keep the learning rate fixed, or lower it to zero along a cosine")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--clip", type=float, default=0.0, help="largest gradient norm; 0 is off")
    parser.add_argument("--average", type=float, default=0.0,
                        help="score and save a running average of the weights that keeps this "
                        "share of itself at every step (for example 0.999); 0 is off")
    parser.add_argument("--layer", choices=["messages", *LIBRARY_LAYERS], default="messages",
                        help="our message layer, or a ready-made PyG layer to compare it with")
    parser.add_argument("--heads", type=int, default=1, help="attention heads of a PyG layer")
    parser.add_argument("--encoder-layers", type=int, default=1,
                        help="stacked GRU layers that read each player's history")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--residual", choices=["none", "line"], default="none",
                        help="'line' adds the fitted-line baseline to the model's output")
    parser.add_argument("--decode", choices=["positions", "steps"], default="positions",
                        help="output positions, or each step's movement summed into positions")
    parser.add_argument("--velocity-inputs", action="store_true",
                        help="also give the player encoder each frame's movement")
    parser.add_argument("--swap-ends", action="store_true",
                        help="flip half the training batches end to end, swapping the teams")
    parser.add_argument("--data", choices=DATASETS, default="soccertrack",
                        help="matches to train and validate on: SoccerTrack v2, the DFL "
                        "Bundesliga matches, those rounded to SoccerTrack's grid, or "
                        "SoccerTrack with either DFL version (validated on SoccerTrack)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default=None, help="default: cuda, then mps, then cpu")
    args = parser.parse_args()
    changed = [f"{key.replace('_', '-')}-{value}" for key, value in vars(args).items()
               if key not in NAMED_SETTINGS + UNNAMED_SETTINGS
               and value != parser.get_default(key)]
    name = "_".join([f"neighbors-{args.neighbors}", f"ball-{args.ball}", *changed,
                     f"seed-{args.seed}"])
    return args, name


def git_commit() -> str:
    """Return the code version, ending in "-dirty" if there are uncommitted changes."""
    result = subprocess.run(["git", "describe", "--always", "--dirty"],
                            capture_output=True, text=True, check=True)
    return result.stdout.strip()


def pick_device(requested: str | None) -> str:
    """Return the requested device, or the fastest one this machine has."""
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train_one_epoch(model, loader, optimizer, scheduler, device: str, args, averaged) -> float:
    """Update the model once on every batch and return the mean training loss."""
    model.train()
    losses = []
    for batch in loader:
        batch = batch.to(device)
        if args.mirror and torch.rand(()) < 0.5:
            batch = mirror(batch)
        if args.swap_ends and torch.rand(()) < 0.5:
            batch = swap_ends(batch)
        loss = path_loss(model, batch, args.loss)
        optimizer.zero_grad()
        loss.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if averaged is not None:
            averaged.update_parameters(model)
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()


def main() -> None:
    """Train one model, saving the epoch that scores best on the validation matches."""
    args, name = parse_args()
    settings = {key: value for key, value in vars(args).items() if key not in UNNAMED_SETTINGS}
    run_dir = args.output_dir / name
    config_path = run_dir / "config.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text())
        if any(key in saved and saved[key] != value for key, value in settings.items()):
            raise SystemExit(f"{run_dir} holds a run with other settings; move it first")

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    k = neighbor_count(args.neighbors)
    hold_ball = args.ball == "held"

    started = time.time()
    train_matches, val_matches = DATASETS[args.data]
    windows = window_settings(settings)
    train_graphs = load_graphs(train_matches, k, hold_ball, stride=args.stride, **windows)
    val_graphs = {m: load_graphs([m], k, hold_ball, **windows) for m in val_matches}
    loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)
    print(f"{len(train_graphs)} training windows, loaded in {time.time() - started:.0f} s; "
          f"device {device}", flush=True)

    model = build_model(settings).to(device)
    if args.weight_decay > 0:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                      weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = None
    if args.schedule == "cosine":
        steps = args.epochs * len(loader)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    averaged = None
    if args.average > 0:
        averaged = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.average))
    scored = model if averaged is None else averaged.module  # the weights scored and saved

    run_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps({**settings, "commit": git_commit()}, indent=2))

    best = None
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_loss = train_one_epoch(model, loader, optimizer, scheduler, device, args, averaged)
        scored.eval()
        results = score_matches(scored, val_graphs, device)
        line = (f"epoch {epoch:3d}  train loss {train_loss:.4f}  "
                f"val ADE {results['all']['ade']:.4f}  FDE {results['all']['fde']:.4f}  "
                f"travel {results['all']['travel']:.2f}  {time.time() - started:.0f} s")
        print(line, flush=True)
        with (run_dir / "log.txt").open("a") as log:
            log.write(line + "\n")
        if best is None or results["all"]["ade"] < best["all"]["ade"]:
            best = {**results, "epoch": epoch}
            if args.paths > 1:
                all_val = [graph for graphs in val_graphs.values() for graph in graphs]
                best["paths"] = path_stats(scored, all_val, device)
                print(f"           best of paths ADE {best['paths']['min_ade']:.3f}  "
                      f"most likely is closest {best['paths']['likely_is_closest']:.2f}")
            torch.save(scored.state_dict(), run_dir / "model.pt")
            (run_dir / "metrics.json").write_text(json.dumps(best, indent=2))
    print(f"best epoch {best['epoch']}  val ADE {best['all']['ade']:.4f}  "
          f"FDE {best['all']['fde']:.4f}  {run_dir}", flush=True)


if __name__ == "__main__":
    main()
