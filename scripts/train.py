"""Train the forecasting model and score it on the validation matches."""

import argparse
import json
import subprocess
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from soccer_forecast.data import TRAIN_MATCHES, VAL_MATCHES
from soccer_forecast.graphs import load_graphs, mirror, neighbor_count
from soccer_forecast.metrics import path_stats, score_matches
from soccer_forecast.model import Forecaster, path_loss

OUTPUT_DIR = Path("outputs")
NAMED_SETTINGS = ("neighbors", "ball", "seed")  # always in a run's name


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
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    changed = [f"{key.replace('_', '-')}-{value}" for key, value in vars(args).items()
               if key not in NAMED_SETTINGS and value != parser.get_default(key)]
    name = "_".join([f"neighbors-{args.neighbors}", f"ball-{args.ball}", *changed,
                     f"seed-{args.seed}"])
    return args, name


def git_commit() -> str:
    """Return the code version, ending in "-dirty" if there are uncommitted changes."""
    result = subprocess.run(["git", "describe", "--always", "--dirty"],
                            capture_output=True, text=True, check=True)
    return result.stdout.strip()


def train_one_epoch(model, loader, optimizer, device: str, loss_name: str, flip: bool) -> float:
    """Update the model once on every batch and return the mean training loss."""
    losses = []
    for batch in loader:
        batch = batch.to(device)
        if flip and torch.rand(()) < 0.5:
            batch = mirror(batch)
        loss = path_loss(model, batch, loss_name)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return sum(losses) / len(losses)


def main() -> None:
    """Train one model, saving the epoch that scores best on the validation matches."""
    args, name = parse_args()
    run_dir = OUTPUT_DIR / name
    config_path = run_dir / "config.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text())
        if any(saved.get(key) != value for key, value in vars(args).items()):
            raise SystemExit(f"{run_dir} holds a run with other settings; move it first")

    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    k = neighbor_count(args.neighbors)
    hold_ball = args.ball == "held"

    train_graphs = load_graphs(TRAIN_MATCHES, k, hold_ball)
    val_graphs = {m: load_graphs([m], k, hold_ball) for m in VAL_MATCHES}
    loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)

    model = Forecaster(args.hidden_size, args.rounds, args.paths,
                       args.aggregation == "attention").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    run_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps({**vars(args), "commit": git_commit()}, indent=2))

    best = None
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, loader, optimizer, device, args.loss, args.mirror)
        results = score_matches(model, val_graphs, device)
        print(f"epoch {epoch:3d}  train loss {train_loss:.3f}  "
              f"val ADE {results['all']['ade']:.3f}  FDE {results['all']['fde']:.3f}  "
              f"travel {results['all']['travel']:.2f}", flush=True)
        if best is None or results["all"]["ade"] < best["all"]["ade"]:
            best = {**results, "epoch": epoch}
            if args.paths > 1:
                all_val = [graph for graphs in val_graphs.values() for graph in graphs]
                best["paths"] = path_stats(model, all_val, device)
                print(f"           best of paths ADE {best['paths']['min_ade']:.3f}  "
                      f"most likely is closest {best['paths']['likely_is_closest']:.2f}")
            torch.save(model.state_dict(), run_dir / "model.pt")
            (run_dir / "metrics.json").write_text(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
