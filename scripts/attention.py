"""Measure which players an attention model focuses on in each round, and save one example.

Averages every validation edge's attention weight by the sender's rank among the receiver's
senders (nearest first), by distance, by team, and by whether the sender is the player nearest
the ball. Saves outputs/attention_weights.json, plus outputs/attention_example.json: the last
round's weights of the player nearest the ball in one window (a third of the way through M1),
for drawing on a pitch.
"""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
from torch_geometric.utils import degree, scatter

from soccer_forecast.data import VAL_MATCHES, load_windows
from soccer_forecast.graphs import load_graphs, neighbor_count, to_graph, window_settings
from soccer_forecast.model import attention_weights, load_trained

OUTPUT_DIR = Path("outputs")
DISTANCE_BINS = [0, 5, 10, 20, 40, np.inf]  # metres between sender and receiver, now
FINAL_RUN = ("neighbors-all_ball-held_hidden-size-128_rounds-3_aggregation-attention_"
             "loss-distance_seed-0")


def parse_args() -> argparse.Namespace:
    """Read which attention run to measure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=FINAL_RUN, help="attention run folder in outputs/")
    parser.add_argument("--runs-dir", type=Path, default=OUTPUT_DIR, help="where the run is")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR, help="where to save")
    return parser.parse_args()


def describe_edges(batch) -> dict[str, torch.Tensor]:
    """Describe each edge: sender rank (0 = nearest), distance, same team, sender nearest ball."""
    senders, receivers = batch.edge_index
    distance = (batch.now[senders] - batch.now[receivers]).norm(dim=-1)
    # Sort edges by receiver, then distance; a sender's rank is its place in its receiver's run.
    order = torch.argsort(receivers.double() * 1e4 + distance.double())
    sorted_receivers = receivers[order]
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order)) - torch.searchsorted(sorted_receivers, sorted_receivers)
    to_ball = (batch.now - batch.ball[batch.batch, -1]).norm(dim=-1)
    nearest_ball = to_ball == scatter(to_ball, batch.batch, reduce="min")[batch.batch]
    return {"rank": rank, "distance": distance,
            "same_team": batch.team[senders] == batch.team[receivers],
            "sender_nearest_ball": nearest_ball[senders],
            "even": 1 / degree(receivers, batch.num_nodes)[receivers]}


def summarize(weights: list[np.ndarray], edges: dict[str, np.ndarray]) -> dict:
    """Average each round's weights by rank, team, ball, and distance, plus the even share."""
    summary = defaultdict(dict)
    ranks, distance = edges["rank"], edges["distance"]
    same, ball = edges["same_team"], edges["sender_nearest_ball"]
    for r, w in enumerate(weights, start=1):
        r = str(r)
        summary["by_rank"][r] = [float(w[ranks == i].mean()) for i in range(ranks.max() + 1)]
        summary["by_team"][r] = {"teammate": float(w[same].mean()),
                                 "opponent": float(w[~same].mean())}
        summary["by_ball"][r] = {"nearest ball": float(w[ball].mean()),
                                 "others": float(w[~ball].mean())}
        summary["by_distance"][r] = [float(w[(distance >= lo) & (distance < hi)].mean())
                                     for lo, hi in pairwise(DISTANCE_BINS)]
        summary["uniform"][r] = float(edges["even"].mean())
    return dict(summary)


@torch.no_grad()
def example(model, k: int | None, windows: dict) -> dict:
    """Return one window's players and forecasts, and the ball-nearest player's weights."""
    match = VAL_MATCHES[0]
    windows = load_windows(match, hold_ball=True, **windows)
    index = len(windows) // 3  # a fixed position, not a hand-picked moment
    window = windows[index]
    batch = Batch.from_data_list([to_graph(window, k)])
    last_round = attention_weights(model, batch)[-1]
    now = window["history"][:, -1]
    receiver = int(np.linalg.norm(now - window["ball"][-1], axis=-1).argmin())
    senders, receivers = batch.edge_index
    into = receivers == receiver
    forecast = now[:, None] + model(batch).numpy()

    def listed(array):
        """Turn an array into nested lists, with None where a position is missing."""
        return np.where(np.isnan(array), None, array).tolist()

    return {"match": match, "window": index, "receiver": receiver, "now": listed(now),
            "team": window["team"].tolist(), "history": listed(window["history"]),
            "future": listed(window["future"]), "forecast": listed(forecast),
            "ball": listed(window["ball"]),
            "weights": {str(int(s)): float(w) for s, w in zip(senders[into], last_round[into])}}


def main() -> None:
    """Measure the run's attention on every validation window and save both files."""
    args = parse_args()
    model, config = load_trained(args.runs_dir / args.run)
    k = neighbor_count(config["neighbors"])
    windows = window_settings(config)
    graphs = load_graphs(VAL_MATCHES, k, hold_ball=config["ball"] == "held", **windows)

    weights, edges = [], defaultdict(list)
    for batch in DataLoader(graphs, batch_size=512):
        weights.append([w.numpy() for w in attention_weights(model, batch)])
        for name, values in describe_edges(batch).items():
            edges[name].append(values.numpy())
    weights = [np.concatenate(per_round) for per_round in zip(*weights)]
    edges = {name: np.concatenate(parts) for name, parts in edges.items()}

    summary = summarize(weights, edges)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "attention_weights.json").write_text(json.dumps(summary, indent=2))
    (args.out_dir / "attention_example.json").write_text(json.dumps(example(model, k, windows)))
    last = str(len(weights))
    print(f"{args.run}: {len(edges['rank'])} edges per round")
    for r in summary["by_rank"]:
        nearest = summary["by_rank"][r][0]
        print(f"round {r}: nearest sender {nearest:.1%}, even share {summary['uniform'][r]:.1%}, "
              f"by distance " + " ".join(f"{100 * w:.1f}%" for w in summary["by_distance"][r]))
    print(f"last round, teammates {summary['by_team'][last]['teammate']:.1%} vs opponents "
          f"{summary['by_team'][last]['opponent']:.1%}")
    print(f"Saved attention_weights.json and attention_example.json in {args.out_dir}/")


if __name__ == "__main__":
    main()
