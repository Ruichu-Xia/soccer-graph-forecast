"""Save a few validation moments with what the action heads say, for a picture.

The moments are not hand-picked. Among the validation windows that come right after a pass or
cross and have an action in the next 2 s, it takes the ones a fixed share of the way through
the list (1/8, 3/8, 5/8 and 7/8 for four examples), whatever the model says there.

Each example holds the players, their last 2 s and forecast, the model's probability that each
player acts next, the player who really does, the real and forecast action and time, and (if
the run has a ball head) the real and forecast ball.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from soccer_forecast.actions import (
    ACTIONS,
    CROSS,
    PASS,
    ActionHeads,
    BallHead,
    ball_candidates,
    likely_path,
    load_labelled_graphs,
    who_scores,
)
from soccer_forecast.data import FPS, SAMPLE_EVERY, VAL_MATCHES
from soccer_forecast.graphs import neighbor_count, window_settings
from soccer_forecast.model import build_model, load_trained

RESULTS = Path("results/actions")
SECONDS = SAMPLE_EVERY / FPS  # one forecast step


def load_run(run_dir: Path):
    """Load a run of scripts/train_heads.py: the model, its heads, and the base run's settings."""
    settings = json.loads((run_dir / "config.json").read_text())
    config = settings["base_config"]
    if settings["joint"]:
        model = build_model(config)
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    else:
        model, _ = load_trained(Path(settings["base"]))
    heads = ActionHeads(config["hidden_size"], model.n_future, settings["last_touch"],
                        settings.get("rounds", 0), model.rate)
    heads.load_state_dict(torch.load(run_dir / "heads.pt", map_location="cpu"))
    ball_head = None
    if settings.get("ball"):
        ball_head = BallHead(config["hidden_size"], model.n_future, settings["last_touch"])
        ball_head.load_state_dict(torch.load(run_dir / "ball.pt", map_location="cpu"))
        ball_head.eval()
    return model.eval(), heads.eval(), ball_head, config


@torch.no_grad()
def describe(graph, model, heads, ball_head, rate: int) -> dict:
    """Return everything the picture shows about one window, as plain lists."""
    batch = Batch.from_data_list([graph])
    h = model.encode(batch)
    out = heads(h, batch)
    scores, target = who_scores(out, batch)
    chance = scores.softmax(dim=1)[0]  # the players, then "nobody"
    picked = int(chance[:-1].argmax())
    actor = int(target[0])
    forecast = likely_path(model, h, batch)
    example = {
        "now": batch.now.tolist(),
        "team": batch.team.tolist(),
        "history": [[point if seen else None for point, seen in zip(path, present)]
                    for path, present in zip(
                        (batch.now[:, None] + batch.history[:, ::rate]).tolist(),
                        batch.history_present[:, ::rate].tolist())],
        "forecast": (batch.now[:, None] + forecast).tolist(),
        "ball": batch.ball[0, -1].tolist(),
        "chance": chance[:-1].tolist(),
        "chance_nobody": float(chance[-1]),
        "actor": actor,
        "picked": picked,
        "last_actor": batch.last_actor.float().argmax().item() if batch.last_actor.any() else None,
        "what": ACTIONS[int(batch.what)],
        "when": (int(batch.when) + 1) * SECONDS,
        "what_picked": ACTIONS[int(out["what"][picked].argmax())],
        "when_picked": (int(out["when"][picked].argmax()) + 1) * SECONDS,
        "seconds_since_latest_event": float(batch.age),
        "real_ball": [(batch.ball[0, -1] + step).tolist() if seen else None
                      for step, seen in zip(batch.ball_y[0], batch.ball_seen[0])],
    }
    if ball_head is not None:
        paths, ball_scores = ball_candidates(ball_head(h, batch, forecast), batch)
        choice = int(ball_scores[0].argmax())
        example["ball_forecast"] = (batch.ball[0, -1] + paths[0, choice]).tolist()
        example["ball_toward"] = choice if choice < len(batch.now) else None
    return example


def main() -> None:
    """Pick the examples by position in the list and save them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RESULTS / "runs" / "heads_all_touch_ball")
    parser.add_argument("--examples", type=int, default=4)
    args = parser.parse_args()

    model, heads, ball_head, config = load_run(args.run)
    graphs = load_labelled_graphs(VAL_MATCHES, neighbor_count(config["neighbors"]),
                                  config["ball"] == "held", **window_settings(config))
    after_pass = [graph for graph in graphs
                  if graph.acts and graph.labelled and int(graph.last_kind) in (PASS, CROSS)]
    places = (2 * np.arange(args.examples) + 1) * len(after_pass) // (2 * args.examples)
    rate = SAMPLE_EVERY // config.get("history_every", SAMPLE_EVERY)  # history samples per step
    examples = [describe(after_pass[place], model, heads, ball_head, rate) for place in places]
    out = {"run": args.run.name, "windows_after_a_pass": len(after_pass),
           "places": places.tolist(), "examples": examples}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "examples.json").write_text(json.dumps(out))
    for example in examples:
        print(f"real: player {example['actor']} {example['what']} in {example['when']:.1f} s  |  "
              f"model: player {example['picked']} ({max(example['chance']):.0%}) "
              f"{example['what_picked']} in {example['when_picked']:.1f} s")
    print("wrote", RESULTS / "examples.json")


if __name__ == "__main__":
    main()
