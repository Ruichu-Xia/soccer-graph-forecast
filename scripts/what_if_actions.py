"""What if a player had been somewhere else? One validation moment, changed and played forward.

The moment is not hand-picked: it is one of the four examples of scripts/action_examples.py
(validation windows right after a pass, a fixed share of the way through the list). The player
moved is the one the model thinks most likely to act next, shifted straight away from where the
ball was last seen by a whole number of grid cells. Their last 2 s keep their shape; only where
they are changes.

Two things are saved for scripts/figures_actions.py:

- what_if.json: the model's outputs for the moment as recorded and with the player moved,
  and the same change made in every such moment: how the model's chances respond to moves of
  several sizes, and how often the simulated outcome changes.
- what_if_replay.json: both versions rolled forward with soccer_forecast.simulate, beside what
  really happened, and how often each player ends up with the ball over repeated runs in which
  who acts, when and what are drawn by their chances.

A simulation shows a plausible continuation under the model. Nothing can check it against what
would really have happened.
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
from action_examples import describe
from torch_geometric.loader import DataLoader

from soccer_forecast.actions import (
    ACTIONS,
    CROSS,
    PASS,
    add_labels,
    label_window,
    load_events,
    load_run,
    who_scores,
)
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
from soccer_forecast.simulate import on_grid, simulate
from soccer_forecast.what_if import moved

RESULTS = Path("results/actions")
TOUCH = ("last_actor", "last_kind", "age")
DISTANCES = (2.0, 4.0, 8.0, 12.0, 16.0)  # metres a player is moved for the overall numbers


def moments_after_a_pass(model, frames: int) -> list[tuple]:
    """List the validation windows right after a pass or cross that have an action ahead.

    Each is (match, half, window, label).
    """
    found = []
    for match in VAL_MATCHES:
        for half_name in ("1st", "2nd"):
            half, events = load_half(match, half_name), load_events(match, half_name)
            for start in window_starts(len(half["positions"])):
                window = cut_window(half, start, True, model.n_future, frames, 1)
                if window is None:
                    continue
                label = label_window(window, events)
                if label["actor"].any() and label["last_kind"] in (PASS, CROSS):
                    found.append((match, half_name, window, label))
    return found


@torch.no_grad()
def who_chances(model, heads, graphs: list, device: str) -> list[np.ndarray]:
    """Return, for each graph, the chance that each player acts next (then "nobody")."""
    chances = []
    for batch in DataLoader(graphs, batch_size=512):
        batch = batch.to(device)
        scores, _ = who_scores(heads(model.encode(batch), batch), batch)
        sizes = batch.batch.bincount().tolist()
        for row, players in zip(scores.softmax(dim=1).cpu().numpy(), sizes):
            chances.append(np.append(row[:players], row[-1]))
    return chances


def away_from_ball(window: dict, player: int, metres: float) -> np.ndarray:
    """Return the move that takes a player straight away from where the ball was last seen."""
    apart = window["history"][player, -1] - window["ball"][-1]
    return on_grid(apart / max(np.linalg.norm(apart), 1e-6) * metres)


def every_moment(model, heads, moments: list, k: int | None, metres: float, device: str) -> dict:
    """Move a player in every moment and average how the model's next-player chances respond.

    In each moment the model's most likely next player is moved away from the ball, then
    toward it. As a check, the player furthest from the ball is moved instead: that should
    change next to nothing.
    """
    def graphs(move) -> list:
        """Build every moment's graph after a move (None for the moment as recorded)."""
        out = []
        for (*_, window, label), top in zip(moments, tops):
            if move is not None:
                player = top if move != "far" else int(np.linalg.norm(
                    window["history"][:, -1] - window["ball"][-1], axis=1).argmax())
                sign = -1.0 if move == "toward" else 1.0
                window = moved(window, np.array([player]),
                               sign * away_from_ball(window, player, metres))
            out.append(add_labels(to_graph(window, k), label))
        return out

    tops = [0] * len(moments)
    recorded = who_chances(model, heads, graphs(None), device)
    tops = [int(chance[:-1].argmax()) for chance in recorded]
    before = np.array([chance[top] for chance, top in zip(recorded, tops)])
    summary = {"moments": len(moments), "metres": metres,
               "top_chance_as_recorded": float(before.mean())}
    for move in ("away", "toward", "far"):
        after = who_chances(model, heads, graphs(move), device)
        now = np.array([chance[top] for chance, top in zip(after, tops)])
        summary[f"top_chance_moved_{move}"] = float(now.mean())
        summary[f"top_pick_changes_moved_{move}"] = float(np.mean(
            [int(chance[:-1].argmax()) != top for chance, top in zip(after, tops)]))
    return summary


def played_forward(model, heads, moments: list, k: int | None, metres: float, seconds: float,
                   device: str) -> dict:
    """Simulate many moments as recorded and with the expected next player moved away.

    In each moment the player the model thinks most likely to act next is moved away from the
    ball, and both versions are rolled forward with the most likely actions. Returns how often
    that player makes the first action in each version, how often another player does once
    they are moved, and how much later they act when they still do.
    """
    graphs = [add_labels(to_graph(window, k), label) for *_, window, label in moments]
    tops = [int(chance[:-1].argmax()) for chance in who_chances(model, heads, graphs, device)]
    first = {"recorded": [], "moved": []}  # who acts first and after how many seconds
    for (*_, window, label), top in zip(moments, tops):
        touch = {name: label[name] for name in TOUCH}
        changed = moved(window, np.array([top]), away_from_ball(window, top, metres))
        for name, version in (("recorded", window), ("moved", changed)):
            events = simulate(model, heads, version, touch, k, seconds, device)["events"]
            now = window["history"].shape[1] - 1
            first[name].append((events[0][1], (events[0][0] - now) / FPS) if events else None)
    acts = {name: np.array([action is not None and action[0] == top
                            for action, top in zip(actions, tops)])
            for name, actions in first.items()}
    other = np.array([action is not None and action[0] != top
                      for action, top in zip(first["moved"], tops)])
    both = acts["recorded"] & acts["moved"]
    later = np.array([first["moved"][i][1] - first["recorded"][i][1] for i in np.flatnonzero(both)])
    return {
        "moments": len(moments), "metres": metres, "seconds": seconds,
        "expected_player_acts_first_as_recorded": float(acts["recorded"].mean()),
        "expected_player_acts_first_when_moved": float(acts["moved"].mean()),
        "another_player_acts_first_when_moved": float(other.mean()),
        "nobody_acts_when_moved": float(np.mean([action is None for action in first["moved"]])),
        "still_first_in_both": float(both.mean()),
        "seconds_later_when_still_first": float(later.mean()),
    }


def every_step(positions: np.ndarray) -> list:
    """Keep every fifth frame of (players, frames, 2) positions, as lists with None for gaps."""
    return [[None if np.isnan(point[0]) else [round(float(v), 2) for v in point]
             for point in path[::SAMPLE_EVERY]] for path in positions]


def spots(ball: np.ndarray) -> list:
    """Turn (samples, 2) ball positions into lists, with None where the ball has no record."""
    return [None if np.isnan(spot[0]) else [round(float(v), 2) for v in spot] for spot in ball]


def holder(run: dict, touch: dict) -> int | None:
    """Return who touched the ball last at the end of a simulation, None if nobody is known."""
    if run["events"]:
        return run["events"][-1][1]
    return int(touch["last_actor"].argmax()) if touch["last_actor"].any() else None


def main() -> None:
    """Change one moment, describe it before and after, and play both versions forward."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RESULTS / "runs" / "joint_all_touch_w01_ball")
    parser.add_argument("--example", type=int, default=2, help="which of the four examples")
    parser.add_argument("--metres", type=float, default=8.0, help="how far the player is moved")
    parser.add_argument("--seconds", type=float, default=4.0, help="how long to play forward")
    parser.add_argument("--runs", type=int, default=50, help="repeated runs with drawn actions")
    parser.add_argument("--thin", type=int, default=5,
                        help="play forward one moment in this many for the overall numbers")
    args = parser.parse_args()

    model, heads, ball_head, config = load_run(args.run)
    k, frames = neighbor_count(config["neighbors"]), config["observed"]
    moments = moments_after_a_pass(model, frames)
    place = (2 * args.example + 1) * len(moments) // 8
    match, half_name, window, label = moments[place]
    half = load_half(match, half_name)
    touch = {name: label[name] for name in TOUCH}

    before = describe(add_labels(to_graph(window, k), label), model, heads, ball_head, model.rate)
    mover = int(np.argmax(before["chance"]))  # the most likely to act next
    offset = away_from_ball(window, mover, args.metres)
    changed = moved(window, np.array([mover]), offset)
    after = describe(add_labels(to_graph(changed, k), label), model, heads, ball_head, model.rate)
    moment = {"match": match, "half": half_name, "frame": window["frame"],
              "place": place, "moments_after_a_pass": len(moments), "mover": mover,
              "offset": offset.tolist(), "run": args.run.name}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, heads = model.to(device), heads.to(device)
    by_distance = [every_moment(model, heads, moments, k, metres, device) for metres in DISTANCES]
    for overall in by_distance:
        print("every moment:", {name: round(value, 3) for name, value in overall.items()})
    forward = played_forward(model, heads, moments[::args.thin], k, args.metres, args.seconds,
                             device)
    print("played forward:", {name: round(value, 3) for name, value in forward.items()})
    (RESULTS / "what_if.json").write_text(json.dumps(
        {**moment, "before": before, "after": after, "by_distance": by_distance,
         "played_forward": forward}))
    for name, example in (("as recorded", before), ("player moved", after)):
        top = np.argsort(example["chance"])[::-1][:3]
        print(f"{name}: " + ", ".join(f"player {p} {example['chance'][p]:.0%}" for p in top)
              + f"; real next player {example['actor']}")

    steps = round(args.seconds * FPS / SAMPLE_EVERY)
    real_frames = window["frame"] - (frames - 1) + np.arange(frames + steps * SAMPLE_EVERY)
    real = sample(half["positions"], real_frames)[:, window["tracks"]].swapaxes(0, 1)
    replay = {**moment, "seconds": args.seconds, "team": window["team"].tolist(),
              "history_steps": (frames - 1) // SAMPLE_EVERY,
              "real": {"positions": every_step(real),
                       "ball": spots(sample(half["ball"], real_frames[::SAMPLE_EVERY]))}}
    for name, version in (("recorded", window), ("moved", changed)):
        run = simulate(model, heads, version, touch, k, args.seconds, device)
        ends = collections.Counter()
        for seed in range(args.runs):
            drawn = simulate(model, heads, version, touch, k, args.seconds, device,
                             torch.Generator().manual_seed(seed))
            ends[holder(drawn, touch)] += 1
        replay[name] = {
            "positions": every_step(run["positions"]), "ball": spots(run["ball"]),
            "events": [[int(frame) // SAMPLE_EVERY, int(player), ACTIONS[action]]
                       for frame, player, action in run["events"]],
            "ends_with": {str(player): count for player, count in ends.most_common()},
        }
        print(f"simulated, {name}: actions "
              + (", ".join(f"player {p} {a} at {(f - replay['history_steps']) * 0.2:.1f} s"
                           for f, p, a in replay[name]["events"]) or "none")
              + f"; over {args.runs} runs the ball ends with {dict(ends.most_common(4))}")
    (RESULTS / "what_if_replay.json").write_text(json.dumps(replay))
    print("wrote", RESULTS / "what_if.json", "and", RESULTS / "what_if_replay.json")


if __name__ == "__main__":
    main()
