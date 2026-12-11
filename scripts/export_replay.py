"""Save what-if clips for the replay page, demo/what_if_replay.html.

Seven validation moments right after a pass, evenly spaced through the list of all such moments
(the same list scripts/what_if_actions.py uses), so none is hand-picked. In each, the player the
model thinks most likely to act next is changed in five ways and every version is rolled forward
with soccer_forecast.simulate:

- recorded: nothing is changed.
- moved: the player starts 8 m further from where the ball was last seen.
- still: the player stands still for the whole simulation.
- gone: the player is not on the pitch.
- pressed: the nearest opponent runs straight at the player at 6 m/s.

It also writes demo/index.html, the page wrapped as a whole document: serve the folder with
"python -m http.server" and open it. demo/clips.json holds one moment per line: what really happened and each simulated version, as
positions every 0.2 s from 1.8 s before the moment to 4 s after it, the ball, the actions, and
who the model expected to act next at each look. The page moves everything in straight lines
between those positions, which is exactly how the simulation moves them.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from what_if_actions import TOUCH, moments_after_a_pass, what_ifs, who_chances

from soccer_forecast.actions import ACTIONS, OTHER, add_labels, load_events, load_run
from soccer_forecast.data import FPS, SAMPLE_EVERY, load_half, sample
from soccer_forecast.graphs import neighbor_count, to_graph
from soccer_forecast.simulate import run_to, simulate

RESULTS = Path("results/actions")
SPEED = 6.0  # metres a second: how fast the opponent closes the player down
WRAPPER = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>body {{ margin: 0; }} [hidden] {{ display: none !important; }}</style>
</head>
<body>
{page}</body>
</html>
"""


def flat(positions: np.ndarray) -> list:
    """Turn (steps, 2) positions into [x, y, x, y, ...] to the centimetre, None where missing."""
    return [None if np.isnan(value) else round(float(value), 2) for value in positions.ravel()]


def nearest_opponent(window: dict, player: int) -> int:
    """Return the player of the other team who is nearest to the given player now."""
    now = window["history"][:, -1]
    distance = np.linalg.norm(now - now[player], axis=1)
    distance[window["team"] == window["team"][player]] = np.inf
    return int(distance.argmin())


def main() -> None:
    """Simulate every version of every moment and write the clips."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RESULTS / "runs" / "joint_all_touch_w01_ball")
    parser.add_argument("--moments", type=int, default=7)
    parser.add_argument("--metres", type=float, default=8.0)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--out", type=Path, default=Path("demo/clips.json"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, heads, _, config = load_run(args.run)
    model, heads = model.to(device), heads.to(device)
    k, frames = neighbor_count(config["neighbors"]), config["observed"]
    moments = moments_after_a_pass(model, frames)
    steps = round(args.seconds * FPS / SAMPLE_EVERY)
    clips = []
    for number in range(1, args.moments + 1):
        match, half_name, window, label = moments[number * len(moments) // (args.moments + 1)]
        half, events = load_half(match, half_name), load_events(match, half_name)
        touch = {name: label[name] for name in TOUCH}
        chance = who_chances(model, heads, [add_labels(to_graph(window, k), label)], device)[0]
        mover = int(chance[:-1].argmax())
        presser = nearest_opponent(window, mover)

        first_frame = window["frame"] - (frames - 1)
        ticks = first_frame + SAMPLE_EVERY * np.arange((frames - 1) // SAMPLE_EVERY + steps + 1)
        real = sample(half["positions"], ticks)[:, window["tracks"]].swapaxes(0, 1)
        seen = (events["frame"] >= first_frame) & (events["frame"] <= ticks[-1]) & (
            events["kind"] != OTHER) & np.isin(events["track"], window["tracks"])
        clip = {
            "match": match, "half": half_name,
            "clock": f"{window['frame'] // FPS // 60}:{window['frame'] // FPS % 60:02d}",
            "team": window["team"].tolist(), "mover": mover, "presser": presser,
            "moment": (frames - 1) // SAMPLE_EVERY, "chance": round(float(chance[mover]), 3),
            "real": {"p": [flat(path) for path in real], "b": flat(sample(half["ball"], ticks)),
                     "e": [[int(frame - first_frame) // SAMPLE_EVERY,
                            int(np.flatnonzero(window["tracks"] == track)[0]), ACTIONS[kind]]
                           for frame, track, kind in zip(events["frame"][seen],
                                                         events["track"][seen],
                                                         events["kind"][seen])]},
            "versions": {},
        }
        versions = what_ifs(window, touch, mover, args.metres, args.seconds)
        versions["pressed"] = (window, touch, run_to(window, presser, window["history"][mover, -1],
                                                     SPEED, args.seconds))
        for name, (version, known, script) in versions.items():
            # With the player gone the others are renumbered: give them back their own numbers.
            shift = mover if name == "gone" else len(window["team"])
            own = lambda player, shift=shift: int(player) + (player >= shift)
            run = simulate(model, heads, version, known, k, args.seconds, device, script=script)
            paths = [flat(path[::SAMPLE_EVERY]) for path in run["positions"]]
            if name == "gone":
                paths.insert(mover, None)
            clip["versions"][name] = {
                "p": paths, "b": flat(run["ball"]),
                "e": [[int(frame) // SAMPLE_EVERY, own(player), ACTIONS[action]]
                      for frame, player, action in run["events"]],
                "l": [[int(frame) // SAMPLE_EVERY, None if player is None else own(player),
                       round(seen_chance, 3), None if at is None else int(at) // SAMPLE_EVERY,
                       None if action is None else ACTIONS[action]]
                      for frame, player, seen_chance, at, action in run["looks"]],
            }
        clips.append(clip)
        first = {name: (version["e"][0] if version["e"] else None)
                 for name, version in clip["versions"].items()}
        print(f"moment {number}: {match} {half_name} {clip['clock']}, player {mover} "
              f"({chance[mover]:.0%}); first actions: {first}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines = ",\n".join(json.dumps(clip, separators=(",", ":")) for clip in clips)
    args.out.write_text(f"[\n{lines}\n]\n")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1000:.0f} kB)")
    # The page itself is written without the outer document, so that it can be published as it
    # is. index.html wraps it for opening from this folder.
    page = (args.out.parent / "what_if_replay.html").read_text()
    (args.out.parent / "index.html").write_text(WRAPPER.format(page=page))


if __name__ == "__main__":
    main()
