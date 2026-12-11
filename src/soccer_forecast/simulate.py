"""Roll a moment forward on the model's own output: players, the next action, and the ball.

The model forecasts 2 s. To look further, simulate() repeats three things:

1. Look. Run the model on the last 2 s. It gives each player's path, who acts on the ball next
   (or nobody), in which 0.2 s step, and what they do.
2. Move. Every player follows their forecast path until that action, or for one second if no
   action comes sooner.
3. Act. When the action comes, the ball is at that player, and they become "the latest event"
   that the next look is told about.

Nothing recorded after the starting moment is read. What the model is shown is kept in the form
it was trained on: positions rounded to SoccerTrack's grid, and a ball that runs in a straight
line between the spots where it was touched and then stays at the last one.

follow() is the comparison: the same loop for the players, but the ball and the latest event are
read from the recording at every look. Its gap to simulate() is the cost of guessing the ball.
"""

import numpy as np
import torch
from torch_geometric.data import Batch

from soccer_forecast.actions import MAX_AGE, add_labels, label_window
from soccer_forecast.data import FPS, SAMPLE_EVERY, cut_window
from soccer_forecast.graphs import to_graph

GRID = np.array([1.05, 0.68])  # metres: SoccerTrack v2 records every position on this grid
LOOK_EVERY = 5  # steps of 0.2 s: look again at least once a second


def on_grid(positions: np.ndarray) -> np.ndarray:
    """Round positions to SoccerTrack's grid, as the recording does."""
    return (np.round(positions / GRID) * GRID).astype(np.float32)


def pick(chances: torch.Tensor, generator: torch.Generator | None) -> int:
    """Return the most likely option, or with a generator one drawn by its chance."""
    if generator is None:
        return int(chances.argmax())
    return int(torch.multinomial(chances, 1, generator=generator))


@torch.no_grad()
def look(model, heads, history: np.ndarray, ball: np.ndarray, team: np.ndarray,
         goalkeeper: np.ndarray, touch: dict, k: int | None, device: str,
         generator: torch.Generator | None = None) -> dict:
    """Run the model once on the last 2 s of a simulated moment.

    history is (players, frames, 2), not rounded; ball is (samples, 2), every 0.2 s; touch is
    what is known about the latest event: last_actor, last_kind and age (see label_window).
    Returns moves (players, steps, 2), each player's forecast movement from "now", and the
    chances for who (the players, then "nobody"), when (players, steps) and what (players, 5).

    A model with several paths per player gives each player their most likely path, or with a
    generator one drawn by the chance the model gives it.
    """
    players = len(team)
    window = {"history": on_grid(history), "team": team, "goalkeeper": goalkeeper,
              "future": np.zeros((players, model.n_future, 2), dtype=np.float32),
              "ball": ball.astype(np.float32)}
    label = {"actor": np.zeros(players, dtype=bool), "what": -1, "when": -1, "labelled": False,
             **touch}
    batch = Batch.from_data_list([add_labels(to_graph(window, k), label)]).to(device)
    h = model.encode(batch)
    out = heads(h, batch)
    paths, scores = model.read_paths(h, batch)
    chosen = scores.argmax(dim=1).cpu()
    if generator is not None and scores.shape[1] > 1:
        chosen = torch.multinomial(scores.softmax(dim=1).cpu(), 1, generator=generator)[:, 0]
    moves = paths.cpu()[torch.arange(len(paths)), chosen][:, model.fine - 1::model.fine]
    return {
        "moves": moves.numpy().astype(np.float64),
        "who": torch.cat([out["who"], out["nobody"]]).softmax(dim=0).cpu(),
        "when": out["when"].softmax(dim=-1).cpu(),
        "what": out["what"].softmax(dim=-1).cpu(),
    }


def walk(positions: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """Append every frame of the players' movement along their forecast steps.

    positions is (players, frames, 2) and moves (players, steps, 2), measured from the last
    frame. Players move in straight lines between the 0.2 s steps.
    """
    now = positions[:, -1:]
    corners = np.concatenate([now, now + moves], axis=1)  # (players, steps + 1, 2)
    share = np.arange(1, SAMPLE_EVERY + 1)[None, None, :, None] / SAMPLE_EVERY
    path = corners[:, :-1, None] + share * (corners[:, 1:, None] - corners[:, :-1, None])
    return np.concatenate([positions, path.reshape(len(positions), -1, 2)], axis=1)


def simulate(model, heads, window: dict, touch: dict, k: int | None, seconds: float,
             device: str = "cpu", generator: torch.Generator | None = None) -> dict:
    """Roll one window forward for the given number of seconds on the model's own output.

    window is a window of data.cut_window with a history of every recorded frame, and touch
    what is known about its latest event (the last_actor, last_kind and age of label_window).
    With a generator, who acts, when and what are drawn by their chances instead of taking the
    most likely, so repeated runs give different futures. If the model forecasts several paths
    per player, each player's path is drawn too.

    Returns:
    - positions (players, history frames + 25 * seconds, 2): the history, then the simulation.
    - ball (samples, 2): the ball every 0.2 s from the start of the history, as the model was
      shown it at the end: straight lines between touches, then where it was last touched.
    - events: (frame, player, action) for every action, frames counted from the first history
      frame.
    """
    frames = window["history"].shape[1]
    if (frames - 1) % SAMPLE_EVERY or len(window["ball"]) != (frames - 1) // SAMPLE_EVERY + 1:
        raise ValueError("simulate needs a history of every recorded frame")
    positions = window["history"].astype(np.float64)
    ball = [spot.astype(np.float64) for spot in window["ball"]]
    spot, spot_frame = ball[-1], (frames - 1) - touch["age"] * FPS  # where the ball was touched
    touch, events = dict(touch), []
    players = len(window["team"])
    steps_left = round(seconds * FPS / SAMPLE_EVERY)
    while steps_left > 0:
        seen = look(model, heads, positions[:, -frames:], np.stack(ball[-len(window["ball"]):]),
                    window["team"], window["goalkeeper"], touch, k, device, generator)
        advance, action = min(LOOK_EVERY, steps_left), None
        actor = pick(seen["who"], generator)
        if actor < players:
            step = pick(seen["when"][actor], generator)
            if step + 1 <= advance:
                advance, action = step + 1, pick(seen["what"][actor], generator)
        positions = walk(positions, seen["moves"][:, :advance])
        ball.extend([spot] * advance)  # as far as anyone knows, the ball is where it was
        frame = positions.shape[1] - 1
        if action is not None:
            # The ball is now at this player. Looking back, it ran here in a straight line.
            new_spot = on_grid(positions[actor, -1]).astype(np.float64)
            for sample in range(len(ball)):
                at = sample * SAMPLE_EVERY
                if spot_frame < at <= frame:
                    share = (at - spot_frame) / (frame - spot_frame)
                    ball[sample] = on_grid(spot + share * (new_spot - spot)).astype(np.float64)
            spot, spot_frame = new_spot, frame
            touch = {"last_actor": np.arange(players) == actor, "last_kind": action, "age": 0.0}
            events.append((frame, actor, action))
        else:
            touch["age"] = min((frame - spot_frame) / FPS, MAX_AGE)
        steps_left -= advance
    return {"positions": positions, "ball": np.stack(ball), "events": events}


def follow(model, heads, half: dict, events: dict, start: int, window: dict, k: int | None,
           seconds: float, device: str = "cpu") -> dict | None:
    """Roll one window forward for the players only, reading the real ball at every look.

    Each second the ball and the latest event are taken from the recording, as they were known
    at that moment, while the players keep their simulated paths. Returns the positions as
    simulate does, or None if the recording has no usable ball at one of the looks.
    """
    frames = window["history"].shape[1]
    positions = window["history"].astype(np.float64)
    dummy = np.zeros((len(window["team"]), model.n_future, 2), dtype=np.float32)
    for second in range(round(seconds * FPS / SAMPLE_EVERY / LOOK_EVERY)):
        later = start + second * LOOK_EVERY * SAMPLE_EVERY
        real = cut_window(half, later, True, model.n_future, frames, 1)
        if real is None:
            return None
        touch = label_window({"frame": real["frame"], "tracks": window["tracks"],
                              "future": dummy}, events)
        touch = {name: touch[name] for name in ("last_actor", "last_kind", "age")}
        seen = look(model, heads, positions[:, -frames:], real["ball"], window["team"],
                    window["goalkeeper"], touch, k, device)
        positions = walk(positions, seen["moves"][:, :LOOK_EVERY])
    return {"positions": positions}
