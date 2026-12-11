"""Who acts on the ball next, what they do, and when: labels, output heads, and scores.

SoccerTrack v2 labels every ball event with a class, a frame and a player. For each window the
target is the first action a player makes strictly after "now" and within the forecast horizon:
who (one of the players, or nobody), what (one of ACTIONS), and in which 0.2 s step.

The heads read each player's final state from a Forecaster, so they add outputs without changing
the position forecast. scripts/prepare_actions.py writes the per-half label files read here.
"""

import collections
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import to_dense_batch

from soccer_forecast.data import (
    FPS,
    N_FUTURE,
    N_OBSERVED,
    PROCESSED_DIR,
    SAMPLE_EVERY,
    TEAM_IDS,
    cut_window,
    load_half,
    window_starts,
)
from soccer_forecast.graphs import to_graph
from soccer_forecast.metrics import BATCH_SIZE
from soccer_forecast.model import (
    DISTANCE_SCALE,
    PlayerMessages,
    build_model,
    edge_features,
    load_trained,
    mlp,
)

ACTIONS = ("pass", "cross", "shot", "take", "win")  # what a player can do with the ball
PASS, CROSS, SHOT, TAKE, WIN = range(len(ACTIONS))
OTHER = len(ACTIONS)  # an event that is not a player's action: the ball going out
NO_EVENT = OTHER + 1  # "what the latest event was" when there is none
N_LAST = NO_EVENT + 1  # the values "what the latest event was" can take
# SoccerTrack v2's twelve event classes, and the action each one counts as. DRIVE marks a player
# starting to move with the ball, so it is when they take it. GOAL marks the shot that scored.
CLASS_OF = {
    "PASS": PASS, "HIGH PASS": PASS, "THROW IN": PASS, "FREE KICK": PASS, "HEADER": PASS,
    "CROSS": CROSS, "SHOT": SHOT, "GOAL": SHOT, "DRIVE": TAKE,
    "PLAYER SUCCESSFUL TACKLE": WIN, "BALL PLAYER BLOCK": WIN, "OUT": OTHER,
}
RAW_LABELS = tuple(CLASS_OF)
STOPS = ("OUT", "GOAL")  # after these the ball is out of play until the next event
MAX_AGE = 10.0  # seconds; "how long ago the latest event was" is capped here
LEADS = ((0, 2, "within 0.4 s"), (2, 5, "0.4 to 1 s ahead"), (5, 10, "1 to 2 s ahead"))
AFTER = {TAKE: "after a player takes the ball", PASS: "after a pass or cross",
         CROSS: "after a pass or cross"}  # groups of "what the latest event was"; the rest: other


def events_path(match_id: str, half_name: str) -> Path:
    """Return where one half's labelled events are stored."""
    return PROCESSED_DIR / "actions" / f"{match_id}_{half_name}.npz"


def load_events(match_id: str, half_name: str) -> dict[str, np.ndarray]:
    """Load one half's events: frame, kind (an action or OTHER) and the player's track column."""
    with np.load(events_path(match_id, half_name), allow_pickle=False) as arrays:
        return dict(arrays)


def distances_to_ball(half: dict[str, np.ndarray], frame: int) -> np.ndarray:
    """Return each track's distance to the ball at one frame, inf for a track not on the pitch."""
    distance = np.linalg.norm(half["positions"][frame] - half["ball"][frame], axis=1)
    return np.where(np.isfinite(distance), distance, np.inf)


def label_half(actions: list[dict], half: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Tie one half's labelled events to the track columns of its processed tracking.

    actions are the half's events as SoccerTrack v2 gives them: a class ("label"), a frame
    counted from 1, the acting team's side and usually a player id. The processed tracking has
    no player ids, so:

    1. Vote. At every event, the nearest player of the acting team to the ball is that event's
       candidate track. A track belongs to the player id that most of its events carry.
    2. Label. Each event goes to a track of its own player that is on the pitch at that frame
       (the nearest to the ball if there are several). An event with no such track, or with no
       player id, falls back to the nearest player of the acting team.

    Voting uses every event of the half, so it only settles who is who. Returns the arrays that
    scripts/prepare_actions.py saves, in frame order: frame (counted from 0), kind, track,
    sure (the labelled track is also the nearest of the acting team), raw (the original class,
    as an index into RAW_LABELS) and stops (the event stops play).
    """
    frames = np.array([action["frame"] - 1 for action in actions])  # the dataset counts from 1
    if not np.array_equal(np.unique(frames), half["event_frames"]):
        raise ValueError("the events do not match the processed event frames")
    sides = [TEAM_IDS[action["team"]] for action in actions]
    players = [action.get("player_id") for action in actions]
    distances = [distances_to_ball(half, frame) for frame in frames]
    nearest = np.array([int(np.where(half["team"] == side, distance, np.inf).argmin())
                        for distance, side in zip(distances, sides)])

    votes = collections.defaultdict(collections.Counter)  # track -> how often each id is nearest
    for track, player in zip(nearest, players):
        if player:
            votes[track][player] += 1
    tracks_of = collections.defaultdict(list)  # player id -> the tracks that belong to them
    for track, counts in votes.items():
        tracks_of[counts.most_common(1)[0][0]].append(track)

    track = nearest.copy()
    for event, (player, distance) in enumerate(zip(players, distances)):
        own = [candidate for candidate in tracks_of.get(player, [])
               if np.isfinite(distance[candidate])]
        if own:
            track[event] = min(own, key=lambda candidate: distance[candidate])
    order = np.argsort(frames, kind="stable")
    return {
        "frame": frames[order].astype(np.int32),
        "kind": np.array([CLASS_OF[action["label"]] for action in actions], dtype=np.int8)[order],
        "track": track[order].astype(np.int16),
        "sure": (track == nearest)[order],
        "raw": np.array([RAW_LABELS.index(action["label"]) for action in actions],
                        dtype=np.int8)[order],
        "stops": np.array([action["label"] in STOPS for action in actions])[order],
    }


def label_window(window: dict, events: dict[str, np.ndarray]) -> dict:
    """Return the action target of one window, and what is known about the latest event.

    The target is the first action by a player in frames now + 1 to the end of the forecast. An
    event at "now" itself has already happened: it is the latest event, an input. A window
    whose acting player is not on the pitch at "now" has no usable target ("labelled" is False).

    - actor: (players,) True for the player who acts first; all False if nobody acts.
    - what, when: the action and its 0.2 s step (0 is the first step); -1 if nobody acts.
    - last_actor, last_kind, age: who made the latest event at or before "now", what it was,
      and how many seconds ago.
    - ball_y, ball_seen, in_play (if the window holds the future ball): the ball's movement
      from where the model last saw it, which steps count, and whether play is on at "now".
      A step does not count while play is stopped: SoccerTrack's ball track is then only a
      line drawn to the restart.
    """
    now, tracks = window["frame"], window["tracks"]
    steps = window["future"].shape[1]
    frames = events["frame"]
    first_later = int(np.searchsorted(frames, now, side="right"))
    end = int(np.searchsorted(frames, now + SAMPLE_EVERY * steps, side="right"))

    label = {"actor": np.zeros(len(tracks), dtype=bool), "what": -1, "when": -1, "labelled": True,
             "last_actor": np.zeros(len(tracks), dtype=bool), "last_kind": NO_EVENT,
             "age": MAX_AGE}
    for event in range(first_later, end):
        if events["kind"][event] == OTHER:
            continue
        label["what"] = int(events["kind"][event])
        label["when"] = int(frames[event] - now - 1) // SAMPLE_EVERY
        label["actor"] = tracks == events["track"][event]
        label["labelled"] = bool(label["actor"].any())
        break
    if first_later > 0:
        latest = first_later - 1
        label["last_actor"] = tracks == events["track"][latest]
        label["last_kind"] = int(events["kind"][latest])
        label["age"] = min(float(now - frames[latest]) / FPS, MAX_AGE)
    if "ball_future" in window:
        stops = events["stops"] if "stops" in events else events["kind"] == OTHER
        step_frames = now + SAMPLE_EVERY * np.arange(1, steps + 1)
        latest_then = np.searchsorted(frames, step_frames, side="right") - 1
        playing = (latest_then < 0) | ~stops[np.maximum(latest_then, 0)]
        label["ball_y"] = window["ball_future"] - window["ball"][-1]
        label["ball_seen"] = np.isfinite(label["ball_y"]).all(axis=1) & playing
        label["in_play"] = bool(first_later == 0 or not stops[first_later - 1])
    return label


def add_labels(graph: Data, label: dict) -> Data:
    """Put a window's action target on its graph.

    Per-player fields have one row per player. Per-window fields have one row, so a batch of
    graphs has one row per window. No name contains "index" or "batch": PyG shifts those.
    """
    graph.actor = torch.from_numpy(label["actor"])
    graph.last_actor = torch.from_numpy(label["last_actor"])
    graph.acts = torch.tensor([bool(label["actor"].any())])
    graph.what = torch.tensor([label["what"]])
    graph.when = torch.tensor([label["when"]])
    graph.labelled = torch.tensor([label["labelled"]])
    graph.last_kind = torch.tensor([label["last_kind"]])
    graph.age = torch.tensor([label["age"]], dtype=torch.float32)
    if "ball_y" in label:
        graph.ball_y = torch.from_numpy(np.nan_to_num(label["ball_y"]).astype(np.float32))[None]
        graph.ball_seen = torch.from_numpy(label["ball_seen"])[None]
        graph.in_play = torch.tensor([label["in_play"]])
    return graph


def labelled_windows(
    match_ids, hold_ball: bool, n_observed: int = N_OBSERVED, n_future: int = N_FUTURE,
    stride: int = FPS, history_every: int = SAMPLE_EVERY, future_every: int = SAMPLE_EVERY,
):
    """Yield every window of the given matches with its action target, as (window, label).

    The windows are exactly those of data.load_windows with the same settings.
    """
    for match_id in match_ids:
        for half_name in ("1st", "2nd"):
            half, events = load_half(match_id, half_name), load_events(match_id, half_name)
            for start in window_starts(len(half["positions"]), stride):
                window = cut_window(half, start, hold_ball, n_future, n_observed, history_every,
                                    future_every)
                if window is not None:
                    yield window, label_window(window, events)


def load_labelled_graphs(match_ids, k: int | None, hold_ball: bool, **settings) -> list[Data]:
    """Load every window of the given matches as a graph that also carries its action target.

    settings are those of labelled_windows: the history, the future and the stride.
    """
    return [add_labels(to_graph(window, k), label)
            for window, label in labelled_windows(match_ids, hold_ball, **settings)]


def load_run(run_dir: Path):
    """Load a run of scripts/train_heads.py, ready for use on the CPU.

    Returns the model, its action heads, its ball head (None if it has none) and the settings
    of the position model it is built on.
    """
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


def head_inputs(h: torch.Tensor, batch, last_touch: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Return what the heads read for each player, and for each window (its players' average).

    With last_touch, both also hold what the latest event was and how long ago, and each player
    whether they made it.
    """
    pooled = global_mean_pool(h, batch.batch)
    if last_touch:
        kind = nn.functional.one_hot(batch.last_kind, N_LAST).float()
        moment = torch.cat([kind, batch.age[:, None] / MAX_AGE], dim=-1)
        h = torch.cat([h, batch.last_actor[:, None].float(), moment[batch.batch]], dim=-1)
        pooled = torch.cat([pooled, moment], dim=-1)
    return h, pooled


def input_sizes(size: int, last_touch: bool) -> tuple[int, int]:
    """Return how many inputs head_inputs gives per player and per window."""
    moment = N_LAST + 1 if last_touch else 0
    return size + moment + (1 if last_touch else 0), size + moment


class ActionHeads(nn.Module):
    """Read who acts next, what they do and when from each player's final state.

    - who: one score per player, and one for "nobody" from the average of the players' states.
      A softmax over a window's players and "nobody" gives the probabilities.
    - what: scores for ACTIONS, read from a player's state: what that player would do.
    - when: scores for the 0.2 s steps, read the same way.

    With last_touch, every head also sees what is known about the latest event: whether this
    player made it, what it was, and how long ago.

    With rounds, the players first exchange that many more rounds of messages along the graph's
    edges, in layers that belong to the heads. The model's own states are only read, so its
    position forecast is untouched, but who acts next can then depend on the other players in
    ways the position forecast never needed. rate is the model's history samples per 0.2 s step,
    which the edges' relative velocities need.
    """

    def __init__(self, size: int, n_future: int = N_FUTURE, last_touch: bool = False,
                 rounds: int = 0, rate: int = 1) -> None:
        """Create the four small networks, and the extra message rounds if there are any."""
        super().__init__()
        self.last_touch = last_touch
        self.rate = rate
        player, window = input_sizes(size, last_touch)
        self.enter = mlp(player, size, size) if rounds else None  # mixes in the latest event
        self.rounds = nn.ModuleList(PlayerMessages(size, attention=True) for _ in range(rounds))
        self.who = mlp(player, size, 1)
        self.nobody = mlp(window, size, 1)
        self.what = mlp(player, size, len(ACTIONS))
        self.when = mlp(player, size, n_future)

    def forward(self, h: torch.Tensor, batch) -> dict[str, torch.Tensor]:
        """Return who (players,), nobody (windows,), what (players, 5), when (players, steps)."""
        if self.enter is not None:
            h = h + self.enter(head_inputs(h, batch, self.last_touch)[0])
            edges = edge_features(batch, self.rate)
            for messages in self.rounds:
                h = messages(h, batch.edge_index, edges)
        h, pooled = head_inputs(h, batch, self.last_touch)
        return {"who": self.who(h)[:, 0], "nobody": self.nobody(pooled)[:, 0],
                "what": self.what(h), "when": self.when(h)}


def who_scores(out: dict[str, torch.Tensor], batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Arrange the who scores as (windows, most players + 1), with "nobody" in the last column.

    Also returns each window's target column: its acting player, or the last column.
    """
    scores, _ = to_dense_batch(out["who"], batch.batch, fill_value=-torch.inf)
    actor, _ = to_dense_batch(batch.actor, batch.batch, fill_value=False)
    nobody = scores.shape[1]
    target = torch.where(batch.acts, actor.float().argmax(dim=1), nobody)
    return torch.cat([scores, out["nobody"][:, None]], dim=1), target


def head_loss(out: dict[str, torch.Tensor], batch) -> torch.Tensor:
    """Cross-entropy for who, plus what and when for the players who act.

    Windows without a usable target are left out. A batch with none of them costs nothing.
    """
    scores, target = who_scores(out, batch)
    keep = batch.labelled
    loss = out["who"].sum() * 0.0
    if keep.any():
        loss = loss + nn.functional.cross_entropy(scores[keep], target[keep])
    acting = batch.actor & batch.labelled[batch.batch]  # one player in each window with an action
    if acting.any():
        window = batch.batch[acting]
        loss = loss + nn.functional.cross_entropy(out["what"][acting], batch.what[window])
        loss = loss + nn.functional.cross_entropy(out["when"][acting], batch.when[window])
    return loss


@torch.no_grad()
def predict_actions(model, heads: ActionHeads, graphs: list[Data], device: str) -> dict:
    """Run the model and heads over the graphs; return one row per window, as numpy arrays.

    - acts, labelled, what, when, last_kind: the targets and the latest event, as on the graphs.
    - rank: where the real actor comes when players are sorted by their who score (0 is first).
    - calls_nobody: "nobody" scores higher than every player.
    - what_true, when_true: the what and when read from the real actor's state.
    - what_picked: the what read from the highest-scoring player's state.
    - nearest, same, rule: whether three simple rules name the real actor: the player nearest
      the held ball; the player who made the latest event; and "the same player if they just
      took the ball, otherwise their nearest teammate to the held ball".
    """
    rows: dict[str, list] = {}
    for batch in DataLoader(graphs, batch_size=BATCH_SIZE):
        batch = batch.to(device)
        out = heads(model.encode(batch), batch)
        scores, mask = to_dense_batch(out["who"], batch.batch, fill_value=-torch.inf)
        actor, _ = to_dense_batch(batch.actor, batch.batch, fill_value=False)
        window = torch.arange(len(scores), device=scores.device)
        true = actor.float().argmax(dim=1)  # only meaningful where a player acts
        order = scores.argsort(dim=1, descending=True, stable=True)
        what, _ = to_dense_batch(out["what"], batch.batch)
        when, _ = to_dense_batch(out["when"], batch.batch)

        to_ball = (batch.now - batch.ball[batch.batch, -1]).norm(dim=-1)
        distance, _ = to_dense_batch(to_ball, batch.batch, fill_value=torch.inf)
        last, _ = to_dense_batch(batch.last_actor, batch.batch, fill_value=False)
        team, _ = to_dense_batch(batch.team.long(), batch.batch, fill_value=-1)
        last_player, known = last.float().argmax(dim=1), last.any(dim=1)
        mates = (team == team[window, last_player][:, None]) & mask & ~last & known[:, None]
        nearest = distance.argmin(dim=1)
        nearest_mate = distance.masked_fill(~mates, torch.inf).argmin(dim=1)
        rule = torch.where((batch.last_kind == TAKE) & known, last_player,
                           torch.where(mates.any(dim=1), nearest_mate, nearest))
        part = {
            "acts": batch.acts, "labelled": batch.labelled, "what": batch.what,
            "when": batch.when, "last_kind": batch.last_kind,
            "rank": (order == true[:, None]).float().argmax(dim=1),
            "calls_nobody": out["nobody"] > scores.max(dim=1).values,
            "what_true": what[window, true].argmax(dim=-1),
            "when_true": when[window, true].argmax(dim=-1),
            "what_picked": what[window, order[:, 0]].argmax(dim=-1),
            "nearest": nearest == true, "same": known & (last_player == true),
            "rule": rule == true,
        }
        for name, values in part.items():
            rows.setdefault(name, []).append(values.cpu().numpy())
    return {name: np.concatenate(parts) for name, parts in rows.items()}


def usual_what(rows: dict) -> np.ndarray:
    """Return the most common action after each kind of latest event, from windows that act."""
    usual = np.full(N_LAST, PASS)
    acting = rows["acts"] & rows["labelled"]
    for kind in range(N_LAST):
        counts = np.bincount(rows["what"][acting & (rows["last_kind"] == kind)],
                             minlength=len(ACTIONS))
        if counts.sum() > 0:
            usual[kind] = counts.argmax()
    return usual


def after_group(last_kind: np.ndarray) -> np.ndarray:
    """Name the group each window's latest event falls in."""
    return np.array([AFTER.get(int(kind), "after anything else") for kind in last_kind])


def score_actions(rows: dict, usual: np.ndarray, usual_step: int) -> dict:
    """Score who, what and when over windows with a usable target.

    usual and usual_step come from the training matches: the most common action after each kind
    of latest event, and the most common step. They are the rules that what and when must beat.
    Every "who" share is over windows where a player acts, so it can be compared with the rules.
    """
    keep = rows["labelled"]
    rows = {name: values[keep] for name, values in rows.items()}
    acting = rows["acts"]
    rank, what, when = rows["rank"][acting], rows["what"][acting], rows["when"][acting]

    def who(select: np.ndarray) -> dict:
        """Score who over a subset of the windows where a player acts."""
        if not select.any():
            return {"windows": 0}
        return {
            "windows": int(select.sum()),
            "top1": float((rank[select] == 0).mean()),
            "top3": float((rank[select] < 3).mean()),
            "nearest_to_held_ball": float(rows["nearest"][acting][select].mean()),
            "same_player_as_latest_event": float(rows["same"][acting][select].mean()),
            "rule_with_latest_event": float(rows["rule"][acting][select].mean()),
        }

    everything = np.ones(len(rank), dtype=bool)
    groups = after_group(rows["last_kind"][acting])
    scores = {
        "windows": len(acting),
        "share_with_an_action": float(acting.mean()),
        "anything_happens_right": float((rows["calls_nobody"] != acting).mean()),
        "who": who(everything),
        "who_by_latest_event": {name: who(groups == name) for name in sorted(set(groups))},
        "who_by_lead": {name: who((when >= low) & (when < high)) for low, high, name in LEADS},
    }

    what_true = rows["what_true"][acting]
    right = what_true == what
    scores["what"] = {
        "accuracy": float(right.mean()),
        "usual_after_latest_event": float((usual[rows["last_kind"][acting]] == what).mean()),
        "who_and_what_right": float(((rank == 0) & (rows["what_picked"][acting] == what)).mean()),
        "by_class": {
            name: {
                "count": int((what == kind).sum()),
                "recall": float(right[what == kind].mean()) if (what == kind).any() else None,
                "precision": (float(right[what_true == kind].mean())
                              if (what_true == kind).any() else None),
            }
            for kind, name in enumerate(ACTIONS)
        },
    }
    seconds = SAMPLE_EVERY / FPS
    scores["when"] = {
        "error_seconds": float(np.abs(rows["when_true"][acting] - when).mean() * seconds),
        "usual_step_error_seconds": float(np.abs(usual_step - when).mean() * seconds),
    }
    return scores


class BallHead(nn.Module):
    """Forecast the ball as one candidate path toward each player, plus "stays where it is".

    The candidate toward a player starts where the model last saw the ball and, at each step,
    is a learned share of the way to where that player is forecast to be. A share of 1 means the
    ball is with the player. Each candidate has a score, and so does "stays". Only the candidate
    closest to the real ball is trained (see ball_loss), so a forecast commits to one player
    instead of drifting between two.

    plain is the comparison: the ball's movement read straight from the window's pooled state.
    """

    def __init__(self, size: int, n_future: int = N_FUTURE, last_touch: bool = False) -> None:
        """Create the networks for the candidates, the "stays" score and the comparison."""
        super().__init__()
        self.last_touch = last_touch
        self.n_future = n_future
        player, window = input_sizes(size, last_touch)
        self.toward = mlp(player, size, 1 + n_future)  # a score, then the share at each step
        self.stays = mlp(window, size, 1)
        self.plain = mlp(window, size, 2 * n_future)

    def forward(self, h: torch.Tensor, batch, forecast: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the candidates (players, steps, 2), their scores, "stays", and the comparison.

        forecast is each player's forecast movement, (players, steps, 2). It is used as given:
        training the ball never changes where players are forecast to go.
        """
        h, pooled = head_inputs(h, batch, self.last_touch)
        toward = self.toward(h)
        to_player = batch.now[:, None] + forecast.detach() - batch.ball[batch.batch, -1][:, None]
        return {
            "paths": toward[:, 1:].sigmoid()[..., None] * to_player,
            "scores": toward[:, 0],
            "stays": self.stays(pooled)[:, 0],
            "plain": self.plain(pooled).view(-1, self.n_future, 2) * DISTANCE_SCALE,
        }


def ball_candidates(out: dict[str, torch.Tensor], batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Arrange the ball candidates as (windows, most players + 1, steps, 2), "stays" last.

    Also returns their scores, (windows, most players + 1); padding scores -inf.
    """
    paths, _ = to_dense_batch(out["paths"], batch.batch)
    scores, _ = to_dense_batch(out["scores"], batch.batch, fill_value=-torch.inf)
    stays = paths.new_zeros(len(paths), 1, *paths.shape[2:])
    return torch.cat([paths, stays], dim=1), torch.cat([scores, out["stays"][:, None]], dim=1)


def candidate_errors(paths: torch.Tensor, scores: torch.Tensor, batch) -> torch.Tensor:
    """Return each candidate's distance from the real ball, summed over the steps that count.

    (windows, candidates); inf for padding, so it is never the closest.
    """
    distance = (paths - batch.ball_y[:, None]).norm(dim=-1) * batch.ball_seen[:, None]
    return distance.sum(dim=-1).masked_fill(scores.isinf(), torch.inf)


def ball_loss(out: dict[str, torch.Tensor], batch) -> torch.Tensor:
    """Train the candidate closest to the real ball, the scores to pick it, and the comparison.

    Distances are in units of DISTANCE_SCALE and averaged per step that counts. Windows with no
    such step are left out.
    """
    paths, scores = ball_candidates(out, batch)
    totals = candidate_errors(paths, scores, batch)
    closest = totals.argmin(dim=1)
    keep = batch.ball_seen.any(dim=1)
    steps = batch.ball_seen.sum().clamp(min=1) * DISTANCE_SCALE
    loss = totals.gather(1, closest[:, None])[keep].sum() / steps
    plain = (out["plain"] - batch.ball_y).norm(dim=-1) * batch.ball_seen
    loss = loss + plain.sum() / steps
    if keep.any():
        loss = loss + nn.functional.cross_entropy(scores[keep], closest[keep])
    return loss


@torch.no_grad()
def predict_ball(model, head: BallHead, graphs: list[Data], device: str) -> dict:
    """Run the model and ball head over the graphs; return each window's errors per step.

    likely, best, plain and stays are (windows, steps) distances in metres from the real ball
    for the highest-scoring candidate, the closest candidate (picked with the real ball, so
    optimistic), the comparison, and "the ball stays where the model last saw it". seen says
    which steps count, in_play whether play is on at "now", and picks_stays whether "stays"
    scores highest.
    """
    rows: dict[str, list] = {}
    for batch in DataLoader(graphs, batch_size=BATCH_SIZE):
        batch = batch.to(device)
        h = model.encode(batch)
        out = head(h, batch, likely_path(model, h, batch))
        paths, scores = ball_candidates(out, batch)
        window = torch.arange(len(paths), device=paths.device)
        distance = (paths - batch.ball_y[:, None]).norm(dim=-1)  # (windows, candidates, steps)
        closest = candidate_errors(paths, scores, batch).argmin(dim=1)
        picked = scores.argmax(dim=1)
        part = {
            "likely": distance[window, picked], "best": distance[window, closest],
            "plain": (out["plain"] - batch.ball_y).norm(dim=-1),
            "stays": batch.ball_y.norm(dim=-1), "seen": batch.ball_seen,
            "in_play": batch.in_play, "picks_stays": picked == scores.shape[1] - 1,
            "picks_closest": picked == closest,
        }
        for name, values in part.items():
            rows.setdefault(name, []).append(values.cpu().numpy())
    return {name: np.concatenate(parts) for name, parts in rows.items()}


def likely_path(model, h: torch.Tensor, batch) -> torch.Tensor:
    """Return each player's most likely forecast movement from their states.

    (players, steps, 2), measured from where each player is now.
    """
    paths, scores = model.read_paths(h, batch)
    path = paths[torch.arange(len(paths), device=paths.device), scores.argmax(dim=1)]
    return path[:, model.fine - 1::model.fine]


def score_ball(rows: dict) -> dict:
    """Average the ball errors over the steps that count, for windows where play is on.

    ade is over every such step and fde over the last step, as for players.
    """
    select = rows["in_play"] & rows["seen"].any(axis=1)
    seen = rows["seen"][select]
    scores = {"windows": int(select.sum()),
              "share_of_windows_in_play": float(rows["in_play"].mean()),
              "picks_stays": float(rows["picks_stays"][select].mean()),
              "picks_closest": float(rows["picks_closest"][select].mean())}
    for name in ("likely", "best", "plain", "stays"):
        distance = rows[name][select]
        scores[name] = {"ade": float(distance[seen].mean()),
                        "fde": float(distance[:, -1][seen[:, -1]].mean())}
    return scores
