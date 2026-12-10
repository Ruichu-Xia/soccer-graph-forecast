"""Read SoccerTrack v2 files and cut each half into 4-second windows.

Every array here is indexed by 0-based frame at 25 frames per second. The dataset's own frame
numbers start at 1, so they are converted when read.
"""

import json
from pathlib import Path

import ijson
import numpy as np

FPS = 25
SAMPLE_EVERY = 5  # keep every 5th frame: 25 fps becomes 5 Hz
N_OBSERVED = 10
N_FUTURE = 10
WINDOW_FRAMES = SAMPLE_EVERY * (N_OBSERVED + N_FUTURE - 1) + 1

TEAM_IDS = {"left": 0, "right": 1}

TRAIN_MATCHES = ("118575", "118576", "118577", "118578", "128058", "132877")  # M3-M6, M8, M10
VAL_MATCHES = ("117092", "117093")  # M1, M2: every choice is made on these.
TEST_MATCHES = ("128057", "132831")  # M7, M9: scored once, after every choice is frozen.

# A second dataset, the DFL open Bundesliga matches (see scripts/prepare_dfl.py): train on five
# matches and choose on two. J03WMX and J03WN1 are first division, the rest second division.
DFL_TRAIN_MATCHES = ("dfl/J03WMX", "dfl/J03WOH", "dfl/J03WOY", "dfl/J03WPY", "dfl/J03WQQ")
DFL_VAL_MATCHES = ("dfl/J03WN1", "dfl/J03WR9")
# The same matches with every position rounded to SoccerTrack's 1.05 m by 0.68 m grid.
DFL_GRID_TRAIN_MATCHES = tuple(m.replace("dfl/", "dflgrid/") for m in DFL_TRAIN_MATCHES)
DFL_GRID_VAL_MATCHES = tuple(m.replace("dfl/", "dflgrid/") for m in DFL_VAL_MATCHES)

PROCESSED_DIR = Path("data/processed")


def read_tracks(path: Path) -> dict[str, np.ndarray]:
    """Stream one half's tracking JSON, which is too large to load at once.

    Returns positions (frames, tracks, 2) in metres, NaN where a player has no record, plus
    each track's team id and goalkeeper flag.
    """
    with path.open("rb") as file:
        n_frames = next(ijson.items(file, "info.seq_length"))

    positions, teams, goalkeepers = {}, {}, {}
    with path.open("rb") as file:
        for record in ijson.items(file, "annotations.item", use_float=True):
            if record["supercategory"] != "object":
                continue
            track = record["track_id"]
            if track not in positions:
                positions[track] = np.full((n_frames, 2), np.nan, dtype=np.float32)
                teams[track] = TEAM_IDS[record["attributes"]["team"]]
                goalkeepers[track] = record["attributes"]["role"] == "goalkeeper"
            frame = int(record["image_id"][-6:]) - 1  # the last 6 digits are the frame number
            point = record["bbox_pitch"]
            positions[track][frame] = point["x_bottom_middle"], point["y_bottom_middle"]

    tracks = sorted(positions)
    return {
        "positions": np.stack([positions[track] for track in tracks], axis=1),
        "team": np.array([teams[track] for track in tracks], dtype=np.int8),
        "goalkeeper": np.array([goalkeepers[track] for track in tracks], dtype=bool),
    }


def read_ball(path: Path) -> np.ndarray:
    """Load one half's ball track as (frames, 2) in metres, NaN where it has no value."""
    ball = np.load(path, allow_pickle=False)
    if ball["y_flipped"]:
        raise ValueError(f"{path}: y_flipped is set and its meaning is undocumented")
    return np.stack([ball["x"], ball["y"]], axis=1)


def read_event_frames(path: Path, half: str) -> np.ndarray:
    """Return the sorted, unique frames of one half's ball events."""
    half_number = half[0]  # "1st" -> "1", matching gameTime values like "1 - 0:03"
    actions = json.loads(path.read_text())["actions"]
    frames = [action["frame"] for action in actions if action["gameTime"][0] == half_number]
    return np.unique(frames) - 1


def read_half(raw_dir: Path, match_id: str, half: str) -> dict[str, np.ndarray]:
    """Read one half's players, ball, and event frames."""
    tracks = read_tracks(raw_dir / "gsr" / match_id / f"{match_id}_{half}.json")
    ball = read_ball(raw_dir / "ball" / f"{match_id}_{half}_ball.npz")
    events = read_event_frames(raw_dir / "bas" / match_id / f"{match_id}_12_class_events.json", half)
    if len(ball) != len(tracks["positions"]):
        raise ValueError(f"{match_id} {half}: ball and tracking have different frame counts")
    return {**tracks, "ball": ball, "event_frames": events}


def window_starts(n_frames: int, stride: int = FPS) -> np.ndarray:
    """Return the first frame of each window: one window per second, or one every stride frames."""
    return np.arange(0, n_frames - WINDOW_FRAMES + 1, stride)


def sample(array: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Take the given frames of a per-frame array, with NaN for frames outside the half."""
    inside = (frames >= 0) & (frames < len(array))
    out = np.full((len(frames), *array.shape[1:]), np.nan, dtype=array.dtype)
    out[inside] = array[frames[inside]]
    return out


def cut_window(
    half: dict[str, np.ndarray], start: int, hold_ball: bool, n_future: int = N_FUTURE,
    n_observed: int = N_OBSERVED, history_every: int = SAMPLE_EVERY,
    future_every: int = SAMPLE_EVERY,
) -> dict | None:
    """Cut one window at 5 Hz, or return None if it has no usable players or ball.

    Players are those with a position at the last observed frame. Their positions are NaN at
    any other frame where they have no record. The model forecasts N_FUTURE samples; a longer
    n_future is for scoring chained forecasts and for models trained to forecast further.

    "Now" is always the last frame of the standard 2 s of history after start, whatever
    n_observed and n_future are. A longer or shorter history ends at the same "now", and a
    window is kept or dropped by the standard window's rule, so every setting sees exactly
    the same windows and players. Frames before the half starts or after it ends are NaN.

    history_every is the number of frames between the players' history samples: 5 for the
    usual 5 Hz, 1 for every recorded frame. The ball and the future stay at 5 Hz. With
    future_every=1 the window also holds every frame of the future, "future_fine", as extra
    targets to train on; forecasts are still scored on the 5 Hz future.

    The released ball track moves in straight lines toward the next event, so its positions
    after the latest event depend on the future. With hold_ball, the ball stays where it was
    at the latest event instead. A window is kept only if both ball versions are usable, so
    both versions see exactly the same windows.

    The window also says where it is, so that labelled events can be lined up with it: "frame"
    is "now" and "tracks" are its players' columns in the half's arrays. "ball_future" is the
    released ball at the forecast steps, whatever hold_ball is. It is a target, never an input.
    """
    now = start + SAMPLE_EVERY * (N_OBSERVED - 1)
    standard = now - SAMPLE_EVERY * np.arange(N_OBSERVED - 1, -1, -1)
    observed = now - history_every * np.arange(n_observed - 1, -1, -1)
    ball_frames = now - SAMPLE_EVERY * np.arange((now - observed[0]) // SAMPLE_EVERY, -1, -1)
    future = now + SAMPLE_EVERY * np.arange(1, n_future + 1)

    present = np.isfinite(half["positions"][now, :, 0])
    if not present.any():
        return None

    earlier_events = half["event_frames"][half["event_frames"] <= now]
    if len(earlier_events) == 0:
        return None  # no event yet, so there is nowhere to hold the ball
    latest_event = earlier_events[-1]
    held_frames = np.minimum(standard, latest_event)
    if not np.isfinite(half["ball"][np.concatenate([standard, held_frames])]).all():
        return None
    ball = sample(half["ball"],
                  np.minimum(ball_frames, latest_event) if hold_ball else ball_frames)
    unseen = ~np.isfinite(ball).all(axis=1)
    if unseen.any():  # a longer history can reach back before the ball's first record
        ball[unseen] = ball[np.flatnonzero(~unseen)[0]]

    frames = np.concatenate([observed, future])
    tracks = sample(half["positions"], frames)[:, present].swapaxes(0, 1)  # (players, frames, 2)
    window = {
        "history": tracks[:, :n_observed],
        "future": tracks[:, n_observed:],
        "team": half["team"][present],
        "goalkeeper": half["goalkeeper"][present],
        "ball": ball,  # (ball samples, 2)
        "frame": int(now),  # the frame of "now", to line the window up with labelled events
        "ball_future": sample(half["ball"], future),  # the released ball, a target only
        "tracks": np.flatnonzero(present),  # each player's column in the half's arrays
    }
    if future_every != SAMPLE_EVERY:
        fine = now + future_every * np.arange(1, n_future * SAMPLE_EVERY // future_every + 1)
        window["future_fine"] = sample(half["positions"], fine)[:, present].swapaxes(0, 1)
    return window


def load_half(match_id: str, half_name: str) -> dict[str, np.ndarray]:
    """Load one processed half."""
    with np.load(PROCESSED_DIR / f"{match_id}_{half_name}.npz", allow_pickle=False) as arrays:
        return dict(arrays)


def load_windows(
    match_id: str, hold_ball: bool, n_observed: int = N_OBSERVED, n_future: int = N_FUTURE,
    stride: int = FPS, history_every: int = SAMPLE_EVERY, future_every: int = SAMPLE_EVERY,
) -> list[dict]:
    """Cut every usable window from both halves of one match."""
    windows = []
    for half_name in ("1st", "2nd"):
        half = load_half(match_id, half_name)
        for start in window_starts(len(half["positions"]), stride):
            window = cut_window(half, start, hold_ball, n_future, n_observed, history_every,
                                future_every)
            if window is not None:
                windows.append(window)
    return windows
