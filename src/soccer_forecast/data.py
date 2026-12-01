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


def window_starts(n_frames: int) -> np.ndarray:
    """Return the first frame of each window, one window per second."""
    return np.arange(0, n_frames - WINDOW_FRAMES + 1, FPS)


def cut_window(
    half: dict[str, np.ndarray], start: int, hold_ball: bool, n_future: int = N_FUTURE
) -> dict | None:
    """Cut one window at 5 Hz, or return None if it has no usable players or ball.

    Players are those with a position at the last observed frame. Their positions are NaN at
    any other frame where they have no record. The model forecasts N_FUTURE samples; a longer
    n_future is for scoring chained forecasts.

    The released ball track moves in straight lines toward the next event, so its positions
    after the latest event depend on the future. With hold_ball, the ball stays where it was
    at the latest event instead. A window is kept only if both ball versions are usable, so
    both versions see exactly the same windows.
    """
    frames = start + SAMPLE_EVERY * np.arange(N_OBSERVED + n_future)
    observed = frames[:N_OBSERVED]
    now = observed[-1]

    present = np.isfinite(half["positions"][now, :, 0])
    if not present.any():
        return None

    earlier_events = half["event_frames"][half["event_frames"] <= now]
    if len(earlier_events) == 0:
        return None  # no event yet, so there is nowhere to hold the ball
    held_frames = np.minimum(observed, earlier_events[-1])
    if not np.isfinite(half["ball"][np.concatenate([observed, held_frames])]).all():
        return None
    ball = half["ball"][held_frames if hold_ball else observed]

    tracks = half["positions"][frames][:, present].swapaxes(0, 1)  # (players, 20, 2)
    return {
        "history": tracks[:, :N_OBSERVED],
        "future": tracks[:, N_OBSERVED:],
        "team": half["team"][present],
        "goalkeeper": half["goalkeeper"][present],
        "ball": ball,  # (10, 2)
    }


def load_half(match_id: str, half_name: str) -> dict[str, np.ndarray]:
    """Load one processed half."""
    with np.load(PROCESSED_DIR / f"{match_id}_{half_name}.npz", allow_pickle=False) as arrays:
        return dict(arrays)


def load_windows(match_id: str, hold_ball: bool) -> list[dict]:
    """Cut every usable window from both halves of one match."""
    windows = []
    for half_name in ("1st", "2nd"):
        half = load_half(match_id, half_name)
        for start in window_starts(len(half["positions"])):
            window = cut_window(half, start, hold_ball)
            if window is not None:
                windows.append(window)
    return windows
