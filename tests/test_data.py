"""Tests for reading SoccerTrack v2 files and cutting windows."""

import json

import numpy as np
import pytest

from soccer_forecast.data import (
    TEST_MATCHES,
    TRAIN_MATCHES,
    VAL_MATCHES,
    WINDOW_FRAMES,
    cut_window,
    read_ball,
    read_event_frames,
    read_tracks,
    window_starts,
)


def test_splits_share_no_match():
    """No match is in more than one of train, validation, and test."""
    splits = [set(TRAIN_MATCHES), set(VAL_MATCHES), set(TEST_MATCHES)]
    assert sum(len(s) for s in splits) == len(set.union(*splits)) == 10


def player(image_id: str, track: int, x: float, y: float, team: str, role: str = "player") -> dict:
    """Build one tracking record in the dataset's format."""
    return {
        "image_id": image_id,
        "track_id": track,
        "supercategory": "object",
        "attributes": {"team": team, "role": role},
        "bbox_pitch": {"x_bottom_middle": x, "y_bottom_middle": y},
    }


def fake_half() -> dict[str, np.ndarray]:
    """Build a 3-player half where every coordinate equals its frame number."""
    frames = np.arange(200, dtype=np.float32)
    return {
        "positions": np.tile(frames[:, None, None], (1, 3, 2)),
        "team": np.array([0, 0, 1], dtype=np.int8),
        "goalkeeper": np.array([True, False, False]),
        "ball": np.tile(frames[:, None], (1, 2)),
        "event_frames": np.array([10, 40]),
    }


def test_read_tracks_places_players_by_frame(tmp_path):
    """Records land at the right frame, and missing frames stay NaN."""
    records = [
        {"supercategory": "pitch", "image_id": "3901000001"},
        player("3901000001", 2, 1.0, 2.0, "right"),
        player("3901000002", 2, 3.0, 4.0, "right"),
        player("3901000002", 1, 5.0, 6.0, "left", role="goalkeeper"),
    ]
    path = tmp_path / "half.json"
    path.write_text(json.dumps({"info": {"seq_length": 2}, "annotations": records}))

    tracks = read_tracks(path)

    assert tracks["positions"].shape == (2, 2, 2)
    assert np.isnan(tracks["positions"][0, 0]).all()  # track 1 has no record in frame 1
    assert tracks["positions"][1, 0].tolist() == [5.0, 6.0]
    assert tracks["positions"][0, 1].tolist() == [1.0, 2.0]
    assert tracks["team"].tolist() == [0, 1]
    assert tracks["goalkeeper"].tolist() == [True, False]


def test_read_ball_rejects_undocumented_flag(tmp_path):
    """A half with y_flipped set fails instead of silently loading."""
    path = tmp_path / "ball.npz"
    np.savez(path, x=np.zeros(3), y=np.zeros(3), y_flipped=np.array(True))
    with pytest.raises(ValueError, match="y_flipped"):
        read_ball(path)


def test_read_event_frames_selects_half_and_starts_at_zero(tmp_path):
    """Only the requested half is kept, frames become 0-based, and duplicates are dropped."""
    actions = [
        {"gameTime": "1 - 0:01", "frame": 32},
        {"gameTime": "1 - 0:01", "frame": 32},
        {"gameTime": "2 - 0:03", "frame": 86},
    ]
    path = tmp_path / "events.json"
    path.write_text(json.dumps({"actions": actions}))
    assert read_event_frames(path, "1st").tolist() == [31]
    assert read_event_frames(path, "2nd").tolist() == [85]


def test_window_starts_fit_inside_the_half():
    """Windows start once per second and the last one ends on the last frame."""
    starts = window_starts(WINDOW_FRAMES + 50)
    assert starts.tolist() == [0, 25, 50]
    assert window_starts(WINDOW_FRAMES).tolist() == [0]
    assert window_starts(WINDOW_FRAMES - 1).tolist() == []


def test_cut_window_samples_at_5_hz():
    """History and future are 5 frames apart and continue from each other."""
    window = cut_window(fake_half(), start=0, hold_ball=False)
    assert window["history"].shape == (3, 10, 2)
    assert window["history"][0, :, 0].tolist() == [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
    assert window["future"][0, :, 0].tolist() == [50, 55, 60, 65, 70, 75, 80, 85, 90, 95]


def test_cut_window_holds_ball_at_latest_event():
    """With hold_ball, no ball position after the latest event reaches the model."""
    held = cut_window(fake_half(), start=20, hold_ball=True)
    # The observed frames are 20 to 65 and the latest event is at frame 40.
    assert held["ball"][:, 0].tolist() == [20, 25, 30, 35, 40, 40, 40, 40, 40, 40]
    released = cut_window(fake_half(), start=20, hold_ball=False)
    assert released["ball"][-1, 0] == 65


def test_cut_window_keeps_only_players_present_now():
    """A player missing at the last observed frame is dropped; earlier gaps stay NaN."""
    half = fake_half()
    half["positions"][45, 0] = np.nan  # gone at the last observed frame
    half["positions"][0, 1] = np.nan  # missing earlier only
    window = cut_window(half, start=0, hold_ball=False)
    assert window["history"].shape[0] == 2
    assert np.isnan(window["history"][0, 0]).all()
    assert window["team"].tolist() == [0, 1]


def test_cut_window_skips_unusable_windows():
    """No players now, no earlier event to hold at, or a missing ball all return None."""
    no_players = fake_half()
    no_players["positions"][45] = np.nan
    assert cut_window(no_players, start=0, hold_ball=False) is None

    no_event_yet = fake_half()
    no_event_yet["event_frames"] = np.array([100])
    assert cut_window(no_event_yet, start=0, hold_ball=True) is None
    assert cut_window(no_event_yet, start=0, hold_ball=False) is None

    no_ball = fake_half()
    no_ball["ball"][45] = np.nan
    assert cut_window(no_ball, start=0, hold_ball=False) is None


def test_both_ball_versions_keep_the_same_windows():
    """A ball gap that only one version would read still skips the window for both."""
    half = fake_half()
    half["ball"][65] = np.nan  # in the window at 20, only the released ball reads frame 65
    assert cut_window(half, start=20, hold_ball=True) is None
    assert cut_window(half, start=20, hold_ball=False) is None
