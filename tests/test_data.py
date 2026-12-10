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


def test_denser_windows_start_more_often():
    """A stride below one second gives more, overlapping windows for training."""
    assert window_starts(WINDOW_FRAMES + 50, stride=10).tolist() == [0, 10, 20, 30, 40, 50]


def test_cut_window_keeps_now_for_any_history_and_future():
    """A longer or shorter history ends at the same "now", and a longer future starts after it."""
    longer = cut_window(fake_half(), start=50, hold_ball=False, n_future=15, n_observed=15)
    assert longer["history"][0, :, 0].tolist() == list(range(25, 100, 5))
    assert longer["future"][0, :, 0].tolist() == list(range(100, 175, 5))
    assert longer["ball"][:, 0].tolist() == list(range(25, 100, 5))
    shorter = cut_window(fake_half(), start=50, hold_ball=False, n_observed=2)
    assert shorter["history"][0, :, 0].tolist() == [90, 95]
    assert shorter["future"][0, 0, 0] == 100


def test_longer_history_is_missing_before_the_half_starts():
    """Before the half began, players have no position and the ball is where it is first seen."""
    window = cut_window(fake_half(), start=0, hold_ball=False, n_observed=12)
    assert np.isnan(window["history"][0, :2]).all()
    assert window["history"][0, 2:, 0].tolist() == list(range(0, 50, 5))
    assert window["ball"][:, 0].tolist() == [0, 0, *range(0, 50, 5)]


def test_longer_future_is_missing_after_the_half_ends():
    """Steps past the end of the half are NaN, so they are left out of the error."""
    window = cut_window(fake_half(), start=100, hold_ball=False, n_future=12)
    assert window["future"][0, :10, 0].tolist() == list(range(150, 200, 5))
    assert np.isnan(window["future"][0, 10:]).all()


def test_a_window_is_kept_or_dropped_whatever_its_history_and_future():
    """The standard window's rule decides, so every setting scores the same windows."""
    half = fake_half()
    half["ball"][10] = np.nan  # read only by a history longer than the standard one
    assert cut_window(half, start=20, hold_ball=False, n_observed=14) is not None
    half["ball"][20] = np.nan  # read by the standard window
    assert cut_window(half, start=20, hold_ball=False, n_observed=2) is None


def test_history_can_hold_every_frame():
    """With history_every=1 the players' history is every frame; ball and future stay at 5 Hz."""
    window = cut_window(fake_half(), start=0, hold_ball=False, n_observed=46, history_every=1)
    assert window["history"][0, :, 0].tolist() == list(range(46))
    assert window["ball"][:, 0].tolist() == list(range(0, 50, 5))
    assert window["future"][0, :2, 0].tolist() == [50, 55]


def test_window_can_hold_every_future_frame():
    """With future_every=1 the window also holds every frame of the future, for training."""
    window = cut_window(fake_half(), start=0, hold_ball=False, future_every=1)
    assert window["future_fine"][0, :, 0].tolist() == list(range(46, 96))
    assert window["future"][0, :, 0].tolist() == list(range(50, 100, 5))
    assert "future_fine" not in cut_window(fake_half(), start=0, hold_ball=False)


@pytest.mark.parametrize("settings", [
    {}, {"n_observed": 46, "history_every": 1}, {"n_observed": 14, "n_future": 12},
    {"future_every": 1},
])
def test_nothing_after_now_reaches_the_model_inputs(settings):
    """Changing every position after the last observed frame changes only the targets."""
    half, later = fake_half(), fake_half()
    later["positions"][96:] += 1000.0  # the window at 50 observes up to frame 95
    later["ball"][96:] += 1000.0
    for hold_ball in (True, False):
        real = cut_window(half, start=50, hold_ball=hold_ball, **settings)
        changed = cut_window(later, start=50, hold_ball=hold_ball, **settings)
        np.testing.assert_array_equal(real["history"], changed["history"])
        np.testing.assert_array_equal(real["ball"], changed["ball"])
        assert not np.array_equal(real["future"], changed["future"])
