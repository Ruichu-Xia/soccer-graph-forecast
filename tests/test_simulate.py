"""Tests for rolling a moment forward on the model's own output."""

import numpy as np
import torch

from soccer_forecast.actions import NO_EVENT, PASS
from soccer_forecast.simulate import (
    GRID,
    follow,
    on_grid,
    run_to,
    simulate,
    stand_still,
    walk,
    without,
)

STEPS = 10


class EveryoneRunsRight:
    """Stands in for a trained model: every player moves 1 m along x in each 0.2 s step."""

    n_future, fine = STEPS, 1

    def __init__(self) -> None:
        """Remember what the model is shown at every look."""
        self.shown = []

    def encode(self, batch) -> torch.Tensor:
        """Keep the positions and the ball this look was given; the states carry nothing."""
        self.shown.append({"now": batch.now.clone(), "ball": batch.ball[0].clone(),
                           "age": float(batch.age), "last": batch.last_actor.clone()})
        return torch.zeros(batch.num_nodes, 4)

    def read_paths(self, h, batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one path per player, 1 m further along x at each step."""
        steps = torch.arange(1.0, STEPS + 1)
        path = torch.stack([steps, torch.zeros(STEPS)], dim=-1)
        return path.expand(len(h), 1, STEPS, 2), torch.zeros(len(h), 1)


class PlayerOnePassesOnce(torch.nn.Module):
    """Stands in for trained heads: one player passes in the third step, then nobody acts."""

    def __init__(self, player: int = 1) -> None:
        """Choose the player who passes: player 1 unless told otherwise."""
        super().__init__()
        self.player = player

    def forward(self, h, batch) -> dict:
        """Point at the player until somebody has touched the ball, then at nobody."""
        touched = bool(batch.last_actor.any())
        who = torch.full((len(h),), -9.0)
        who[self.player] = -9.0 if touched else 9.0
        when = torch.full((len(h), STEPS), -9.0)
        when[:, 2] = 9.0
        what = torch.full((len(h), 5), -9.0)
        what[:, PASS] = 9.0
        return {"who": who, "nobody": torch.tensor([9.0 if touched else -9.0]), "what": what,
                "when": when}


class NobodyKnows(PlayerOnePassesOnce):
    """Stands in for heads with no opinion: every player, step and action is as likely."""

    def forward(self, h, batch) -> dict:
        """Give every option the same score."""
        return {"who": torch.zeros(len(h)), "nobody": torch.zeros(1),
                "what": torch.zeros(len(h), 5), "when": torch.zeros(len(h), STEPS)}


def standing_window() -> dict:
    """Build a window of three players who have stood still for 2 s, on grid points."""
    spots = np.array([[0.0, 0.0], [10.5, 0.0], [21.0, 6.8]], dtype=np.float32)
    return {"history": np.repeat(spots[:, None], 46, axis=1), "team": np.array([0, 0, 1]),
            "goalkeeper": np.zeros(3, dtype=bool), "ball": np.zeros((10, 2), dtype=np.float32)}


def no_touch(age: float = 2.0) -> dict:
    """Describe a moment whose latest event was made by none of the players, `age` s ago."""
    return {"last_actor": np.zeros(3, dtype=bool), "last_kind": NO_EVENT, "age": age}


def test_on_grid_rounds_to_the_cells_of_the_recording():
    """Positions land on whole multiples of 1.05 m along the pitch and 0.68 m across it."""
    np.testing.assert_allclose(on_grid(np.array([[0.5, 0.3], [0.6, 0.35], [-1.6, 1.0]])),
                               [[0.0, 0.0], [1.05, 0.68], [-2.1, 0.68]], rtol=1e-6)


def test_walk_fills_in_every_frame_between_the_steps():
    """Five frames are added per 0.2 s step, in a straight line to that step's position."""
    start = np.array([[[1.0, 2.0]]])
    path = walk(start, np.array([[[1.0, 0.0], [1.0, 5.0]]]))
    assert path.shape == (1, 11, 2)
    np.testing.assert_allclose(path[0, :6, 0], [1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
    np.testing.assert_allclose(path[0, 5:, 1], [2.0, 3.0, 4.0, 5.0, 6.0, 7.0])


def test_a_simulation_moves_the_players_and_gives_the_ball_to_whoever_acts():
    """Players follow their forecasts; at the action the ball is at that player and stays."""
    model, heads = EveryoneRunsRight(), PlayerOnePassesOnce()
    run = simulate(model, heads, standing_window(), no_touch(), None, seconds=2.0)

    assert run["positions"].shape == (3, 46 + 50, 2)
    np.testing.assert_allclose(run["positions"][:, -1, 0], [10.0, 20.5, 31.0])  # 1 m a step
    np.testing.assert_allclose(run["positions"][:, 45 + 5, 0], [1.0, 11.5, 22.0])
    assert run["events"] == [(60, 1, PASS)]  # the third step after frame 45
    # Each look is kept: who was expected to act, how surely, when, and what.
    assert [look[:2] + look[3:] for look in run["looks"]] == [
        (45, 1, 60, PASS), (60, None, None, None), (85, None, None, None)]
    assert run["looks"][0][2] > 0.99 and run["put_off"] == 0
    # It looks at the start, again right after the pass, and again a second later.
    assert [round(float(look["now"][0, 0]), 2) for look in model.shown] == [0.0, 3.15, 8.4]
    assert [look["last"].tolist() for look in model.shown] == [
        [False] * 3, [False, True, False], [False, True, False]]
    assert [look["age"] for look in model.shown] == [2.0, 0.0, 1.0]

    taken = on_grid(np.array([13.5, 0.0]))  # where player 1 is at the pass, on the grid
    assert run["ball"].shape == (20, 2)
    np.testing.assert_allclose(run["ball"][12:], np.tile(taken, (8, 1)), atol=1e-6)
    # Before the pass the model was shown a ball that had not moved; looking back afterwards,
    # it ran in a straight line from where it was last touched, 5 frames before the window.
    assert model.shown[0]["ball"].abs().sum() == 0
    np.testing.assert_allclose(run["ball"][5], on_grid(taken * (25 + 5) / 65), atol=1e-6)


def test_the_model_is_only_ever_shown_positions_on_the_grid():
    """Simulated positions are rounded before each look, as recorded positions are."""
    model = EveryoneRunsRight()
    window = standing_window()
    simulate(model, PlayerOnePassesOnce(), window, no_touch(), None, seconds=2.0)
    for look in model.shown:
        cells = look["now"].double() / torch.tensor(GRID)
        assert torch.allclose(cells, cells.round(), atol=1e-4)
        ball = look["ball"].double() / torch.tensor(GRID)
        assert torch.allclose(ball, ball.round(), atol=1e-4)
    assert (window["history"][:, -1, 0] == [0.0, 10.5, 21.0]).all()  # the window is not changed


def test_drawn_simulations_differ_and_repeat_with_the_same_seed():
    """With a generator, who acts, when and what are drawn, so runs vary but can be repeated."""
    def run(seed: int) -> list:
        """Simulate 6 s with drawn actions and return the actions."""
        generator = torch.Generator().manual_seed(seed)
        return simulate(EveryoneRunsRight(), NobodyKnows(), standing_window(), no_touch(), None,
                        seconds=6.0, generator=generator)["events"]

    assert run(0) == run(0)
    assert len({str(run(seed)) for seed in range(8)}) > 1
    # Without a generator the most likely option is taken: here always the first of everything,
    # so the first player passes in every step.
    likely = simulate(EveryoneRunsRight(), NobodyKnows(), standing_window(), no_touch(), None,
                      seconds=2.0)["events"]
    assert likely == [(50 + 5 * step, 0, PASS) for step in range(10)]


def test_following_reads_the_real_ball_at_every_look():
    """follow moves the players by their forecasts but takes the ball from the recording."""
    frames = np.arange(400, dtype=np.float32)
    half = {"positions": np.zeros((400, 3, 2), dtype=np.float32),
            "team": np.array([0, 0, 1], dtype=np.int8), "goalkeeper": np.zeros(3, dtype=bool),
            "ball": np.stack([frames * 1.05, np.zeros(400, dtype=np.float32)], axis=1),
            "event_frames": np.array([10, 60])}
    events = {"frame": np.array([10, 60]), "kind": np.array([PASS, PASS]),
              "track": np.array([0, 2]), "stops": np.array([False, False])}
    window = {**standing_window(), "tracks": np.arange(3)}
    model = EveryoneRunsRight()
    run = follow(model, PlayerOnePassesOnce(), half, events, 0, window, None, seconds=2.0)

    assert run["positions"].shape == (3, 46 + 50, 2)
    np.testing.assert_allclose(run["positions"][0, -1], [10.0, 0.0])
    # The first look is at frame 45 (ball held since the event at 10), the second at frame 70
    # (held since the event at 60, made by the third player 0.4 s earlier).
    assert [round(float(look["ball"][-1, 0]), 2) for look in model.shown] == [10.5, 63.0]
    assert model.shown[1]["last"].tolist() == [False, False, True]
    assert round(model.shown[1]["age"], 2) == 0.4

    half["ball"][65:] = np.nan  # no usable ball at the second look
    assert follow(EveryoneRunsRight(), PlayerOnePassesOnce(), half, events, 0, window, None,
                  seconds=2.0) is None


def test_the_ball_cannot_get_to_a_player_faster_than_its_speed_limit():
    """An action is put off until the ball could have reached the player."""
    heads, just_touched = PlayerOnePassesOnce(player=2), no_touch(age=0.0)
    # Player 2 is 22 m from the ball and is expected to pass after 0.6 s: at 23 m/s the ball
    # needs more than a second to get there, so the first two tries are put off.
    run = simulate(EveryoneRunsRight(), heads, standing_window(), just_touched, None, seconds=2.4)
    assert run["events"] == [(90, 2, PASS)] and run["put_off"] == 2
    free = simulate(EveryoneRunsRight(), heads, standing_window(), just_touched, None,
                    seconds=2.4, ball_speed=None)
    assert free["events"] == [(60, 2, PASS)] and free["put_off"] == 0


def test_a_script_moves_a_player_whatever_the_model_says():
    """A scripted player follows the script, is shown there to the model, then moves on."""
    window, model = standing_window(), EveryoneRunsRight()
    still = stand_still(window, 0, seconds=2.0)
    assert still[0].shape == (50, 2)
    run = simulate(model, PlayerOnePassesOnce(), window, no_touch(), None, seconds=2.0,
                   script=still)
    assert (run["positions"][0] == 0).all()  # player 0 never moves
    np.testing.assert_allclose(run["positions"][1, -1], [20.5, 0.0])  # the others still do
    assert [float(look["now"][0, 0]) for look in model.shown] == [0.0, 0.0, 0.0]

    run_path = run_to(window, 1, target=(10.5, 6.0), speed=5.0, seconds=2.0)[1]
    np.testing.assert_allclose(run_path[4], [10.5, 1.0])  # 5 m/s is 1 m every 5 frames
    np.testing.assert_allclose(run_path[-1], [10.5, 6.0])  # there after 1.2 s, and stays

    short = simulate(EveryoneRunsRight(), PlayerOnePassesOnce(), window, no_touch(), None,
                     seconds=2.0, script={0: still[0][:10]})
    assert (short["positions"][0, :56] == 0).all()  # held for 10 frames
    # After the script the player moves on from where it left them, 1 m a step as forecast.
    np.testing.assert_allclose(short["positions"][0, [56, 60, 95], 0], [0.2, 1.0, 8.0])


def test_a_moment_can_be_played_without_one_of_its_players():
    """Taking a player off the pitch leaves a smaller moment that simulates as usual."""
    touch = {**no_touch(), "last_actor": np.array([False, True, False])}
    window, known = without({**standing_window(), "tracks": np.arange(3)}, touch, 1)
    assert window["history"].shape == (2, 46, 2) and window["tracks"].tolist() == [0, 2]
    assert window["team"].tolist() == [0, 1] and known["last_actor"].tolist() == [False, False]
    run = simulate(EveryoneRunsRight(), PlayerOnePassesOnce(), window, known, None, seconds=1.0)
    assert run["positions"].shape == (2, 46 + 25, 2)
    assert run["events"] == [(60, 1, PASS)]  # the heads' "player 1" is now the third player
