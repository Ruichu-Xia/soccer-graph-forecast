"""Tests for graph building, baselines, scoring, the model, and the what-if analysis."""

import math

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from soccer_forecast.data import cut_window
from soccer_forecast.graphs import mirror, nearest_neighbor_edges, swap_ends, to_graph
from soccer_forecast.metrics import path_stats, score, score_matches, summarize
from soccer_forecast.model import (
    DISTANCE_SCALE,
    FIT_DAMPING,
    LIBRARY_LAYERS,
    Forecaster,
    attention_weights,
    fitted_line,
    fitted_velocity,
    keep_moving,
    path_loss,
    recent_velocity,
)
from soccer_forecast.rollout import roll_out
from soccer_forecast.what_if import groups_to_move, influence, moved


def window() -> dict[str, np.ndarray]:
    """Build a 4-player window where player p runs 1 m per step along x from x = 10 p."""
    steps = np.arange(20, dtype=np.float32)
    x = 10 * np.arange(4, dtype=np.float32)[:, None] + steps[None]
    positions = np.stack([x, np.zeros_like(x)], axis=-1)
    return {
        "history": positions[:, :10],
        "future": positions[:, 10:],
        "team": np.zeros(4, dtype=np.int8),
        "goalkeeper": np.zeros(4, dtype=bool),
        "ball": np.zeros((10, 2), dtype=np.float32),
    }


def batch_of(data: dict[str, np.ndarray], k: int | None):
    """Batch two copies of a window so the model sees more than one graph."""
    return Batch.from_data_list([to_graph(data, k), to_graph(data, k)])


def moved_other_player(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return a copy of a window with player 3's history shifted."""
    moved = {name: array.copy() for name, array in data.items()}
    moved["history"][3] += 5.0
    return moved


def test_each_player_is_connected_to_its_nearest_players():
    """Each player gets edges from exactly its k nearest players, never from itself."""
    positions = torch.tensor([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [10.0, 0.0]])
    senders, receivers = nearest_neighbor_edges(positions, k=1)
    assert dict(zip(receivers.tolist(), senders.tolist())) == {0: 1, 1: 0, 2: 1, 3: 2}


def test_no_neighbors_gives_no_edges():
    """k=0 is the version where no player is connected to any other."""
    assert nearest_neighbor_edges(torch.zeros((4, 2)), k=0).shape == (2, 0)


@pytest.mark.parametrize("k", [None, 50])
def test_everyone_connects_each_player_to_all_others(k):
    """k=None, or a k above the number of other players, connects everyone."""
    senders, receivers = nearest_neighbor_edges(torch.rand(22, 2), k)
    assert (senders != receivers).all()
    assert receivers.bincount().tolist() == [21] * 22


def test_to_graph_measures_motion_from_now():
    """History and targets are displacements from the last observed position."""
    graph = to_graph(window(), k=2)
    assert graph.now[1].tolist() == [19.0, 0.0]
    assert graph.history[1, 0].tolist() == [-9.0, 0.0]
    assert graph.y[1, 0].tolist() == [1.0, 0.0]
    assert graph.y[1, -1].tolist() == [10.0, 0.0]
    assert graph.ball.shape == (1, 10, 2)


def test_to_graph_marks_missing_frames():
    """Missing positions become zeros and are flagged as absent."""
    data = window()
    data["history"][2, 3] = np.nan
    data["future"][2, 5] = np.nan
    graph = to_graph(data, k=2)
    assert not graph.history_present[2, 3] and graph.history_present[2, 4]
    assert graph.history[2, 3].tolist() == [0.0, 0.0]
    assert not graph.y_present[2, 5]


def test_mirror_flips_every_position_top_to_bottom():
    """Mirroring negates y and keeps x everywhere, so mirrored forecasts are mirrored too."""
    data = window()
    data["history"][..., 1] = 2.0 + np.arange(10, dtype=np.float32)  # players drift across
    data["future"][..., 1] = 12.0 + np.arange(10, dtype=np.float32)
    data["ball"][:, 1] = 5.0
    batch = batch_of(data, k=2)
    flipped = mirror(batch)
    flip = torch.tensor([1.0, -1.0])
    for name in ("now", "history", "y", "ball"):
        assert torch.equal(flipped[name], batch[name] * flip)
    assert torch.equal(flipped.edge_index, batch.edge_index)
    assert torch.allclose(fitted_line(flipped), fitted_line(batch) * flip)


def test_baselines_on_a_player_at_constant_speed():
    """Keep moving is exact at constant speed, and the fitted line is exact up to its damping."""
    batch = batch_of(window(), k=0)
    assert torch.allclose(keep_moving(batch), batch.y)
    assert torch.allclose(fitted_line(batch), FIT_DAMPING * batch.y)


def test_fitted_line_skips_missing_positions():
    """A missing sample does not change the fitted speed of a steady player."""
    data = window()
    data["history"][1, 7] = np.nan
    batch = batch_of(data, k=0)
    assert torch.allclose(fitted_line(batch)[1], FIT_DAMPING * batch.y[1])


def test_summarize_counts_only_recorded_frames():
    """Missing frames are excluded from ADE, and FDE uses only the last frame."""
    distances = torch.tensor([[1.0, 3.0], [100.0, 5.0]])
    present = torch.tensor([[True, True], [False, True]])
    assert summarize(distances, present) == pytest.approx({"ade": 3.0, "fde": 4.0})


def test_score_matches_reports_each_match_and_all():
    """A perfect forecast scores zero for each match and overall."""
    graphs = {"a": [to_graph(window(), k=0)], "b": [to_graph(window(), k=0)]}
    results = score_matches(lambda batch: batch.y, graphs, device="cpu")
    perfect = {"ade": 0.0, "fde": 0.0, "travel": 1.0}
    assert results == {name: perfect for name in ("a", "b", "all")}


def test_travel_measures_how_far_forecasts_go():
    """A forecast that goes half as far as the real path has travel 0.5."""
    batch = batch_of(window(), k=0)
    assert score(batch.y / 2, batch.y, batch.y_present)["travel"] == pytest.approx(0.5)


class FixedPaths:
    """Stand-in model that returns given paths and scores."""

    def __init__(self, paths: torch.Tensor, scores: torch.Tensor) -> None:
        """Keep the paths, (players, paths, 10, 2), and scores, (players, paths)."""
        self.paths, self.scores = paths, scores

    def forward_paths(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the stored paths and scores."""
        return self.paths, self.scores


def two_paths(batch, near: float, far: float) -> torch.Tensor:
    """Return two paths per player, offset along x from the real future by near and far."""
    offsets = torch.tensor([near, far])[None, :, None, None] * torch.tensor([1.0, 0.0])
    return (batch.y[:, None] + offsets).requires_grad_()


def test_path_loss_trains_only_the_closest_path_and_its_score():
    """The error comes from the closest path alone, and the scores learn to pick it."""
    batch = batch_of(window(), k=0)
    paths = two_paths(batch, near=1.0, far=5.0)
    scores = torch.zeros(len(batch.y), 2, requires_grad=True)
    loss = path_loss(FixedPaths(paths, scores), batch, "distance")
    assert loss.item() == pytest.approx(1.0 + math.log(2))  # 1 m error, plus even odds
    loss.backward()
    assert (paths.grad[:, 1] == 0).all() and (paths.grad[:, 0] != 0).any()
    assert (scores.grad[:, 0] < 0).all()  # descending the loss raises the closest path's score


def test_one_path_squared_loss_is_the_mean_squared_error():
    """With one path, the loss is the plain mean squared distance over recorded frames."""
    batch = batch_of(window(), k=2)
    model = Forecaster(16, 2)
    errors = (model(batch) - batch.y).pow(2).sum(dim=-1)[batch.y_present]
    assert path_loss(model, batch, "squared").item() == pytest.approx(errors.mean().item())


def test_forecast_is_the_most_likely_path():
    """A several-path model's forecast is the path with the highest score."""
    batch = batch_of(window(), k=2)
    model = Forecaster(16, 2, paths=3)
    paths, scores = model.forward_paths(batch)
    assert torch.equal(model(batch), paths[torch.arange(len(paths)), scores.argmax(dim=1)])


def test_path_stats_scores_the_closest_and_the_most_likely_path():
    """Best-of-paths error uses the closest path, whatever the scores say."""
    batch = batch_of(window(), k=0)
    paths = two_paths(batch, near=1.0, far=5.0).detach()
    scores = torch.tensor([0.0, 1.0]).expand(len(batch.y), 2)  # the far path looks likelier
    graphs = batch.to_data_list()
    stats = path_stats(FixedPaths(paths, scores), graphs, device="cpu")
    assert stats["min_ade"] == pytest.approx(1.0) and stats["min_fde"] == pytest.approx(1.0)
    assert stats["likely_is_closest"] == 0.0
    assert stats["path_usage"] == [1.0, 0.0]


def test_forecaster_output_shape():
    """The model returns 10 future (x, y) displacements for every player in the batch."""
    assert Forecaster(64, 2)(batch_of(window(), k=2)).shape == (8, 10, 2)


def test_no_edges_means_players_ignore_each_other():
    """With no edges, moving one player cannot change another player's forecast."""
    model = Forecaster(64, 2)
    before = model(batch_of(window(), k=0))
    after = model(batch_of(moved_other_player(window()), k=0))
    assert torch.allclose(before[0], after[0])


def test_everyone_edges_let_players_affect_each_other():
    """With every player connected, moving one player changes the others' forecasts."""
    model = Forecaster(64, 2)
    before = model(batch_of(window(), k=None))
    after = model(batch_of(moved_other_player(window()), k=None))
    assert not torch.allclose(before[0], after[0])


def test_what_if_without_edges_changes_only_the_movers_forecast():
    """With no edges, moving a player changes their own forecast and no one else's.

    "No change" allows for float rounding: on some machines the same player's forecast differs
    by about 1e-8 m between two batches.
    """
    groups = groups_to_move(window()["team"], "player")
    shift, follow = influence(Forecaster(16, 2), window(), k=0, move=1.0, groups=groups)
    others = ~torch.eye(4, dtype=torch.bool)
    assert (shift[others] < 1e-6).all() and (follow[others].abs() < 1e-6).all()
    assert (shift.diagonal() > 0).all()


def test_what_if_with_everyone_changes_every_forecast():
    """With every player connected, moving any player changes every other forecast."""
    groups = groups_to_move(window()["team"], "player")
    shift, _ = influence(Forecaster(16, 2), window(), k=None, move=1.0, groups=groups)
    assert (shift[~torch.eye(4, dtype=torch.bool)] > 0).all()


def test_team_groups_move_every_player_of_one_team_together():
    """Each team is one group, and moving a group shifts exactly its players' paths."""
    groups = groups_to_move(np.array([0, 1, 0, 1]), "team")
    assert [movers.tolist() for movers in groups] == [[0, 2], [1, 3]]
    data = window()
    shifted = moved(data, groups[0], np.array([2.0, -1.0], dtype=np.float32))
    assert (shifted["history"][[0, 2]] - data["history"][[0, 2]] == [2.0, -1.0]).all()
    assert (shifted["history"][[1, 3]] == data["history"][[1, 3]]).all()


def test_attention_with_equal_scores_is_the_mean():
    """Attention that scores every sender the same averages the messages, like the mean."""
    torch.manual_seed(0)
    attention = Forecaster(16, 2, attention=True)
    mean = Forecaster(16, 2)
    loaded = mean.load_state_dict(attention.state_dict(), strict=False)  # all but the scores
    assert not loaded.missing_keys
    batch = batch_of(window(), k=2)
    assert not torch.allclose(attention(batch), mean(batch))  # random scores: unequal weights
    for messages in attention.rounds:
        torch.nn.init.zeros_(messages.score_net[-1].weight)
    torch.testing.assert_close(attention(batch), mean(batch))


def test_attention_weights_split_each_players_attention_over_its_senders():
    """Each round's weights over one player's senders add to 1; equal scores give 1/k each."""
    torch.manual_seed(0)
    model = Forecaster(16, 2, attention=True)
    batch = batch_of(window(), k=2)
    weights = attention_weights(model, batch)
    assert len(weights) == 2  # one per round
    for w in weights:
        totals = torch.zeros(batch.num_nodes).index_add_(0, batch.edge_index[1], w)
        torch.testing.assert_close(totals, torch.ones(batch.num_nodes))
    for messages in model.rounds:
        torch.nn.init.zeros_(messages.score_net[-1].weight)
    for w in attention_weights(model, batch):
        torch.testing.assert_close(w, torch.full_like(w, 0.5))
    with pytest.raises(ValueError):
        attention_weights(Forecaster(16, 2), batch)  # a mean model has no attention


def test_players_read_the_ball():
    """Moving the ball changes the forecast even with no player edges."""
    moved = window()
    moved["ball"] = moved["ball"] + 10.0
    model = Forecaster(64, 2)
    assert not torch.allclose(model(batch_of(window(), k=0)), model(batch_of(moved, k=0)))


def steady_half() -> dict[str, np.ndarray]:
    """Build a 3-player half where every coordinate equals its frame number."""
    frames = np.arange(200, dtype=np.float32)
    return {
        "positions": np.tile(frames[:, None, None], (1, 3, 2)),
        "team": np.zeros(3, dtype=np.int8),
        "goalkeeper": np.zeros(3, dtype=bool),
        "ball": np.tile(frames[:, None], (1, 2)),
        "event_frames": np.array([0]),
    }


def test_roll_out_continues_each_forecast_from_the_last():
    """Chained keep-moving forecasts of steady players reproduce their real 6 s paths."""
    half = steady_half()
    chained = roll_out(keep_moving, half, start=0, hold_ball=True, k=0, chunks=3)
    actual = cut_window(half, 0, hold_ball=True, n_future=30)["future"]
    assert chained.shape == (3, 30, 2)
    np.testing.assert_allclose(chained, actual)


def test_forecaster_can_fit_one_batch():
    """A few training steps on one batch reduce the error."""
    torch.manual_seed(0)
    batch = batch_of(window(), k=2)
    model = Forecaster(64, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(50):
        loss = (model(batch) - batch.y).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] / 10


def test_swap_ends_flips_every_position_end_to_end_and_swaps_the_teams():
    """Swapping ends negates x, keeps y, and gives each player the other team's label."""
    data = window()
    data["team"] = np.array([0, 0, 1, 1], dtype=np.int8)
    data["ball"][:, 0] = 5.0
    batch = batch_of(data, k=2)
    flipped = swap_ends(batch)
    flip = torch.tensor([-1.0, 1.0])
    for name in ("now", "history", "y", "ball"):
        assert torch.equal(flipped[name], batch[name] * flip)
    assert flipped.team.tolist() == [1, 1, 0, 0, 1, 1, 0, 0]
    assert torch.equal(flipped.edge_index, batch.edge_index)
    assert torch.allclose(fitted_line(flipped), fitted_line(batch) * flip)


@pytest.mark.parametrize("layer", LIBRARY_LAYERS)
def test_library_layers_pass_messages_only_along_edges(layer):
    """Each PyG layer forecasts every player, and players affect each other only through edges."""
    model = Forecaster(64, 2, layer=layer, heads=4)
    assert model(batch_of(window(), k=2)).shape == (8, 10, 2)
    alone = model(batch_of(window(), k=0))
    assert torch.allclose(alone[0], model(batch_of(moved_other_player(window()), k=0))[0], atol=1e-6)
    connected = model(batch_of(window(), k=None))
    moved = model(batch_of(moved_other_player(window()), k=None))
    assert not torch.allclose(connected[0], moved[0], atol=1e-6)


def test_forecaster_can_forecast_other_lengths():
    """n_future sets how many steps come out, whatever the length of the history."""
    data = window()
    data["future"] = np.concatenate([data["future"], data["future"]], axis=1)  # 20 steps
    data["history"], data["ball"] = data["history"][:, -4:], data["ball"][-4:]
    batch = batch_of(data, k=2)
    assert Forecaster(32, 2, n_future=20)(batch).shape == (8, 20, 2)
    assert keep_moving(batch).shape == (8, 20, 2)


def test_a_single_sample_of_history_has_no_motion():
    """With only the current position, velocities are zero and the model still forecasts."""
    data = window()
    data["history"], data["ball"] = data["history"][:, -1:], data["ball"][-1:]
    batch = batch_of(data, k=2)
    assert (recent_velocity(batch) == 0).all()
    assert Forecaster(32, 2, attention=True)(batch).shape == (8, 10, 2)


def test_residual_line_adds_the_fitted_line_to_the_output():
    """The same weights forecast the fitted line plus what they forecast without it."""
    batch = batch_of(window(), k=2)
    torch.manual_seed(0)
    plain = Forecaster(32, 2)
    torch.manual_seed(0)
    residual = Forecaster(32, 2, residual="line")
    assert torch.allclose(residual(batch), plain(batch) + fitted_line(batch), atol=1e-5)


def test_decode_steps_sums_each_steps_movement():
    """With decode="steps" the outputs are movements per step, summed into positions."""
    batch = batch_of(window(), k=2)
    torch.manual_seed(0)
    positions = Forecaster(32, 2)
    torch.manual_seed(0)
    steps = Forecaster(32, 2, decode="steps")
    expected = (positions(batch) / DISTANCE_SCALE).cumsum(dim=1)
    assert torch.allclose(steps(batch), expected, atol=1e-5)


def test_every_frame_history_keeps_velocities_per_step():
    """A history of every frame gives the same metres-per-step velocities as the 5 Hz one."""
    data = window()
    frames = 0.2 * np.arange(46, dtype=np.float32)  # still 1 m per 0.2 s step along x
    data["history"] = np.stack([np.tile(frames, (4, 1)), np.zeros((4, 46), np.float32)], axis=-1)
    batch = batch_of(data, k=2)
    along_x = torch.tensor([1.0, 0.0]).expand(8, 2)
    assert torch.allclose(recent_velocity(batch, rate=5), along_x)
    assert torch.allclose(fitted_velocity(batch, rate=5), FIT_DAMPING * along_x, atol=1e-5)
    assert Forecaster(32, 2, rate=5)(batch).shape == (8, 10, 2)


def test_training_on_every_future_frame_still_forecasts_the_steps():
    """With fine=5 the loss reads every future frame, and the forecast is every fifth output."""
    data = window()
    frames = 10.0 + 0.2 * np.arange(1, 51, dtype=np.float32)  # 0.2 m per frame after x = 10
    data["future_fine"] = np.stack([np.tile(frames, (4, 1)), np.zeros((4, 50), np.float32)], axis=-1)
    batch = batch_of(data, k=2)
    assert batch.y_fine.shape == (8, 50, 2) and batch.y_fine_present.all()
    model = Forecaster(32, 2, fine=5)
    paths, _ = model.forward_paths(batch)
    assert paths.shape == (8, 1, 50, 2)
    assert torch.allclose(model(batch), paths[:, 0, 4::5], atol=1e-6)
    expected = (paths[:, 0] - batch.y_fine).norm(dim=-1).mean()
    assert path_loss(model, batch, "distance").item() == pytest.approx(expected.item(), rel=1e-5)
    assert torch.equal(mirror(batch).y_fine, batch.y_fine * torch.tensor([1.0, -1.0]))
