"""Tests for the action labels, the heads that read them, and their scores."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from soccer_forecast.actions import (
    ACTIONS,
    MAX_AGE,
    NO_EVENT,
    OTHER,
    PASS,
    RAW_LABELS,
    SHOT,
    TAKE,
    ActionHeads,
    BallHead,
    add_labels,
    ball_candidates,
    ball_loss,
    head_loss,
    label_half,
    label_window,
    predict_actions,
    predict_ball,
    score_actions,
    score_ball,
    usual_what,
    who_scores,
)
from soccer_forecast.data import cut_window
from soccer_forecast.graphs import mirror, swap_ends, to_graph
from soccer_forecast.model import Forecaster, load_trained, path_loss, paths_loss

SAVED_RUN = Path("results/followup/runs") / (
    "neighbors-all_ball-held_epochs-16_hidden-size-128_rounds-3_aggregation-attention_"
    "loss-distance_mirror-True_observed-46_history-every-1_stride-5_schedule-cosine_"
    "velocity-inputs-True_swap-ends-True_seed-0")


def half() -> dict[str, np.ndarray]:
    """Build a 3-player half where every coordinate equals its frame number."""
    frames = np.arange(200, dtype=np.float32)
    return {
        "positions": np.tile(frames[:, None, None], (1, 3, 2)),
        "team": np.array([0, 0, 1], dtype=np.int8),
        "goalkeeper": np.array([True, False, False]),
        "ball": np.tile(frames[:, None], (1, 2)),
        "event_frames": np.array([10, 40]),
    }


def events(frames, kinds, tracks) -> dict[str, np.ndarray]:
    """Build a half's labelled events; the ball going out is the only kind that stops play."""
    return {"frame": np.array(frames), "kind": np.array(kinds), "track": np.array(tracks),
            "stops": np.array(kinds) == OTHER}


def window_at_100(tracks=(0, 2, 5)) -> dict:
    """Build the parts of a window that labelling reads: "now" is frame 100, 10 future steps."""
    return {"frame": 100, "tracks": np.array(tracks),
            "future": np.zeros((len(tracks), 10, 2), dtype=np.float32)}


def labelled_graph(n_players: int, actor: int | None, what: int = PASS, when: int = 3,
                   last: int | None = 0, last_kind: int = TAKE):
    """Build a graph of players spaced 10 m apart, with a chosen action target."""
    steps = np.arange(20, dtype=np.float32)
    x = 10 * np.arange(n_players, dtype=np.float32)[:, None] + steps[None]
    positions = np.stack([x, np.zeros_like(x)], axis=-1)
    data = {"history": positions[:, :10], "future": positions[:, 10:],
            "team": (np.arange(n_players) % 2).astype(np.int8),
            "goalkeeper": np.zeros(n_players, dtype=bool),
            "ball": np.zeros((10, 2), dtype=np.float32)}
    players = np.arange(n_players)
    label = {"actor": players == actor, "what": what if actor is not None else -1,
             "when": when if actor is not None else -1, "labelled": True,
             "last_actor": players == last, "last_kind": last_kind, "age": 1.5,
             # The ball runs 2 m a step along y, from where the model last saw it.
             "ball_y": np.stack([np.zeros(10), 2.0 * np.arange(1, 11)], axis=-1),
             "ball_seen": np.ones(10, dtype=bool), "in_play": True}
    return add_labels(to_graph(data, None), label)


def test_cut_window_says_where_it_is():
    """A window knows its "now" frame and which columns its players come from."""
    data = half()
    data["positions"][65, 1] = np.nan  # the window at 20 observes up to frame 65
    window = cut_window(data, start=20, hold_ball=True)
    assert window["frame"] == 65
    assert window["tracks"].tolist() == [0, 2]


def test_the_target_is_the_first_action_after_now():
    """The ball going out is skipped, and the step counts from the first forecast step."""
    label = label_window(window_at_100(), events(
        [80, 100, 104, 112, 149], [PASS, TAKE, OTHER, PASS, SHOT], [5, 2, 0, 2, 0]))
    assert label["actor"].tolist() == [False, True, False]  # track 2 is the second player
    assert (label["what"], label["when"]) == (PASS, 2)  # frames 111 to 115 are step 2
    assert label["labelled"]


def test_an_event_at_now_is_an_input_not_a_target():
    """The event at "now" has happened: it is the latest event, and nobody acts after it."""
    label = label_window(window_at_100(), events([80, 100], [PASS, TAKE], [5, 2]))
    assert not label["actor"].any()
    assert (label["what"], label["when"]) == (-1, -1)
    assert label["last_actor"].tolist() == [False, True, False]
    assert (label["last_kind"], label["age"]) == (TAKE, 0.0)


def test_the_target_ends_with_the_forecast():
    """An event on the last forecast frame counts, in the last step; one frame later does not."""
    last = label_window(window_at_100(), events([150], [SHOT], [0]))
    assert (last["what"], last["when"]) == (SHOT, 9)
    assert not label_window(window_at_100(), events([151], [SHOT], [0]))["actor"].any()
    first = label_window(window_at_100(), events([101], [SHOT], [0]))
    assert first["when"] == 0


def test_the_latest_event_is_described_even_when_it_is_old_or_missing():
    """How long ago is in seconds and capped; with no event yet there is nothing to describe."""
    old = label_window(window_at_100(), events([50], [PASS], [5]))
    assert (old["last_kind"], old["age"]) == (PASS, 2.0)
    assert old["last_actor"].tolist() == [False, False, True]
    none = label_window(window_at_100(), events([120], [PASS], [5]))
    assert (none["last_kind"], none["age"]) == (NO_EVENT, MAX_AGE)
    assert not none["last_actor"].any()


def test_an_actor_who_is_not_on_the_pitch_gives_no_usable_target():
    """A window cannot point at a player it does not hold, so it is left out of the loss."""
    label = label_window(window_at_100(), events([120], [PASS], [7]))
    assert not label["labelled"]
    assert not label["actor"].any()


def test_a_later_event_changes_the_target_but_not_the_inputs():
    """The held ball reads only events up to "now"; an event after it must not move the ball."""
    before, after = half(), half()
    after["event_frames"] = np.array([10, 40, 66])  # the window at 20 observes up to frame 65
    for hold_ball in (True, False):
        real = cut_window(before, start=20, hold_ball=hold_ball)
        changed = cut_window(after, start=20, hold_ball=hold_ball)
        np.testing.assert_array_equal(real["ball"], changed["ball"])
        np.testing.assert_array_equal(real["history"], changed["history"])
    window = cut_window(after, start=20, hold_ball=True)
    assert label_window(window, events([10, 40, 66], [PASS, TAKE, PASS], [0, 1, 1]))["when"] == 0


def test_batching_keeps_each_window_with_its_own_target():
    """Per-window fields get one row per window, per-player fields one row per player."""
    graphs = [labelled_graph(3, actor=2, what=SHOT, when=7), labelled_graph(5, actor=None),
              labelled_graph(4, actor=0, what=TAKE, when=1, last=3)]
    batch = Batch.from_data_list(graphs)
    assert batch.what.tolist() == [SHOT, -1, TAKE]
    assert batch.when.tolist() == [7, -1, 1]
    assert batch.acts.tolist() == [True, False, True]
    assert batch.actor.nonzero()[:, 0].tolist() == [2, 8]  # player 2 of window 0, 0 of window 2
    assert batch.last_actor.nonzero()[:, 0].tolist() == [0, 3, 11]
    assert batch.batch[batch.actor].tolist() == [0, 2]


def test_flips_leave_the_target_alone():
    """Flipping the pitch changes where things are, not who acts, what they do or when."""
    batch = Batch.from_data_list([labelled_graph(3, actor=2), labelled_graph(4, actor=1)])
    for flipped in (mirror(batch), swap_ends(batch)):
        for name in ("actor", "last_actor", "acts", "what", "when", "labelled", "last_kind", "age",
                     "ball_seen", "in_play"):
            assert torch.equal(flipped[name], batch[name])
    assert torch.equal(mirror(batch).ball_y, batch.ball_y * torch.tensor([1.0, -1.0]))
    assert torch.equal(swap_ends(batch).ball_y, batch.ball_y * torch.tensor([-1.0, 1.0]))


def test_nobody_is_the_last_column_of_the_who_scores():
    """Windows are padded to the largest one; padding can never be chosen."""
    batch = Batch.from_data_list([labelled_graph(3, actor=2), labelled_graph(5, actor=None)])
    out = {"who": torch.zeros(8), "nobody": torch.ones(2)}
    scores, target = who_scores(out, batch)
    assert scores.shape == (2, 6)
    assert target.tolist() == [2, 5]
    assert torch.isinf(scores[0, 3:5]).all() and scores[0, 5] == 1


def test_head_loss_reads_only_windows_with_a_usable_target():
    """A window without a usable target adds nothing, and a batch of them costs exactly zero."""
    torch.manual_seed(0)
    graphs = [labelled_graph(3, actor=2), labelled_graph(4, actor=1)]
    heads = ActionHeads(8, last_touch=True)
    both = Batch.from_data_list(graphs)
    states = torch.randn(7, 8)
    full = head_loss(heads(states, both), both)
    graphs[1].labelled = torch.tensor([False])
    partly = Batch.from_data_list(graphs)
    first = Batch.from_data_list(graphs[:1])
    torch.testing.assert_close(head_loss(heads(states, partly), partly),
                               head_loss(heads(states[:3], first), first))
    assert full != head_loss(heads(states, partly), partly)

    graphs[0].labelled = torch.tensor([False])
    neither = Batch.from_data_list(graphs)
    loss = head_loss(heads(states, neither), neither)
    assert loss == 0 and torch.isfinite(loss)
    loss.backward()  # still connected to the heads, so an optimizer step is safe


def test_heads_read_the_latest_event_only_when_asked():
    """Without last_touch the heads see the players' states and nothing else."""
    batch = Batch.from_data_list([labelled_graph(3, actor=2), labelled_graph(4, actor=1)])
    changed = Batch.from_data_list([labelled_graph(3, actor=2, last=1, last_kind=PASS),
                                    labelled_graph(4, actor=1)])
    states = torch.randn(7, 8)
    plain, told = ActionHeads(8), ActionHeads(8, last_touch=True)
    for name in ("who", "nobody", "what", "when"):
        assert torch.equal(plain(states, batch)[name], plain(states, changed)[name])
    assert not torch.equal(told(states, batch)["who"][:3], told(states, changed)["who"][:3])
    assert torch.equal(told(states, batch)["who"][3:], told(states, changed)["who"][3:])
    assert told(states, batch)["what"].shape == (7, len(ACTIONS))


def test_reading_paths_from_states_matches_the_forecast():
    """Splitting the forecast in two steps changes neither the paths nor the loss."""
    torch.manual_seed(0)
    model = Forecaster(16, 2, paths=3, attention=True)
    batch = Batch.from_data_list([labelled_graph(4, actor=1), labelled_graph(4, actor=None)])
    paths, scores = model.forward_paths(batch)
    again, again_scores = model.read_paths(model.encode(batch), batch)
    assert torch.equal(paths, again) and torch.equal(scores, again_scores)
    assert path_loss(model, batch, "distance") == paths_loss(paths, scores, batch, "distance")


def test_scores_compare_the_heads_with_the_rules_on_the_same_windows():
    """A head that always points at the latest player matches the "same player" rule exactly."""

    class PointsAtLastPlayer(torch.nn.Module):
        """Stands in for trained heads: who is the player who made the latest event."""

        def forward(self, h, batch):
            """Score the latest player highest, never "nobody", always a pass in step 0."""
            what = torch.zeros(len(h), len(ACTIONS))
            what[:, PASS] = 1
            when = torch.zeros(len(h), 10)
            when[:, 0] = 1
            return {"who": batch.last_actor.float(), "nobody": torch.full((int(batch.num_graphs),), -1.0),
                    "what": what, "when": when}

    graphs = [labelled_graph(4, actor=0, what=PASS, when=0, last=0, last_kind=TAKE),
              labelled_graph(4, actor=2, what=TAKE, when=5, last=0, last_kind=PASS),
              labelled_graph(4, actor=None, last=1, last_kind=OTHER)]
    rows = predict_actions(Forecaster(8, 1), PointsAtLastPlayer(), graphs, "cpu")
    assert rows["acts"].tolist() == [True, True, False]
    assert rows["rank"][:2].tolist() == [0, 2]  # in window 1 two players tie ahead of the actor
    scores = score_actions(rows, usual_what(rows), usual_step=0)
    assert scores["windows"] == 3
    assert scores["share_with_an_action"] == 2 / 3
    assert scores["who"]["windows"] == 2
    assert scores["who"]["top1"] == scores["who"]["same_player_as_latest_event"] == 0.5
    # After a take the rule keeps the ball with that player; after a pass it picks the nearest
    # teammate of the passer to the held ball, here player 2 (player 0's team, 20 m away).
    assert scores["who"]["rule_with_latest_event"] == 1.0
    assert scores["what"]["accuracy"] == 0.5
    assert scores["what"]["by_class"]["take"] == {"count": 1, "recall": 0.0, "precision": None}
    assert scores["when"]["error_seconds"] == 0.5  # right once, five 0.2 s steps off once
    assert scores["anything_happens_right"] == 2 / 3  # the head never says "nobody"


def test_the_ball_target_starts_where_the_model_last_saw_the_ball():
    """The target is the released ball's movement from the held ball; stopped play does not count."""
    data = half()
    window = cut_window(data, start=20, hold_ball=True)  # "now" is frame 65, ball held at 40
    assert window["ball_future"][:, 0].tolist() == [70, 75, 80, 85, 90, 95, 100, 105, 110, 115]
    playing = label_window(window, events([10, 40], [PASS, TAKE], [0, 1]))
    assert playing["ball_y"][:, 0].tolist() == [30, 35, 40, 45, 50, 55, 60, 65, 70, 75]
    assert playing["ball_seen"].all() and playing["in_play"]

    # The ball goes out at frame 82 and a throw-in restarts play at frame 101.
    out = label_window(window, events([10, 40, 82, 101], [PASS, TAKE, OTHER, PASS], [0, 1, 1, 2]))
    assert out["ball_seen"].tolist() == [True, True, True, False, False, False, False, True, True, True]
    assert out["in_play"]
    stopped = label_window(window, events([10, 40, 60], [PASS, TAKE, OTHER], [0, 1, 1]))
    assert not stopped["in_play"] and not stopped["ball_seen"].any()

    data["ball"][100:] = np.nan  # the ball's track ends
    ending = label_window(cut_window(data, start=20, hold_ball=True),
                          events([10, 40], [PASS, TAKE], [0, 1]))
    assert ending["ball_seen"].tolist() == [True] * 6 + [False] * 4
    assert torch.isfinite(add_labels(to_graph(window, None), ending).ball_y).all()


def test_a_candidate_is_a_share_of_the_way_to_the_player():
    """With every share at 1 the candidate ends on the player's forecast position; "stays" is 0."""
    batch = Batch.from_data_list([labelled_graph(3, actor=2), labelled_graph(4, actor=1)])
    head = BallHead(8)
    torch.nn.init.zeros_(head.toward[-1].weight)
    torch.nn.init.constant_(head.toward[-1].bias, 30.0)  # sigmoid(30) is 1
    forecast = torch.randn(7, 10, 2)
    out = head(torch.randn(7, 8), batch, forecast)
    torch.testing.assert_close(out["paths"], batch.now[:, None] + forecast)  # the ball is at 0, 0
    paths, scores = ball_candidates(out, batch)
    assert paths.shape == (2, 5, 10, 2) and scores.shape == (2, 5)
    assert (paths[:, -1] == 0).all()  # the last candidate is "stays"
    assert torch.isinf(scores[0, 3])  # padding in the smaller window can never be picked


def test_ball_loss_trains_only_the_closest_candidate():
    """The other candidates get no gradient from the distance, so each can commit to its player."""
    batch = Batch.from_data_list([labelled_graph(3, actor=2), labelled_graph(4, actor=1)])
    paths = torch.zeros(7, 10, 2)
    paths[1] = batch.ball_y[0] + 1.0  # player 1 of window 0 is 1.4 m from the ball at every step
    paths[5] = batch.ball_y[1] + 0.5  # player 2 of window 1 is closer still
    paths.requires_grad_()
    out = {"paths": paths, "scores": torch.zeros(7), "stays": torch.zeros(2),
           "plain": batch.ball_y.clone()}
    loss = ball_loss(out, batch)
    loss.backward()
    trained = paths.grad.abs().sum(dim=(1, 2)) > 0
    assert trained.tolist() == [False, True, False, False, False, True, False]
    # Both scores are level, so picking costs log(4) and log(5), averaged; plain is exact.
    distance = (10 * 2**0.5 + 10 * 0.5 * 2**0.5) / 20 / 10
    picking = (torch.log(torch.tensor(4.0)) + torch.log(torch.tensor(5.0))) / 2
    torch.testing.assert_close(loss, distance + picking)

    batch.ball_seen[:] = False  # nothing to learn from: no error, and no NaN
    assert ball_loss(out, batch) == 0


def test_ball_scores_cover_only_windows_in_play():
    """Errors are averaged over the steps that count, in windows where play is on at "now"."""
    graphs = [labelled_graph(3, actor=2), labelled_graph(4, actor=1), labelled_graph(4, actor=0)]
    graphs[1].in_play = torch.tensor([False])
    graphs[2].ball_seen[0, 5:] = False
    rows = predict_ball(Forecaster(8, 1), BallHead(8), graphs, "cpu")
    assert rows["stays"].shape == (3, 10)
    scores = score_ball(rows)
    assert scores["windows"] == 2 and scores["share_of_windows_in_play"] == 2 / 3
    # "Stays" is off by 2 m more each step: 15 steps count, the last step only in window 0.
    assert scores["stays"]["ade"] == pytest.approx((sum(range(2, 22, 2)) + sum(range(2, 12, 2))) / 15)
    assert scores["stays"]["fde"] == 20.0
    assert scores["best"]["ade"] <= scores["likely"]["ade"]


def test_extra_rounds_let_other_players_change_who_acts():
    """With rounds of its own, a player's scores depend on the players it is connected to."""
    torch.manual_seed(0)
    batch = Batch.from_data_list([labelled_graph(4, actor=1), labelled_graph(4, actor=2)])
    states = torch.randn(8, 8)
    changed = states.clone()
    changed[3] += 1.0  # another player of the first window
    plain, rounds = ActionHeads(8), ActionHeads(8, last_touch=True, rounds=2)
    assert torch.equal(plain(states, batch)["who"][0], plain(changed, batch)["who"][0])
    assert rounds(states, batch)["who"][0] != rounds(changed, batch)["who"][0]
    assert torch.equal(rounds(states, batch)["who"][4:], rounds(changed, batch)["who"][4:])
    loss = head_loss(rounds(states, batch), batch)
    loss.backward()
    assert all(parameter.grad is not None for parameter in rounds.rounds.parameters())

    batch.edge_index = batch.edge_index[:, :0]  # no other players: nothing to exchange
    assert torch.equal(rounds(states, batch)["who"][0], rounds(changed, batch)["who"][0])


@pytest.mark.skipif(not SAVED_RUN.exists(), reason="the saved final model is not in this checkout")
def test_a_saved_model_still_loads_and_feeds_the_heads():
    """The saved final model loads as it is, and its states are what the heads read."""
    model, config = load_trained(SAVED_RUN)
    steps = np.arange(56, dtype=np.float32) / 5
    x = 10 * np.arange(4, dtype=np.float32)[:, None] + steps[None]
    positions = np.stack([x, np.zeros_like(x)], axis=-1)
    window = {"history": positions[:, :46], "future": positions[:, 50::5][:, :10],
              "team": np.array([0, 1, 0, 1], dtype=np.int8), "goalkeeper": np.zeros(4, dtype=bool),
              "ball": np.zeros((10, 2), dtype=np.float32)}
    label = {"actor": np.arange(4) == 1, "what": PASS, "when": 2, "labelled": True,
             "last_actor": np.arange(4) == 0, "last_kind": TAKE, "age": 0.4}
    batch = Batch.from_data_list([add_labels(to_graph(window, None), label)] * 2)
    states = model.encode(batch)
    assert states.shape == (8, config["hidden_size"])
    assert torch.equal(model(batch), model.read_paths(states, batch)[0][:, 0])
    out = ActionHeads(config["hidden_size"], model.n_future, last_touch=True, rounds=1,
                      rate=model.rate)(states, batch)
    assert out["when"].shape == (8, model.n_future)


def test_events_are_tied_to_players_by_their_ids_not_only_by_distance():
    """A player keeps the track most of their events are nearest to, even when another is nearer."""
    positions = np.zeros((100, 3, 2), dtype=np.float32)
    positions[:, 1, 0], positions[:, 2, 0] = 10, 20  # tracks 0 and 1 defend left, track 2 right
    data = {"positions": positions, "team": np.array([0, 0, 1], dtype=np.int8),
            "ball": np.zeros((100, 2), dtype=np.float32),
            "event_frames": np.array([10, 20, 30, 40, 50, 60, 70])}
    actions = []
    for frame, label, side, player, ball_x in [
            (11, "PASS", "left", "A", 1), (21, "PASS", "left", "A", -1),
            (31, "DRIVE", "left", "B", 9), (41, "PASS", "left", "B", 11),
            (51, "SHOT", "left", "A", 7),  # A shoots, but B's track is nearer the ball
            (61, "OUT", "right", "C", 22), (71, "PASS", "right", None, 19)]:
        data["ball"][frame - 1, 0] = ball_x
        action = {"frame": frame, "label": label, "team": side, "gameTime": "1 - 0:01"}
        actions.append({**action, "player_id": player} if player else action)

    events = label_half(actions, data)
    assert events["frame"].tolist() == [10, 20, 30, 40, 50, 60, 70]  # counted from 0
    assert events["track"].tolist() == [0, 0, 1, 1, 0, 2, 2]
    assert events["sure"].tolist() == [True, True, True, True, False, True, True]
    assert events["kind"].tolist() == [PASS, PASS, TAKE, PASS, SHOT, OTHER, PASS]
    assert events["stops"].tolist() == [False] * 5 + [True, False]
    assert [RAW_LABELS[raw] for raw in events["raw"]] == [a["label"] for a in actions]

    data["event_frames"] = data["event_frames"] + 1  # as if frames were not counted from 1
    with pytest.raises(ValueError, match="do not match"):
        label_half(actions, data)
