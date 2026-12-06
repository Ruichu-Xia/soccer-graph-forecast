"""The forecasting network and the simple baselines it has to beat.

Every player's history goes through a GRU. Each player then reads the ball once, and players
exchange messages along the graph's edges. The ball never reads from players, so it cannot
carry information from one player to another.
"""

import json
from pathlib import Path

import torch
from torch import nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax

from soccer_forecast.data import N_FUTURE, N_OBSERVED

DISTANCE_SCALE = 10.0  # metres; keeps network inputs and outputs close to 1
PITCH_HALF_SIZE = (52.5, 34.0)  # metres
VELOCITY_LOOKBACK = 5  # steps of 0.2 s; 1 s was the best "keep moving" lookback on validation
FIT_SAMPLES = 6  # the fitted-line baseline uses the last second of samples
FIT_DAMPING = 0.8  # players slow and turn; this and FIT_SAMPLES were chosen on training matches

PLAYER_FEATURES = 7
BALL_FEATURES = 4
EDGE_FEATURES = 5
TO_BALL_FEATURES = 2


def recent_velocity(batch) -> torch.Tensor:
    """Return each player's average velocity over the last second, in metres per step.

    A player with no position that far back counts as not moving.
    """
    return -batch.history[:, -1 - VELOCITY_LOOKBACK] / VELOCITY_LOOKBACK


def extrapolate(velocity: torch.Tensor) -> torch.Tensor:
    """Turn a velocity per step, (players, 2), into displacements, (players, 10, 2)."""
    steps = torch.arange(1, N_FUTURE + 1, device=velocity.device)
    return velocity[:, None] * steps[:, None]


def stand_still(batch) -> torch.Tensor:
    """Predict that every player stays where they are."""
    return torch.zeros_like(batch.y)


def keep_moving(batch) -> torch.Tensor:
    """Predict that every player continues at their average velocity over the last second."""
    return extrapolate(recent_velocity(batch))


def fitted_line(batch) -> torch.Tensor:
    """Extend a damped straight line fitted to each player's last second of positions.

    Fitting through several samples averages out the grid rounding in recorded positions.
    """
    positions = batch.history[:, -FIT_SAMPLES:]  # (players, samples, 2)
    weights = batch.history_present[:, -FIT_SAMPLES:].float()[..., None]  # zero where missing
    times = torch.arange(FIT_SAMPLES, device=positions.device)[None, :, None]

    total = weights.sum(dim=1, keepdim=True)  # at least 1: every player is recorded now
    time_offset = times - (weights * times).sum(dim=1, keepdim=True) / total
    covariance = (weights * time_offset * positions).sum(dim=1)
    variance = (weights * time_offset**2).sum(dim=1).clamp(min=1e-6)
    return extrapolate(FIT_DAMPING * covariance / variance)


def player_features(batch) -> torch.Tensor:
    """Stack each player's inputs for every observed frame, (players, 10, 7)."""
    pitch = batch.now.new_tensor(PITCH_HALF_SIZE)
    motion = [batch.history / DISTANCE_SCALE, batch.history_present[..., None].float()]
    static = [batch.now / pitch, batch.team[:, None].float(), batch.goalkeeper[:, None].float()]
    static = torch.cat(static, dim=-1)[:, None].expand(-1, N_OBSERVED, -1)
    return torch.cat([*motion, static], dim=-1)


def ball_features(batch) -> torch.Tensor:
    """Stack the ball's inputs for every observed frame, (balls, 10, 4)."""
    pitch = batch.ball.new_tensor(PITCH_HALF_SIZE)
    ball_now = batch.ball[:, -1:]
    path = (batch.ball - ball_now) / DISTANCE_SCALE
    return torch.cat([path, (ball_now / pitch).expand(-1, N_OBSERVED, -1)], dim=-1)


def edge_features(batch) -> torch.Tensor:
    """Describe each edge: relative position, relative velocity, and whether on the same team."""
    senders, receivers = batch.edge_index
    velocity = recent_velocity(batch)
    position = (batch.now[senders] - batch.now[receivers]) / DISTANCE_SCALE
    same_team = (batch.team[senders] == batch.team[receivers])[:, None].float()
    return torch.cat([position, velocity[senders] - velocity[receivers], same_team], dim=-1)


def mlp(input_size: int, hidden_size: int, output_size: int) -> nn.Sequential:
    """Build a small network with one hidden layer."""
    return nn.Sequential(
        nn.Linear(input_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, output_size)
    )


class PlayerMessages(MessagePassing):
    """One round of messages: h'_i = h_i + Update(h_i, sum over j of w_ji Message(h_i, h_j, e_ji)).

    The weights w_ji are equal (a mean) or, with attention, learned: each sender gets the
    GATv2 score a · LeakyReLU(W [h_i, h_j, e_ji]), softmaxed over the receiver's senders.
    """

    def __init__(self, size: int, attention: bool) -> None:
        """Create the message and update networks, and the score network for attention."""
        super().__init__(aggr="sum" if attention else "mean")
        self.message_net = mlp(2 * size + EDGE_FEATURES, size, size)
        self.update_net = mlp(2 * size, size, size)
        self.score_net = None
        if attention:
            self.score_net = nn.Sequential(
                nn.Linear(2 * size + EDGE_FEATURES, size), nn.LeakyReLU(0.2),
                nn.Linear(size, 1, bias=False),
            )

    def forward(self, h, edge_index, edge_attr) -> torch.Tensor:
        """Update every player's state from the messages it receives."""
        received = self.propagate(edge_index, h=h, edge_attr=edge_attr)
        return h + self.update_net(torch.cat([h, received], dim=-1))

    def message(self, h_i, h_j, edge_attr, index, ptr, size_i) -> torch.Tensor:
        """Compute what sender j tells receiver i, weighted by its attention if used."""
        pair = torch.cat([h_i, h_j, edge_attr], dim=-1)
        message = self.message_net(pair)
        if self.score_net is None:
            return message
        weight = softmax(self.score_net(pair), index, ptr, size_i)  # (edges, 1), sums to 1
        return weight * message


class Forecaster(nn.Module):
    """Predict each player's displacement over the next 10 frames, as one or several paths.

    Which version this is, no other players, nearest players, or everyone, is decided only by
    the edges in the batch. With several paths, each path also gets a score, and the softmax of
    the scores is how likely the model thinks each path is.
    """

    def __init__(self, size: int, rounds: int, paths: int = 1, attention: bool = False) -> None:
        """Create the encoders, the message-passing rounds, and the decoder."""
        super().__init__()
        self.paths = paths
        self.player_encoder = nn.GRU(PLAYER_FEATURES, size, batch_first=True)
        self.ball_encoder = nn.GRU(BALL_FEATURES, size, batch_first=True)
        self.read_ball = mlp(2 * size + TO_BALL_FEATURES, size, size)
        self.rounds = nn.ModuleList(PlayerMessages(size, attention) for _ in range(rounds))
        self.decoder = mlp(size, size, paths * 2 * N_FUTURE)
        # One path needs no score, and leaving it out keeps one-path checkpoints loadable.
        self.path_scores = nn.Linear(size, paths) if paths > 1 else None

    def forward(self, batch) -> torch.Tensor:
        """Return the most likely path's displacements in metres, (players, 10, 2)."""
        paths, scores = self.forward_paths(batch)
        return paths[torch.arange(len(paths)), scores.argmax(dim=1)]

    def forward_paths(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Return every path in metres, (players, paths, 10, 2), and their scores, (players, paths)."""
        h = self.encode(batch)
        paths = self.decoder(h).view(-1, self.paths, N_FUTURE, 2) * DISTANCE_SCALE
        if self.path_scores is None:
            return paths, h.new_zeros(len(h), 1)
        return paths, self.path_scores(h)

    def encode(self, batch) -> torch.Tensor:
        """Summarise each player's history, the ball, and the messages received, (players, size)."""
        _, h = self.player_encoder(player_features(batch))
        _, h_ball = self.ball_encoder(ball_features(batch))
        h, h_ball = h[0], h_ball[0][batch.batch]  # one ball state per player

        to_ball = (batch.ball[batch.batch, -1] - batch.now) / DISTANCE_SCALE
        h = h + self.read_ball(torch.cat([h, h_ball, to_ball], dim=-1))

        edge_attr = edge_features(batch)
        for messages in self.rounds:
            h = messages(h, batch.edge_index, edge_attr)
        return h


@torch.no_grad()
def attention_weights(model: Forecaster, batch) -> list[torch.Tensor]:
    """Return each message round's attention weights, (edges,) per round, in edge_index order.

    Records every round's raw scores while the model runs, then normalises them over each
    receiver's senders exactly as PlayerMessages.message does.
    """
    if model.rounds[0].score_net is None:
        raise ValueError("this model averages its messages; it has no attention weights")
    scores = []

    def record(_net, _inputs, out):
        """Keep one round's raw scores, (edges,)."""
        scores.append(out[:, 0])

    hooks = [layer.score_net.register_forward_hook(record) for layer in model.rounds]
    try:
        model(batch)
    finally:
        for hook in hooks:
            hook.remove()
    return [softmax(score, batch.edge_index[1]) for score in scores]


def path_loss(model: Forecaster, batch, loss: str) -> torch.Tensor:
    """Train the path closest to the real future, and train the scores to pick it.

    A path's error is its distance ("distance") or squared distance ("squared") from the real
    position, summed over recorded future frames and averaged per recorded frame. Training only
    the closest path lets each path commit to one option instead of averaging them. With one
    path this is the plain mean (squared) distance.
    """
    paths, scores = model.forward_paths(batch)
    distance = (paths - batch.y[:, None]).norm(dim=-1)  # (players, paths, 10)
    if loss == "squared":
        distance = distance.pow(2)
    present = batch.y_present[:, None]  # (players, 1, 10)
    totals = (distance * present).sum(dim=-1)  # (players, paths)
    closest = totals.argmin(dim=1)
    has_future = present.any(dim=-1)[:, 0]
    error = totals.gather(1, closest[:, None]).sum() / present.sum()
    return error + nn.functional.cross_entropy(scores[has_future], closest[has_future])


def load_trained(run_dir: Path) -> tuple[Forecaster, dict]:
    """Load a trained model, ready for evaluation on the CPU, and the settings it trained with."""
    config = json.loads((run_dir / "config.json").read_text())
    # Runs from before --paths and --aggregation existed forecast one path and take the mean.
    attention = config.get("aggregation", "mean") == "attention"
    model = Forecaster(config["hidden_size"], config["rounds"], config.get("paths", 1), attention)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    return model.eval(), config
