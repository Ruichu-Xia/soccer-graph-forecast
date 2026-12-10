"""The forecasting network and the simple baselines it has to beat.

Every player's history goes through a GRU. Each player then reads the ball once, and players
exchange messages along the graph's edges. The ball never reads from players, so it cannot
carry information from one player to another.
"""

import json
from pathlib import Path

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv, GINEConv, MessagePassing, SAGEConv, TransformerConv
from torch_geometric.utils import softmax

from soccer_forecast.data import N_FUTURE, SAMPLE_EVERY

DISTANCE_SCALE = 10.0  # metres; keeps network inputs and outputs close to 1
PITCH_HALF_SIZE = (52.5, 34.0)  # metres
VELOCITY_LOOKBACK = 5  # steps of 0.2 s; 1 s was the best "keep moving" lookback on validation
FIT_SAMPLES = 6  # the fitted-line baseline uses the last second of samples
FIT_DAMPING = 0.8  # players slow and turn; this and FIT_SAMPLES were chosen on training matches

PLAYER_FEATURES = 7
VELOCITY_FEATURES = 2  # added to a player's inputs with velocity_inputs
BALL_FEATURES = 4
EDGE_FEATURES = 5
TO_BALL_FEATURES = 2
LIBRARY_LAYERS = ("gatv2", "transformer", "gine", "sage")  # PyG layers to compare against ours


def recent_velocity(batch, rate: int = 1) -> torch.Tensor:
    """Return each player's average velocity over the last second, in metres per step.

    A player with no position that far back counts as not moving. A history shorter than a
    second uses all of it, and a single sample has no motion at all. rate is the number of
    history samples per 0.2 s step: 1 for the usual 5 Hz history, 5 for every recorded frame.
    """
    lookback = min(VELOCITY_LOOKBACK * rate, batch.history.shape[1] - 1)
    if lookback == 0:
        return torch.zeros_like(batch.now)
    return -batch.history[:, -1 - lookback] * (rate / lookback)


def extrapolate(velocity: torch.Tensor, n_future: int = N_FUTURE) -> torch.Tensor:
    """Turn a velocity per step, (players, 2), into displacements, (players, n_future, 2)."""
    steps = torch.arange(1, n_future + 1, device=velocity.device)
    return velocity[:, None] * steps[:, None]


def stand_still(batch) -> torch.Tensor:
    """Predict that every player stays where they are."""
    return torch.zeros_like(batch.y)


def keep_moving(batch) -> torch.Tensor:
    """Predict that every player continues at their average velocity over the last second."""
    return extrapolate(recent_velocity(batch), batch.y.shape[1])


def fitted_velocity(batch, rate: int = 1) -> torch.Tensor:
    """Fit a straight line to each player's last second of positions; return its damped slope.

    The slope is a velocity in metres per step, (players, 2). Fitting through several samples
    averages out the grid rounding in recorded positions. rate is the number of history
    samples per 0.2 s step.
    """
    samples = (FIT_SAMPLES - 1) * rate + 1
    positions = batch.history[:, -samples:]  # (players, samples, 2)
    weights = batch.history_present[:, -samples:].float()[..., None]  # zero where missing
    times = torch.arange(positions.shape[1], device=positions.device)[None, :, None] / rate

    total = weights.sum(dim=1, keepdim=True)  # at least 1: every player is recorded now
    time_offset = times - (weights * times).sum(dim=1, keepdim=True) / total
    covariance = (weights * time_offset * positions).sum(dim=1)
    variance = (weights * time_offset**2).sum(dim=1).clamp(min=1e-6)
    return FIT_DAMPING * covariance / variance


def fitted_line(batch) -> torch.Tensor:
    """Extend a damped straight line fitted to each player's last second of positions."""
    return extrapolate(fitted_velocity(batch), batch.y.shape[1])


def player_features(batch, velocity_inputs: bool = False) -> torch.Tensor:
    """Stack each player's inputs for every observed frame, (players, observed, 7).

    With velocity_inputs, each frame also gets the player's movement since the sample before,
    in metres (zero where either position is missing), for 9 inputs per frame. On gridded
    positions this is zero except at the samples where the player changes cell.
    """
    pitch = batch.now.new_tensor(PITCH_HALF_SIZE)
    motion = [batch.history / DISTANCE_SCALE, batch.history_present[..., None].float()]
    if velocity_inputs:
        step = torch.zeros_like(batch.history)
        both = batch.history_present[:, 1:] & batch.history_present[:, :-1]
        step[:, 1:] = (batch.history[:, 1:] - batch.history[:, :-1]) * both[..., None]
        motion.append(step)
    static = [batch.now / pitch, batch.team[:, None].float(), batch.goalkeeper[:, None].float()]
    static = torch.cat(static, dim=-1)[:, None].expand(-1, batch.history.shape[1], -1)
    return torch.cat([*motion, static], dim=-1)


def ball_features(batch) -> torch.Tensor:
    """Stack the ball's inputs for every observed frame, (balls, observed, 4)."""
    pitch = batch.ball.new_tensor(PITCH_HALF_SIZE)
    ball_now = batch.ball[:, -1:]
    path = (batch.ball - ball_now) / DISTANCE_SCALE
    return torch.cat([path, (ball_now / pitch).expand(-1, batch.ball.shape[1], -1)], dim=-1)


def edge_features(batch, rate: int = 1) -> torch.Tensor:
    """Describe each edge: relative position, relative velocity, and whether on the same team."""
    senders, receivers = batch.edge_index
    velocity = recent_velocity(batch, rate)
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

    def __init__(self, size: int, attention: bool, dropout: float = 0.0) -> None:
        """Create the message and update networks, and the score network for attention."""
        super().__init__(aggr="sum" if attention else "mean")
        self.message_net = mlp(2 * size + EDGE_FEATURES, size, size)
        self.update_net = mlp(2 * size, size, size)
        self.dropout = nn.Dropout(dropout)
        self.score_net = None
        if attention:
            self.score_net = nn.Sequential(
                nn.Linear(2 * size + EDGE_FEATURES, size), nn.LeakyReLU(0.2),
                nn.Linear(size, 1, bias=False),
            )

    def forward(self, h, edge_index, edge_attr) -> torch.Tensor:
        """Update every player's state from the messages it receives."""
        received = self.propagate(edge_index, h=h, edge_attr=edge_attr)
        return h + self.dropout(self.update_net(torch.cat([h, received], dim=-1)))

    def message(self, h_i, h_j, edge_attr, index, ptr, size_i) -> torch.Tensor:
        """Compute what sender j tells receiver i, weighted by its attention if used."""
        pair = torch.cat([h_i, h_j, edge_attr], dim=-1)
        message = self.message_net(pair)
        if self.score_net is None:
            return message
        weight = softmax(self.score_net(pair), index, ptr, size_i)  # (edges, 1), sums to 1
        return weight * message


class LibraryMessages(nn.Module):
    """One round of messages built on a ready-made PyG layer, to compare with PlayerMessages.

    h'_i = h_i + Update(h_i, Layer(h, edges)_i): the update is the same as in PlayerMessages,
    and only how messages are made and weighted differs.
    - "gatv2": GATv2Conv. The message is a linear map of the sender's state; the edge inputs
      only change the attention weights.
    - "transformer": TransformerConv. Dot-product attention; the edge inputs are added to the
      sender's keys and values.
    - "gine": GINEConv. Sums ReLU(sender state + edge inputs), with no attention.
    - "sage": SAGEConv. Averages the senders' states and ignores the edge inputs.
    """

    def __init__(self, size: int, kind: str, heads: int = 1, dropout: float = 0.0) -> None:
        """Create the PyG layer and the update network."""
        super().__init__()
        self.uses_edges = kind != "sage"
        if kind == "gatv2":
            self.layer = GATv2Conv(size, size // heads, heads=heads, edge_dim=EDGE_FEATURES,
                                   add_self_loops=False)
        elif kind == "transformer":
            self.layer = TransformerConv(size, size // heads, heads=heads,
                                         edge_dim=EDGE_FEATURES, root_weight=False)
        elif kind == "gine":
            self.layer = GINEConv(mlp(size, size, size), edge_dim=EDGE_FEATURES)
        elif kind == "sage":
            self.layer = SAGEConv(size, size, root_weight=False)
        else:
            raise ValueError(f"unknown layer {kind!r}")
        self.update_net = mlp(2 * size, size, size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_attr) -> torch.Tensor:
        """Update every player's state from the messages it receives."""
        if self.uses_edges:
            received = self.layer(h, edge_index, edge_attr)
        else:
            received = self.layer(h, edge_index)
        return h + self.dropout(self.update_net(torch.cat([h, received], dim=-1)))


class Forecaster(nn.Module):
    """Predict each player's displacement over the next n_future frames, as one or several paths.

    Which version this is, no other players, nearest players, or everyone, is decided only by
    the edges in the batch. With several paths, each path also gets a score, and the softmax of
    the scores is how likely the model thinks each path is.
    """

    def __init__(
        self, size: int, rounds: int, paths: int = 1, attention: bool = False, *,
        n_future: int = N_FUTURE, layer: str = "messages", heads: int = 1, dropout: float = 0.0,
        residual: str = "none", decode: str = "positions", velocity_inputs: bool = False,
        rate: int = 1, encoder_layers: int = 1, fine: int = 1,
    ) -> None:
        """Create the encoders, the message-passing rounds, and the decoder.

        The keyword settings all default to the first final model:
        - n_future: how many 0.2 s steps to forecast.
        - layer: "messages" for PlayerMessages, or one of LIBRARY_LAYERS.
        - heads: attention heads of a library layer.
        - dropout: share of each update dropped during training.
        - residual: "line" adds the fitted-line baseline to the output, so the network only
          learns the correction to it.
        - decode: "steps" outputs the movement in each step and sums them into positions.
        - velocity_inputs: also give the player encoder each frame's movement.
        - rate: history samples per 0.2 s step; 5 when the history holds every recorded frame.
        - encoder_layers: stacked GRU layers that read each player's history.
        - fine: outputs per 0.2 s step. With 5 the model is trained on every frame of the
          future; forward still returns only the 0.2 s steps, which are what is scored.
        """
        super().__init__()
        self.paths = paths
        self.n_future = n_future
        self.residual = residual
        self.decode = decode
        self.velocity_inputs = velocity_inputs
        self.rate = rate
        self.fine = fine
        if fine > 1 and residual != "none":
            raise ValueError("the fitted-line residual is defined for 0.2 s steps only")
        inputs = PLAYER_FEATURES + (VELOCITY_FEATURES if velocity_inputs else 0)
        self.player_encoder = nn.GRU(inputs, size, num_layers=encoder_layers, batch_first=True)
        self.ball_encoder = nn.GRU(BALL_FEATURES, size, batch_first=True)
        self.read_ball = mlp(2 * size + TO_BALL_FEATURES, size, size)
        if layer == "messages":
            rounds_ = [PlayerMessages(size, attention, dropout) for _ in range(rounds)]
        else:
            rounds_ = [LibraryMessages(size, layer, heads, dropout) for _ in range(rounds)]
        self.rounds = nn.ModuleList(rounds_)
        self.dropout = nn.Dropout(dropout)
        self.decoder = mlp(size, size, paths * 2 * n_future * fine)
        # One path needs no score, and leaving it out keeps one-path checkpoints loadable.
        self.path_scores = nn.Linear(size, paths) if paths > 1 else None

    def forward(self, batch) -> torch.Tensor:
        """Return the most likely path's displacements in metres, (players, n_future, 2)."""
        paths, scores = self.forward_paths(batch)
        path = paths[torch.arange(len(paths)), scores.argmax(dim=1)]
        return path[:, self.fine - 1::self.fine]  # the 0.2 s steps

    def forward_paths(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Return every path in metres, (players, paths, outputs, 2), and their scores.

        There are n_future outputs, or n_future * fine when trained on every frame.
        """
        return self.read_paths(self.encode(batch), batch)

    def read_paths(self, h: torch.Tensor, batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Turn the players' states from encode into every path and its score.

        Separate from encode so that other outputs can be read from the same states without
        running the network twice.
        """
        paths = self.decoder(h).view(-1, self.paths, self.n_future * self.fine, 2)
        if self.decode == "steps":
            paths = paths.cumsum(dim=2)  # each output is one step's movement, in metres
        else:
            paths = paths * DISTANCE_SCALE
        if self.residual == "line":
            line = extrapolate(fitted_velocity(batch, self.rate), self.n_future)
            paths = paths + line[:, None]
        if self.path_scores is None:
            return paths, h.new_zeros(len(h), 1)
        return paths, self.path_scores(h)

    def encode(self, batch) -> torch.Tensor:
        """Summarise each player's history, the ball, and the messages received, (players, size)."""
        _, h = self.player_encoder(player_features(batch, self.velocity_inputs))
        _, h_ball = self.ball_encoder(ball_features(batch))
        h, h_ball = h[-1], h_ball[0][batch.batch]  # the top layer; one ball state per player

        to_ball = (batch.ball[batch.batch, -1] - batch.now) / DISTANCE_SCALE
        h = h + self.dropout(self.read_ball(torch.cat([h, h_ball, to_ball], dim=-1)))

        edge_attr = edge_features(batch, self.rate)
        for messages in self.rounds:
            h = messages(h, batch.edge_index, edge_attr)
        return h


@torch.no_grad()
def attention_weights(model: Forecaster, batch) -> list[torch.Tensor]:
    """Return each message round's attention weights, (edges,) per round, in edge_index order.

    Records every round's raw scores while the model runs, then normalises them over each
    receiver's senders exactly as PlayerMessages.message does.
    """
    if getattr(model.rounds[0], "score_net", None) is None:
        raise ValueError("this model has no attention weights of its own to read")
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
    return paths_loss(paths, scores, batch, loss, getattr(model, "fine", 1) > 1)


def paths_loss(paths: torch.Tensor, scores: torch.Tensor, batch, loss: str,
               fine: bool = False) -> torch.Tensor:
    """Compute path_loss from paths and scores that are already forecast.

    With fine, the paths hold every frame of the future and are compared with those targets.
    """
    target = batch.y_fine if fine else batch.y
    distance = (paths - target[:, None]).norm(dim=-1)  # (players, paths, outputs)
    if loss == "squared":
        distance = distance.pow(2)
    present = (batch.y_fine_present if fine else batch.y_present)[:, None]  # (players, 1, outputs)
    totals = (distance * present).sum(dim=-1)  # (players, paths)
    closest = totals.argmin(dim=1)
    has_future = present.any(dim=-1)[:, 0]
    error = totals.gather(1, closest[:, None]).sum() / present.sum()
    return error + nn.functional.cross_entropy(scores[has_future], closest[has_future])


def build_model(config: dict) -> Forecaster:
    """Create an untrained model from a run's settings.

    Runs from before a setting existed lack it, and get the value that setting had then.
    """
    return Forecaster(
        config["hidden_size"], config["rounds"], config.get("paths", 1),
        config.get("aggregation", "mean") == "attention",
        n_future=config.get("future", N_FUTURE), layer=config.get("layer", "messages"),
        heads=config.get("heads", 1), dropout=config.get("dropout", 0.0),
        residual=config.get("residual", "none"), decode=config.get("decode", "positions"),
        velocity_inputs=config.get("velocity_inputs", False),
        rate=SAMPLE_EVERY // config.get("history_every", SAMPLE_EVERY),
        encoder_layers=config.get("encoder_layers", 1),
        fine=SAMPLE_EVERY // config.get("future_every", SAMPLE_EVERY),
    )


def load_trained(run_dir: Path) -> tuple[Forecaster, dict]:
    """Load a trained model, ready for evaluation on the CPU, and the settings it trained with."""
    config = json.loads((run_dir / "config.json").read_text())
    model = build_model(config)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    return model.eval(), config
