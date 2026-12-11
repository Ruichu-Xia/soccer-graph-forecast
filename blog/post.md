# Forecasting Soccer Player Movement with Graph Neural Networks

*How many players does a forecast need, and who reacts when one player moves?*

By Eric Xia and Yudong Chen as part of the Stanford CS224W course project.

![A soccer pitch seen from above. One player is carried around a circle, and coloured arrows on the other players show how their forecasts change.](../figures/followup/what_if.gif)
*We carry one player (large dot) around a circle and let the model redraw everyone's next two seconds. Colours and arrows show how much each forecast changes (arrows drawn 10× longer). Image by author.*

Pause a soccer match at any moment. Where will each of the 22 players be two seconds from now?

Two seconds sounds short, but a player at full sprint covers about 15 metres in that time. And where they go depends on everyone around them: the winger they are marking, the gap that just opened, the pass that is on its way. That makes it a natural job for a graph neural network (GNN), where each player is a node and information travels along the edges between them.

In this post we build that model with PyTorch Geometric (PyG) [1] and use it to answer two questions:

1. How many of the other 21 players does a good forecast need?
2. When one player moves, whose forecasts change?

The short answers: the eight nearest players carry about 90% of the benefit, and a model with attention reacts locally, strongly nearby and hardly at all far away. On two matches the model never saw, its error is 25% lower than a straight-line forecast. Along the way we found two quirks in the data that mattered more than the choice of GNN layer.

You can run the model yourself in our [Colab notebook](https://colab.research.google.com/github/Ruichu-Xia/soccer-graph-forecast/blob/main/notebooks/soccer_player_forecasting.ipynb). The full code is on [GitHub](https://github.com/Ruichu-Xia/soccer-graph-forecast).

## Why forecast two seconds of soccer?

Cameras now track every player in a match, many times a second. A model that knows what usually happens next turns those dots into tools. It can fill in players the broadcast camera cannot see [2], show what a typical defence would have done in the same spot (an idea known as ghosting [3]), or help coaches plan set pieces [4].

The tool we wanted is a what-if machine: stop the match, move a defender two metres to the left, and ask what changes. A what-if is only as good as the forecaster underneath it, and that forecaster has to listen to the other players. So first we need to measure how much the other players matter. That is a question about graphs: which edges does a forecast need?

## The data: ten matches and two surprises

We use SoccerTrack v2 [5], a public dataset (CC BY 4.0) of 10 full university matches. For every video frame, 25 per second, it gives the pitch position of all 22 players and the ball, in metres. It also labels every ball event, such as passes, shots and tackles.

**The task.** At any moment we call "now", the model sees the last 2 seconds of every player and the ball, and predicts each player's next 2 seconds as 10 positions, one every 0.2 s.

![A timeline. Left of "now": the input, the last 2 seconds of every player and the ball. Right of "now": the output, every player's next 2 seconds as 10 positions each.](../figures/task.png)
*The task: from the last 2 seconds of all 22 players and the ball, predict 10 future positions per player. Image by author.*

We score a forecast by its average distance from the truth over those 10 steps, in metres. This is the average displacement error (ADE), and lower is better. We train on six matches, about 170,000 moments, make every decision on two validation matches, and keep two test matches locked away until the very end.

A learned model has to beat simple physics first. Standing still scores 2.28 m on the validation matches, continuing at the current velocity 1.57 m, and a straight line fitted through the last 2 seconds 1.46 m. That last number is the bar.

**Surprise 1: the ball knows the future.** In the released tracks, the ball travels in a straight line from one labelled event to the next. That is a sensible way to draw a ball between two touches, but for forecasting it is a giveaway: the ball's direction points at where the next touch will happen. A model with no edges at all improved from 1.32 m to 1.24 m just by reading that ball. So we "hold" the ball: after its latest event, it stays where that event happened. Every number below uses the held ball. Our results are a little worse for it, and a lot more honest.

**Surprise 2: positions sit on a grid.** Every position is a whole multiple of 1.05 m along the pitch and 0.68 m across it, as if the pitch were cut into 100 × 100 cells. Sampled five times a second, a run looks like a staircase. But the data is recorded 25 times a second, and the exact frame in which a player steps into the next cell tells you where inside the cell they are and how fast they are going. Hold on to this one. It comes back as our biggest single improvement.

![A player's position over two seconds. At 25 frames a second it is a staircase with steps of one grid cell. The 5 Hz samples only catch a few points on the staircase.](../figures/followup/grid.png)
*Positions move in steps of one grid cell. Five samples a second only say in which 0.2 s a player changed cell. All 25 frames pin it down to 0.04 s. Image by author.*

## Turning a moment into a graph

Each moment of a match becomes one small graph. The 22 players are the nodes, and an edge from player j to player i means "i's forecast may use information about j". Our first question is then a question about edges, and we compare three graphs.

![Three pitches with the same players. Left: no edges. Middle: each player is connected to the 2 nearest players. Right: every player is connected to all 21 others.](../figures/graph_types.png)
*The three graphs we compare: no edges, edges from each player's k nearest players (k = 2 shown), and edges from all 21 other players. Image by author.*

In PyG, a graph's edges are a tensor of shape [2, E]: row 0 holds the senders, row 1 the receivers. Finding each player's k nearest players takes a few lines:

```python
import torch
from torch_geometric.data import Data

def nearest_neighbor_edges(positions, k):
    """Edges from each player's k nearest players to that player."""
    n = len(positions)                          # 22 players
    k = n - 1 if k is None else min(k, n - 1)   # None = everyone
    distances = torch.cdist(positions, positions)   # [N, N]
    distances.fill_diagonal_(torch.inf)             # not yourself
    senders = distances.topk(k, largest=False).indices.flatten()
    receivers = torch.arange(n).repeat_interleave(k)
    return torch.stack([senders, receivers])        # [2, N * k]
```

The edges are directed, and that matters. A lone striker can have a centre-back among their 8 nearest players without being among the centre-back's 8.

Next we pack the moment into a PyG `Data` object. One detail makes learning much easier: every path is measured from the player's own position now. The model never has to learn that a run looks the same in either half of the pitch, and its target becomes "how far do you move", which is what we score.

```python
def to_graph(window, k):
    now = torch.from_numpy(window["history"][:, -1])       # [N, 2]
    history = torch.from_numpy(window["history"]) - now[:, None]
    future = torch.from_numpy(window["future"]) - now[:, None]
    return Data(
        now=now,                               # absolute positions
        history=history.nan_to_num(),          # [N, T, 2] last 2 s
        history_present=history[..., 0].isfinite(),
        y=future.nan_to_num(),                 # [N, 10, 2] next 2 s
        y_present=future[..., 0].isfinite(),
        team=torch.from_numpy(window["team"]),
        goalkeeper=torch.from_numpy(window["goalkeeper"]),
        ball=torch.from_numpy(window["ball"])[None],  # [1, 10, 2]
        edge_index=nearest_neighbor_edges(now, k),    # [2, E]
        num_nodes=len(now))
```

The two `_present` masks exist because tracking has gaps: a player who is missing for a frame is filled with zeros and masked out of the loss. The ball gets a leading dimension of 1, so that PyG stacks one ball per graph when it builds a batch. Here is what comes out:

![A notebook cell and its printed output: one Data object with 22 nodes and 176 edges, the first 8 edges, and a DataBatch of 128 moments with 2,816 nodes.](images/graph_output.png)
*One moment as a PyG graph: 22 players and 176 edges (22 × 8). The first eight edges all point at player 0. A batch of 128 moments is one large graph of 2,816 nodes. Image by author.*

That batch is why PyG fits this problem so well. 128 moments become one graph with no edges between moments, so a single pass of message passing handles all of them at once.

## The model: one design choice per fact about the game

We didn't start from an architecture. We started from what we know about soccer and picked one component for each fact.

![A flowchart of the model. Each player's last 2 seconds go through a GRU. Each player then reads a summary of the ball, one way only. Three rounds of messages pass between players. A decoder outputs 10 future positions.](../figures/model.png)
*The model. A GRU summarises each player's history, every player reads the ball once, players exchange messages for three rounds, and a decoder outputs 10 future positions. Image by author.*

- **A player's recent movement is a short time series.** A GRU [6] reads it and returns the player's state, a vector of 128 numbers. One GRU is shared by all players.
- **Everyone watches the ball, and the ball watches nobody.** The ball gets its own GRU, and every player reads its summary once. We didn't make the ball a 23rd node, because the held ball has nothing to learn from the players.
- **What matters between two players is relative.** Where are you from me, how are you moving compared with me, and are we teammates? Those five numbers ride on every edge.
- **Players have no fixed order.** Message passing treats them as a set, with the same weights for every player and every edge, so the model works for any line-up.
- **Some neighbours matter more than others.** The player you are marking matters more than a full-back 40 m away. Attention lets each player decide whom to listen to.

One round of message passing updates player i's state h like this:

![The update equation: the new state of player i equals its old state plus an update network applied to the old state and the weighted sum of the messages from its neighbours.](images/eq_update.png)
*One round of message passing: player i adds up the messages from its neighbours j with weights w, and uses the sum to update its own state. Image by author.*

If every weight is 1 divided by the number of neighbours, this is a plain average, and that is our control model. With attention the weights are learned, in the style of GATv2 [7]:

![The attention equation: the weight of the message from j to i is a softmax over i's neighbours of a small network applied to both states and the edge features.](images/eq_attention.png)
*Attention: a small network scores every incoming message, and a softmax over player i's neighbours turns the scores into weights that add up to 1. Image by author.*

In PyG this is one `MessagePassing` subclass. We write how to build the message on one edge, and `propagate` delivers the messages and sums them at each receiver. Here `mlp` builds a small two-layer network.

```python
class PlayerMessages(MessagePassing):
    def __init__(self, size):
        super().__init__(aggr="sum")  # attention weights sum to 1
        self.message_net = mlp(2 * size + EDGE_FEATURES, size, size)
        self.score_net = nn.Sequential(
            nn.Linear(2 * size + EDGE_FEATURES, size),
            nn.LeakyReLU(0.2), nn.Linear(size, 1, bias=False))
        self.update_net = mlp(2 * size, size, size)

    def forward(self, h, edge_index, edge_attr):
        inbox = self.propagate(edge_index, h=h, edge_attr=edge_attr)
        return h + self.update_net(torch.cat([h, inbox], dim=-1))

    def message(self, h_i, h_j, edge_attr, index, ptr, size_i):
        pair = torch.cat([h_i, h_j, edge_attr], dim=-1)  # [E, 2H+5]
        weight = softmax(self.score_net(pair), index, ptr, size_i)
        return weight * self.message_net(pair)           # [E, H]
```

Two PyG conventions do the heavy lifting. Naming the arguments `h_i` and `h_j` tells PyG to hand `message` the receiver's and the sender's state for every edge. And `softmax` from `torch_geometric.utils` is a softmax per receiver: `index` says which player each edge points at, so the weights arriving at one player add up to 1, however many neighbours that player has.

The rest of the model is short. This is the whole path from a batch of graphs to the forecasts, lightly trimmed. `SCALE` is 10 m, which keeps the network's numbers close to 1.

```python
def encode(self, batch):
    _, h = self.player_encoder(player_features(batch))  # GRU
    _, h_ball = self.ball_encoder(ball_features(batch))
    h, h_ball = h[-1], h_ball[0][batch.batch]    # [N, H] each

    # Every player reads the ball. The ball reads nobody.
    to_ball = (batch.ball[batch.batch, -1] - batch.now) / SCALE
    h = h + self.read_ball(torch.cat([h, h_ball, to_ball], -1))

    edge_attr = edge_features(batch)             # [E, 5]
    for messages in self.rounds:                 # 3 rounds
        h = messages(h, batch.edge_index, edge_attr)
    return h

def forward(self, batch):                        # [N, 10, 2] metres
    return self.decoder(self.encode(batch)).view(-1, 10, 2) * SCALE
```

Look at `h_ball[0][batch.batch]`. There is one ball state per moment, and indexing it with `batch.batch` copies it to every player of that moment. That is how information about a whole graph reaches its nodes in a batch. And three rounds mean that information can travel three hops: on the nearest-8 graph, a player can be influenced by a neighbour of a neighbour of a neighbour.

We train on the average distance between forecast and truth, the same number we report. The final model has 573,000 parameters and trains in about ten minutes on a single GPU.

![A notebook cell that starts training and its printed log: validation error falls from 1.18 m after epoch 1 to 1.05 m after epoch 16, at about 35 seconds per epoch.](images/training_log.png)
*The final model's training log. Validation error (val ADE) falls from 1.18 m to 1.05 m in 16 epochs of about 35 seconds each. Image by author.*

## Result 1: on unseen matches, the error is 25% below the best motion rule

Here is the test: two full matches that played no part in any decision.

![A bar chart of error on the validation and test matches for seven forecasts, from standing still (about 2.2 m) down to the final graph model with everyone connected (1.05 m and 1.27 m).](../figures/followup/test_vs_baselines.png)
*Average error over the next 2 seconds on the validation and test matches, lower is better. Graph models are the mean of three training runs. Image by author.*

The final model is off by 1.27 m on average. The fitted line is off by 1.69 m, so the error is 25% lower. Remove the edges and the same model scores 1.40 m. So roughly a third of the model's gain over physics comes from the other players, and the rest from reading each player's own history better than a straight line can.

What does an error of about a metre look like? Here are real players and the model's forecasts of them.

![An animation of a pitch seen from above. Real players are dark and white dots. A blue ghost for each player moves along the model's forecast and stays close to the real player.](../figures/viewer.gif)
*Real players (dark and white dots, one shade per team) and the model's forecast of each (blue ghosts) on a validation match. Trails show the last second. Image by author.*

## Result 2: eight neighbours give 90% of the benefit

Now the first question. We trained the same model on graphs with 0, 2, 4, 8 and all 21 neighbours.

![A line chart of error against the number of neighbours, for two models on the validation and test matches. Error falls quickly up to 8 neighbours and only slightly after that.](../figures/followup/k_study.png)
*Error against the number of nearest players each player hears from. The curve drops fast and then flattens. Image by author.*

On the validation matches the error goes from 1.20 m with no neighbours to 1.13 m with two, 1.09 m with four, 1.07 m with eight and 1.05 m with everyone. Put differently, the two nearest players give half of the gain, four give three quarters, and eight give 90%. The test matches agree: eight neighbours give 90% there too. We repeated this on seven Bundesliga matches from a second public dataset [8] and got 92%.

So a forecast mostly needs the nearest players. The far ones still help a little, and a graph of 22 players is tiny, so we keep everyone connected in the final model.

## Result 3: what helped, and what didn't

Our first model already beat the fitted line. We then tried five changes one at a time and kept only those that lowered the validation error.

![A chart of validation error after each of five changes to the first model. Distance loss, a bigger model and attention are marked kept. Six forecast paths and mirror flips are marked dropped.](../figures/ablations.png)
*Five changes to the first model. Distance loss, a bigger model and attention lowered the error and were kept. Six forecast paths and mirrored pitches did not, and were dropped. Image by author.*

Training on distance instead of squared error took the error from 1.209 m to 1.187 m, a bigger model took it to 1.174 m, and attention to 1.156 m. Predicting six candidate paths per player scored worse (1.243 m), so we dropped it.

Then the grid came back. All of these models read 10 history frames, one every 0.2 s. What if the model read every recorded frame of the same 2 seconds?

![A dot chart of validation error as changes are added to the recipe. Reading every frame of the history alone moves the error from 1.156 m to 1.104 m. The full new recipe reaches 1.052 m.](../figures/followup/improvements.png)
*From the first final model (1.156 m) to the new one (1.052 m). The second row changes one thing only, reading all 25 frames per second. The last two rows show what extra data and a longer history would add. Image by author.*

That one change took the error from 1.156 m to 1.104 m. No new data and no new layers, just the same two seconds read more carefully. With a few more changes on top (a cosine learning-rate schedule, a training moment every 0.2 s, each frame's movement as an extra input, and longer training with flipped pitches), the validation error reached 1.052 m, 9% below where we started.

We also checked the 2-second window itself. Going from 1 s to 2 s of history removes 5 to 6% of the error, and going from 2 s to 4 s only about 1% more.

## Result 4: attention matters more than which layer provides it

Is our hand-written layer better than the ones PyG ships? This is easy to test, because PyG's layers share one interface. We swapped ours for four ready-made layers and changed nothing else:

```python
from torch_geometric.nn import (GATv2Conv, GINEConv, SAGEConv,
                                TransformerConv)

E = EDGE_FEATURES  # the 5 numbers on every edge
LAYERS = {         # H = 128, split over 4 attention heads
    "gatv2": lambda H: GATv2Conv(
        H, H // 4, heads=4, edge_dim=E, add_self_loops=False),
    "transformer": lambda H: TransformerConv(
        H, H // 4, heads=4, edge_dim=E, root_weight=False),
    "gine": lambda H: GINEConv(mlp(H, H, H), edge_dim=E),
    "sage": lambda H: SAGEConv(H, H, root_weight=False),
}
```

Each of these replaces only the message step. The update around it stays the same, which is also why self-loops and root weights are switched off: our update already includes the player's own state. `GATv2Conv` [7] and `TransformerConv` [9] use attention. `GINEConv` [10] sums its messages, and `SAGEConv` [11] averages them and ignores the edge features.

![A bar chart of validation error for seven models: no other players, SAGEConv, GINEConv, GATv2Conv, TransformerConv, our layer with mean aggregation, and our layer with attention.](../figures/followup/layers.png)
*Six ways to pass messages in the same model. The three with attention land within 1% of each other. The three without it are 1.5 to 2.2% behind. Image by author.*

Every layer beats "no other players" by a wide margin, so the graph matters more than the layer. Among the layers, the three with attention (ours, `GATv2Conv` and `TransformerConv`) finish within 1% of each other, and the three without it are all behind. Our advice for a new project: get the graph and the inputs right, pick any attention layer, and move on.

## Result 5: what the model looks at, and who reacts when a player moves

Attention weights are easy to read, so we can ask the model whom each player listens to. Here is the moment from the top of this post, seen from the player nearest the ball.

![A pitch with lines from one player to all the others. The lines to three nearby players are thick. A zoomed view shows those three get 28%, 17% and 17% of the attention.](../figures/attention_example.png)
*Whom the player nearest the ball listens to in the last round. Line width is the attention weight. Three nearby players get 63% between them, where an even split would give them 14%. Image by author.*

Averaged over all validation moments, the pattern holds and tells a small story.

![A line chart of average attention per player by distance, with one line per message round. Round 1 is nearly flat. Round 3 falls from 18.5% within 5 m to almost nothing beyond 40 m.](../figures/attention_by_distance.png)
*Average attention per sender by distance, for each of the three rounds. The dashed line is an even share (4.8%). By round 3, a player within 5 m gets 18.5% and a player beyond 40 m gets 0.3%. Image by author.*

The model starts broad and ends local. In the first round a player listens to everyone almost equally, as if taking in the shape of the game. By the third round it listens mostly to the players next to it. Nobody told the model that distance matters. The edges only carry relative positions, and it learned the rest on its own.

Attention weights say whom the model listens to. They don't prove that listening changes anything. For that we run the what-if directly: move one player, run the model again, and measure how far every other player's forecast moves.

```python
def moved(window, movers, offset):
    """A copy of the moment with some players' paths shifted."""
    history = window["history"].copy()
    history[movers] += offset
    return {**window, "history": history}

def forecast(window):
    batch = Batch.from_data_list([to_graph(window, k=None)])
    return model(batch)                        # [N, 10, 2] metres

with torch.no_grad():
    before = forecast(window)
    after = forecast(moved(window, movers=[7], offset=[1.0, 0.0]))
change = (after - before).norm(dim=-1).mean(dim=1)   # [N] metres
```

Because the graph is built from positions, moving a player also rewires the edges. We did this for every player in every validation moment, about 5 million pairs of mover and observer.

![A line chart of how far forecasts change when one player is moved 1 m, by distance from that player, for five models. The final model with everyone connected falls from 2.12 cm within 5 m to 0.43 cm at 20 to 40 m. The mean model is flat.](../figures/what_if_player.png)
*Move one player 1 m and measure how far the other forecasts shift. With attention and everyone connected (blue), players within 5 m shift 2.12 cm and players 20 to 40 m away 0.43 cm. The model that averages its messages (green) stays flat. Image by author.*

With attention, the reaction is local. Forecasts within 5 m change five times more than forecasts 20 to 40 m away, and teammates react more than opponents (0.85 cm against 0.64 cm). The control model shifts everyone by the same 0.4 cm, near or far. The two models have almost the same error (1.16 m and 1.17 m), so only this probe tells them apart.

A few centimetres for a 1 m move is small, because most of a player's next two seconds is momentum. In a tight moment it adds up, though. In the scene at the top of this post, moving the player nearest the ball by about 5 m changes a neighbour's forecast by 73 cm. The control model's largest change in the same scene is 11 cm.

## Result 6: where the model is strong and where it struggles

An average hides a lot, so we split the validation error by role, by distance to the ball and by speed.

![Three groups of bars showing error by role, by distance to the ball and by speed, for the fitted line, the model with no other players and the model with everyone connected.](../figures/error_by_group.png)
*Error by subset for the fitted line, the model without edges and the model with everyone connected (before the every-frame change). The graph helps in every subset. Image by author.*

The graph model wins in every subset, by 8 to 12% over the same model without edges. The hardest players are the interesting ones: within 5 m of the ball the error is 1.55 m, against 0.98 m for players more than 30 m away. Speed is costly too. Players faster than 4 m/s are off by 1.50 m, players slower than 2 m/s by 0.99 m.

Reading every frame helps most where the model was weakest. For the fastest players the error falls from 1.50 m to 1.27 m, a 15% drop, and for the slowest only from 0.99 m to 0.94 m. Fast players cross grid cells more often, so their histories gain the most detail.

## One step further: who touches the ball next?

Positions are half of a what-if. The other half is the ball. So we added a second output to the same network: which player will act on the ball next, within 2 seconds, what they will do (pass, cross, shoot, take the ball or win it) and when.

"Who" is a choice among the players of one moment, plus the option "nobody". In a batched graph the players of all moments sit in one long list, so we need a softmax per graph. PyG's `to_dense_batch` turns the flat list into one row per moment:

```python
from torch_geometric.utils import to_dense_batch

# out["who"]: one score per player [N]; out["nobody"]: [B]
scores, _ = to_dense_batch(out["who"], batch.batch,
                           fill_value=-torch.inf)   # [B, 22]
scores = torch.cat([scores, out["nobody"][:, None]], dim=1)
loss = F.cross_entropy(scores, target)              # [B, 23]
```

Moments with fewer than 22 tracked players are padded with minus infinity, so a missing player can never be picked.

![A bar chart of how often the next player on the ball is named correctly. Simple rules reach 27 to 45%. The model with everyone connected reaches 58%, 72% and 79% in its three versions. Without other players it reaches at most 60%.](../figures/actions/who_acts_next.png)
*How often the next player on the ball is named correctly, on all moments (left) and right after a pass or cross (right). Grey bars are simple rules. Without edges the model loses about 20 points. Image by author.*

The model names the next player on the ball 79% of the time, and the right player is in its top three 93% of the time. The best simple rule gets 45%. Right after a pass, when the next player is somebody new, the best rule gets 19% and the model 71%.

The graph matters much more here than it did for positions. Without edges the model falls from 79% to 60%: to know who receives a pass, you have to look at everyone. And training both outputs together cost nothing. The position error stayed at 1.052 m.

With positions and actions from one model, we can chain forecasts into a small simulator: look at the pitch, move every player along their forecast, give the ball to the predicted player, and repeat.

![Four pitches playing the same moment: what really happened, the simulation, the simulation with one player standing still, and the simulation with that player removed.](../figures/actions/what_if_replay.gif)
*One moment played four ways: what really happened, our simulation, the simulation if the ringed player stands still, and the simulation without that player. The halo marks who the model expects to act next. Image by author.*

The what-ifs behave sensibly. Take the player the model expects to receive a pass and move them 8 m away, and their chance of being next on the ball drops from 66% to 44%. Move a far-away player by the same 8 m and it stays at 65%. The simulator is a first version, though. Its players are 2 m from their real positions after 2 seconds and 4.7 m after 4, so we treat it as a demo of the idea, not a finished tool. An interactive 3D replay is in the [repository](https://github.com/Ruichu-Xia/soccer-graph-forecast/tree/main/demo).

## Takeaways

1. **A small GNN beats physics on unseen matches.** 1.27 m against 1.69 m, with 573,000 parameters and ten minutes of training.
2. **A forecast mostly needs the nearest players.** Two neighbours give half of the graph's benefit and eight give 90%, on two datasets.
3. **Attention makes reactions local.** A model that averages its messages scores almost the same and reacts to a moved player in a completely different way.
4. **Any attention layer will do.** Ours, `GATv2Conv` and `TransformerConv` finish within 1% of each other.
5. **Look at your data first.** A ball that reveals the future and positions that sit on a grid each moved our numbers more than swapping the GNN layer did.
6. **For "who gets the ball", the graph is essential.** It adds about 20 points of accuracy.

## Limits

- Forecasts are cautious. They cover about 86% of the distance players really travel, as you would expect from a model trained to be close on average.
- The grid is a property of this dataset. With finer positions, reading every frame should matter less.
- The what-if probes the model, not real players. It shows what the model has learned about how teams move, which is not cause and effect on a real pitch.
- We forecast 2 seconds ahead, on university matches. Longer horizons and professional matches may behave differently.

If you want to try it, the [Colab notebook](https://colab.research.google.com/github/Ruichu-Xia/soccer-graph-forecast/blob/main/notebooks/soccer_player_forecasting.ipynb) walks through the whole pipeline and has a section where you move a player yourself. The code, the tests and every run's settings are in the [GitHub repository](https://github.com/Ruichu-Xia/soccer-graph-forecast).

## References

[1] M. Fey, J. E. Lenssen, [Fast Graph Representation Learning with PyTorch Geometric](https://arxiv.org/abs/1903.02428) (2019), ICLR Workshop on Representation Learning on Graphs and Manifolds

[2] S. Omidshafiei et al., [Multiagent off-screen behavior prediction in football](https://doi.org/10.1038/s41598-022-12547-0) (2022), Scientific Reports

[3] H. M. Le, P. Carr, Y. Yue, P. Lucey, Data-Driven Ghosting using Deep Imitation Learning (2017), MIT Sloan Sports Analytics Conference

[4] Z. Wang, P. Veličković et al., [TacticAI: an AI assistant for football tactics](https://doi.org/10.1038/s41467-024-45965-x) (2024), Nature Communications

[5] A. Scott, I. Uchida, K. Kuroda, Y. Kim, K. Fujii, [SoccerTrack v2: A Full-Pitch Panoramic Video Dataset for Game State Reconstruction and Ball Action Spotting](https://arxiv.org/abs/2508.01802) (2025), arXiv:2508.01802

[6] K. Cho et al., [Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078) (2014), EMNLP

[7] S. Brody, U. Alon, E. Yahav, [How Attentive are Graph Attention Networks?](https://arxiv.org/abs/2105.14491) (2022), ICLR

[8] M. Bassek, R. Rein, H. Weber, D. Memmert, [An integrated dataset of spatiotemporal and event data in elite soccer](https://doi.org/10.1038/s41597-025-04505-y) (2025), Scientific Data

[9] Y. Shi et al., [Masked Label Prediction: Unified Message Passing Model for Semi-Supervised Classification](https://arxiv.org/abs/2009.03509) (2021), IJCAI

[10] W. Hu et al., [Strategies for Pre-training Graph Neural Networks](https://arxiv.org/abs/1905.12265) (2020), ICLR

[11] W. L. Hamilton, R. Ying, J. Leskovec, [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216) (2017), NeurIPS
