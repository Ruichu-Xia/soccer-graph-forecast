# Follow-up study (10 Dec 2026)

One night of extra experiments on top of the finished project. Four questions: can the forecast
be made more accurate, how much history and how long a forecast are right, does the choice of
GNN layer matter, and does any of it hold on a second dataset.

Every choice was made on the validation matches (M1, M2). The test matches (M7, M9) were scored
once for the new final recipe, after it was fixed, and once more for four extra models named
below. Nothing in `results/` from the first study was changed; everything new is in this folder
and in `figures/followup/`.

## The short version

Average error over the next 2 s (ADE, metres; lower is better). Graph models: mean of 3 seeds.

| Forecast | Validation (M1, M2) | Test (M7, M9) |
|---|---:|---:|
| Fitted straight line | 1.461 | 1.690 |
| First final model, no other players | 1.297 | 1.506 |
| First final model, nearest 8 | 1.169 | 1.427 |
| First final model, everyone | 1.156 | 1.417 |
| New final model, no other players | 1.203 | 1.399 |
| New final model, nearest 8 | 1.067 | 1.288 |
| New final model, everyone | **1.052** | **1.275** |
| New final model, everyone, average of the 3 seeds' forecasts | 1.041 | 1.263 |
| The same, also averaged over the pitch's mirror images | 1.038 | 1.258 |
| New final model + rounded Bundesliga training data (1 seed) | 1.043 | 1.265 |
| The same with 4 s of history (1 seed) | 1.031 | 1.260 |

The first rows as a chart: `figures/followup/test_vs_baselines.png`.

1. **SoccerTrack positions sit on a grid.** Every player and ball position is a multiple of
   1.05 m along the pitch and 0.68 m across it: the pitch cut into 100 × 100 cells. A 5 Hz
   history only says in which 0.2 s a player changed cell. The 25 recorded frames a second say
   it to 0.04 s, and that tells the model where in the cell the player is and how fast they are
   moving (`figures/followup/grid.png`).
2. **Reading every frame of the same 2 seconds is the largest single gain.** With denser
   training windows, a cosine schedule and flipped pitches, validation error falls from 1.156 m
   to 1.052 m (9.0% lower) and test error from 1.417 m to 1.275 m (10.0% lower). The task, the
   matches and the model size are unchanged. The new model is 25% below the fitted line on
   test, against 16% before.
3. **The first study's findings hold for the new model.** The nearest 8 players give 90% of the
   gain from connecting everyone, on validation and on test (91% and 88% before). Moving one
   player 1 m changes forecasts within 5 m 5.7× more than at 20–40 m (5.0× before). In its
   last round the nearest player gets 21% of a player's attention (23% before; an even share is
   4.8%).
4. **Two seconds of history is close to enough, and the model's lead grows with the forecast
   length.** Going from 1 s to 2 s of history removes 5–6% of the error, from 2 s to 4 s about
   1%, beyond 4 s nothing. Trained to forecast 5 s, the new model is 32% below the fitted line
   at 5 s (25% at 1 s), and connecting everyone removes 10–14% of the error from 1 s onwards.
5. **Attention matters more than which layer provides it.** Our layer, `GATv2Conv` and
   `TransformerConv` are within 1% of each other; a mean of messages, `GINEConv` and `SAGEConv`
   are 1.5–2.2% behind (two seeds each).
6. **It holds on a second dataset, and the grid is what separates the two.** On 7 Bundesliga
   matches the nearest 8 give 92% of the gain. A SoccerTrack model works on Bundesliga data
   rounded to the same grid, and a model trained only on rounded Bundesliga data works on
   SoccerTrack (1.193 against 1.156). With the Bundesliga data as recorded, the first barely
   beats the fitted line and the second is worse than standing still.
7. **More is available.** Adding five Bundesliga matches rounded to the grid as training data
   and reading 4 s of history instead of 2 s gives 1.031 m on validation and 1.260 m on test
   (one seed). It is kept apart from the new final model, which stays on SoccerTrack data and
   the original 2 s task.

## 1. What changed in the recipe

The model is the first study's final model: 128 units, 3 message rounds, GATv2-style attention,
distance loss, held ball. The new recipe changes what it reads and how it is trained:

| Change | Setting | Why |
|---|---|---|
| Every frame of the 2 s history | `--observed 46 --history-every 1` | The exact frame of each cell change locates the player |
| Each frame's movement as an input | `--velocity-inputs` | Zero except where the player changes cell, so cell changes are explicit |
| A training window every 0.2 s | `--stride 5` | Five times more windows from the same six matches |
| Learning rate lowered along a cosine | `--schedule cosine` | Validation error stops jumping between epochs |
| Flipped copies of the pitch | `--mirror --swap-ends` | Top to bottom, and end to end with the teams swapped |
| Twice the training steps | `--epochs 16` | With flipped pitches the longer run keeps improving |

One change at a time, everyone graph, validation ADE (`figures/followup/improvements.png`):

| Step | Val ADE (m) | vs first final |
|---|---:|---:|
| First final model (3 seeds) | 1.156 | |
| + cosine schedule | 1.150 | −0.5% |
| + a window every 0.2 s, 8 epochs (the same number of training steps) | 1.135 | −1.8% |
| + every frame of the 2 s history (2 seeds) | 1.086 | −6.0% |
| + each frame's movement as an input | 1.079 | −6.7% |
| + 16 epochs and flipped pitches: new final model (3 seeds) | 1.052 | −9.0% |

The history alone carries about half of it: the first final recipe with nothing changed but
the history, every frame instead of every fifth, scores 1.104 (−4.5%).

Forecasts are scored on exactly the same windows, players and 0.2 s steps as before. Nothing
after "now" reaches the model: there is a test for it, and scrambling every later frame of a
real match changed the targets and none of the inputs.

The new model helps fast players most, as the grid explanation predicts
(`subsets.json`, seed 0 of each model):

| Players | Share | First final | New final | Change |
|---|---:|---:|---:|---:|
| Under 2 m/s | 52% | 0.990 | 0.942 | −4.8% |
| 2–4 m/s | 36% | 1.279 | 1.136 | −11.2% |
| Over 4 m/s | 12% | 1.500 | 1.270 | −15.4% |
| Outfield | 91% | 1.192 | 1.080 | −9.4% |
| Goalkeepers | 9% | 0.804 | 0.768 | −4.5% |

## 2. Does the first study still hold?

Yes, on all three counts.

**How many players a forecast needs.** Mean of 3 seeds; the spread across seeds is 0.002 m or
less.

| Graph | First final, val | New final, val | First final, test | New final, test |
|---|---:|---:|---:|---:|
| No other players | 1.297 | 1.203 | 1.506 | 1.399 |
| Nearest 2 | 1.226 | 1.127 (1 seed) | 1.476 | 1.343 (1 seed) |
| Nearest 4 | 1.194 | 1.092 (1 seed) | 1.449 | 1.310 (1 seed) |
| Nearest 8 | 1.169 | 1.067 | 1.427 | 1.288 |
| Everyone | 1.156 | 1.052 | 1.417 | 1.275 |
| Share of the gain from the nearest 8 | 91% | 90% | 88% | 90% |

On validation the nearest 2 give 51% of the gain, the nearest 4 give 74% and the nearest 8 give
90% (50%, 73% and 91% in the first study): the curve keeps its shape
(`figures/followup/k_study.png`).

Connecting everyone removes 12.6% of the no-graph error on validation (10.9% before), so the
graph matters at least as much once each player's own motion is read better.

**Who reacts when one player moves.** Each player moved 1 m in turn on every validation window
(`what_if_summary.json`, seed 0):

| Change in other players' forecasts | First final | New final |
|---|---:|---:|
| Within 5 m of the moved player | 2.12 cm | 2.74 cm |
| 5–10 m | 1.78 cm | 2.04 cm |
| 10–20 m | 1.02 cm | 1.10 cm |
| 20–40 m | 0.43 cm | 0.48 cm |
| Within 5 m against 20–40 m | 5.0× | 5.7× |
| Teammates against opponents | 0.85 vs 0.64 cm | 0.92 vs 0.75 cm |

**What attention looks at** (`attention_weights.json`, seed 0). In the last round the nearest
player gets 21.1% of a player's attention (23.4% before; an even share is 4.8%), and teammates
get 5.4% each against 4.2% for opponents (5.9% and 3.7% before). The first round is now local
too: 17.2% for the nearest player, against 6.1% before.

## 3. How much history?

Validation ADE in metres, one seed unless noted (`figures/followup/lookback.png`).

| History | 5 Hz, everyone | 5 Hz, no other players | Every frame, everyone |
|---|---:|---:|---:|
| Current positions only | 2.007 | | |
| 0.4 s | 1.457 | | |
| 1 s | 1.218 | 1.358 | 1.154 |
| 2 s | 1.156 (3 seeds) | 1.297 (3 seeds) | 1.087 |
| 4 s | 1.143 | 1.274 | 1.074 |
| 6 s | 1.143 | | 1.074 |

The 5 Hz columns use the first final recipe. The last column uses the quick-test recipe: the
new recipe cut to 8 epochs, without flipped pitches or movement inputs, which is what single
changes were tested on. At 5 Hz and 2 s that recipe scores 1.135.

- **Two seconds is close to enough.** Going from 1 s to 2 s removes 5–6% of the error, from 2 s
  to 4 s about 1%, and from 4 s to 6 s nothing, at either sampling rate.
- **How finely the history is sampled matters more than how long it is.** One second of every
  frame (1.154) matches two seconds at 5 Hz (1.156).
- **A longer history does not replace the other players.** With no other players, 4 s of
  history gives 1.274, still worse than 1 s with everyone (1.218). The graph removes 10–11% of
  the error at 1 s, 2 s and 4 s alike.
- With no history at all the model still beats standing still (2.007 against 2.278): where
  everyone stands already says something about where they will go. With two samples, enough for
  one velocity, it matches the fitted line (1.457 against 1.461).
- A 4 s history costs 45% more training time for that 1%, so the new final model keeps 2 s.

## 4. How far ahead?

Both recipes, trained to forecast 5 s instead of 2 s and scored at every 0.2 s
(`error_by_step.json`, `figures/followup/horizon.png`; validation, seed 0):

| Error at | 1 s | 2 s | 3 s | 4 s | 5 s |
|---|---:|---:|---:|---:|---:|
| Stand still | 2.11 | 3.99 | 5.71 | 7.26 | 8.67 |
| Keep moving | 1.32 | 2.94 | 4.91 | 7.07 | 9.36 |
| Fitted straight line | 1.25 | 2.69 | 4.40 | 6.26 | 8.20 |
| First recipe, no other players | 1.15 | 2.40 | 3.80 | 5.21 | 6.56 |
| First recipe, everyone | 1.04 | 2.13 | 3.38 | 4.66 | 5.92 |
| — below the fitted line | 17% | 21% | 23% | 26% | 28% |
| — below no other players | 9% | 11% | 11% | 11% | 10% |
| New recipe, no other players | 1.05 | 2.25 | 3.64 | 5.04 | 6.38 |
| New recipe, everyone | 0.94 | 1.95 | 3.13 | 4.36 | 5.59 |
| — below the fitted line | 25% | 28% | 29% | 30% | 32% |
| — below no other players | 10% | 14% | 14% | 14% | 12% |

- Error grows almost in a straight line, about 1.2 m for every second further ahead.
- Physics stops helping: from about 4.3 s on, "keep moving" is worse than standing still. The model's
  lead over the fitted line grows from 17% at 1 s to 28% at 5 s.
- The other players' share rises over the first 2 s and then holds: 10–11% of the error with
  the first recipe, 12–14% with the new one.
- Reading every frame helps the near future most: the new recipe is 10% below the first at
  1 s and 6% below at 5 s.
- Training for a longer forecast costs a little accuracy early on. With the first recipe, mean
  error over the first second is 0.668 m for a model trained for 1 s, 0.675 m for the 2 s
  model and 0.709 m for the 5 s model. Over the first 2 s the 5 s models score 1.193 m (first
  recipe, against 1.156 m) and 1.076 m (new recipe, against 1.052 m).

## 5. Which GNN layer?

Only the message-passing layer changes: same inputs, three rounds, same update
`h'ᵢ = hᵢ + Update(hᵢ, received)`, same quick-test recipe with every frame of history, everyone
connected (`figures/followup/layers.png`; mean of two seeds, which agree within 0.003 m and
rank the layers the same way):

| Layer | What a player receives | Val ADE (m) | vs ours | Share of the graph's gain |
|---|---|---:|---:|---:|
| Ours, attention (`PlayerMessages`) | MLP of receiver, sender and edge inputs, weighted by GATv2-style scores | 1.086 | | 100% |
| `GATv2Conv`, 4 heads | Linear map of the sender, weighted by attention that reads the edge inputs | 1.094 | +0.7% | 94% |
| `TransformerConv`, 4 heads | Sender plus edge inputs, weighted by dot-product attention | 1.096 | +0.9% | 92% |
| Ours, mean | The same messages as ours, averaged | 1.102 | +1.5% | 87% |
| `GINEConv` | ReLU(sender + edge inputs), summed | 1.108 | +2.0% | 83% |
| `SAGEConv` | Senders' states averaged; edge inputs unused | 1.110 | +2.2% | 81% |
| No other players (1 seed) | Nothing | 1.214 | | 0% |

- **Attention matters more than which layer provides it.** The three attention layers are
  within 1% of each other; the three without it are 1.5–2.2% behind ours.
- Our layer is the best of the six in both seeds, by 0.7% over `GATv2Conv`. The ready-made
  attention layers train about a quarter faster.
- Even `SAGEConv`, which sees no distances or velocities between players, keeps 81% of the
  graph's gain: each player's state already holds its own position and motion.

## 6. A second dataset: Bundesliga tracking

The DFL open data (Bassek et al., Scientific Data 2025, CC BY 4.0) holds 7 matches of the
German Bundesliga and 2. Bundesliga at 25 fps, with positions to 1 cm. `scripts/prepare_dfl.py`
turns them into the same per-half files as SoccerTrack; five matches train and two validate.
`--grid` also saves a copy rounded to SoccerTrack's 1.05 m by 0.68 m grid. The data is not in
the repo (101 MB); `data/README.md` says how to rebuild it. Every number below is a validation
score with one seed.

The first final recipe (5 Hz), scored on each dataset's validation matches
(`datasets.json`, `figures/followup/datasets.png`):

| Scored on | Fitted line | Trained on SoccerTrack: no others / everyone | Trained on that data: no others / everyone |
|---|---:|---:|---:|
| SoccerTrack | 1.461 | 1.297 / 1.156 | |
| Bundesliga, rounded to the grid | 1.207 | 1.087 / 1.009 | 1.065 / 0.980 |
| Bundesliga, as recorded | 0.944 | 0.933 / 0.891 | 0.543 / 0.504 |

- **The nearest-few finding replicates.** Trained on Bundesliga data, no other players scores
  0.543, the nearest 8 0.507 and everyone 0.504: the nearest 8 give 92% of the gain (91% on
  SoccerTrack). The graph removes 7% of the error there, against 11% on SoccerTrack.
- **The grid, not the league, separates the datasets.** On rounded Bundesliga data the
  SoccerTrack model is within 3% of a model trained on that data (1.009 against 0.980), though
  it never saw a professional match. As recorded, it is 77% worse (0.891 against 0.504). The
  other direction agrees: scored on SoccerTrack validation, a model trained only on rounded
  Bundesliga matches gets 1.193 (the SoccerTrack model: 1.156), and one trained on them as
  recorded gets 2.577, worse than standing still.
- **The grid costs about half the accuracy.** The same matches, the same 5 Hz model: 0.504 m
  as recorded and 0.980 m rounded. Reading every frame wins part of it back (last table).
- **Reading every frame transfers.** The new final model, trained on SoccerTrack only, scores
  0.892 on rounded Bundesliga data (0.985 with no other players). That is better than the 5 Hz
  model trained on that data (0.980), and 26% below the fitted line. On the data as recorded it
  scores 0.824.
- **Rounded Bundesliga matches are useful extra training data.** Adding the five training
  matches to the new final recipe lowers SoccerTrack validation error from 1.052 to 1.043 and
  test error from 1.275 to 1.265 (1 seed). With 4 s of history as well: 1.031 and 1.260. In the
  quick-test recipe the rounded matches take 1.087 to 1.067; the same matches as recorded help
  less (1.079).

How close a match is the second dataset? The pitch is 105 m by 68 m in all seven matches, the
frame rate is the same, and both track all 22 players and the ball. Rounded to the grid, players
change cell about as often as in SoccerTrack: x moves by more than 0.5 m in 24% of 0.2 s steps,
against 26%. Two things differ and are not corrected:

- **The ball events are sparser.** The Bundesliga files list 665 ball events a half against
  1,069 in SoccerTrack, from a different event catalogue, placed by timestamp. The held ball is
  therefore older on average. Which event types count as ball events was my choice.
- **SoccerTrack players cover more ground.** 3.78 m in 2 s against 3.47 m over all matches, and
  the gap is wider in the validation matches (standing still scores 2.278 against 1.858).

So SoccerTrack stays the harder dataset even after rounding: the fitted line scores 1.461 on
its validation matches and 1.207 on the rounded Bundesliga ones. "The grid separates the
datasets" is a statement about whether a model transfers, not about how hard each dataset is.

Does every frame matter because of the grid? The same matches with and without rounding say
yes (quick-test recipe, everyone):

| Trained and scored on | 5 Hz history | Every frame | Change |
|---|---:|---:|---:|
| SoccerTrack | 1.135 | 1.087 | −4.2% |
| Bundesliga, rounded to the grid | 0.966 | 0.911 | −5.7% |
| Bundesliga, as recorded | 0.499 | 0.491 | −1.6% |

## 7. Everything else that was tried

Single changes to the quick-test recipe (every frame, 8 epochs, everyone, seed 0; control 1.087):

| Change | Val ADE (m) | Change | Verdict |
|---|---:|---:|---|
| Extra data: 5 rounded Bundesliga matches | 1.067 | −1.9% | Works; kept out of the final recipe so it stays SoccerTrack-only (section 6) |
| 4 s of history | 1.074 | −1.2% | Works, for 45% more time (section 3) |
| 256 units instead of 128 | 1.075 | −1.1% | Works, for 1.9× the time; not kept |
| Each frame's movement as an input | 1.079 | −0.8% | Kept |
| Extra data: 5 Bundesliga matches as recorded | 1.079 | −0.8% | Helps less than the rounded version |
| Two-layer history encoder | 1.081 | −0.5% | Too small to keep |
| Four message rounds | 1.082 | −0.5% | Too small to keep |
| Dropout 0.1 | 1.084 | −0.3% | Within noise |
| A training window every 3 frames (5 epochs) | 1.084 | −0.3% | Within noise |
| Running average of the weights (0.999) | 1.087 | 0.0% | No effect |
| Also training on every future frame | 1.090 | +0.3% | Not kept |
| Flipped pitches, at 8 epochs | 1.091 | +0.4% | Needs the longer run: see below |

Flipped pitches and longer training only pay off together. At 5 Hz, 16 epochs of dense windows
without flips stopped improving at epoch 10 (1.128, training loss down to 0.98); with flips the
same run improved to its last epoch (1.109). The first study found mirror flips did not help a
40-epoch run on sparse windows; with dense windows and a cosine schedule they do.

Running several trainings at once on the one GPU was slower than running them in turn, and
training no-graph models on the CPU at the same time slowed the GPU runs by a third.

## 8. Averaging forecasts

Averaging the forecasts of models that differ only in their seed, and of one model over the
pitch's four mirror images, lowers error with no retraining (`scripts/ensemble.py`):

| Everyone graph, validation ADE (m) | One model | + mirror images | 3 seeds | 3 seeds + mirror images |
|---|---:|---:|---:|---:|
| First final model | 1.156 | 1.132 | 1.129 | 1.123 |
| New final model | 1.052 | 1.042 | 1.041 | 1.038 |
| New final model, test | 1.275 | | 1.263 | 1.258 |

The first final model gains 2.3% from three seeds; the new one gains 1.0%, so its forecasts
vary less from seed to seed. These averages cost three or twelve forward passes, and the what-if
and attention analyses use single models, so the headline numbers stay single-model means.

## 9. Demo: move a player

Section 14 of the Colab notebook moves one player in a real moment and shows whose forecast
changes (`figures/followup/what_if.png`, `figures/followup/what_if.gif`). It has three parts:

- a still picture of the notebook's example moment, for the every-frame model and for the
  control that averages its messages;
- an animation that carries the player around a circle of about 6 m, saved in the notebook's
  output;
- sliders to choose the model, the moment, the player and where to put them. These need the
  notebook to be running.

The changes are small next to the pitch, so each arrow is drawn 10 times longer than the change
it shows; colours and numbers are true sizes. Players are moved by whole grid cells. The example
moment reacts more than most: its largest change is 73 cm. The same move on 100 moments (the
ball-nearest player, 5.25 m along the pitch) gives these mean changes in centimetres:

| Distance from the moved player | 0–5 m | 5–10 m | 10–20 m | 20–40 m | 40 m+ |
|---|---:|---:|---:|---:|---:|
| Every-frame model (attention) | 20.7 | 15.2 | 8.6 | 5.1 | 2.8 |
| First final model (attention, 5 Hz) | 19.3 | 15.1 | 8.6 | 3.7 | 2.0 |
| Control (averages its messages) | 4.7 | 4.7 | 4.4 | 3.8 | 2.3 |

## What is in this folder

| File | What |
|---|---|
| `runs/<run name>/` | Settings (`config.json`), best validation scores (`metrics.json`) and every epoch (`log.txt`) of every follow-up run; `model.pt` for the new final model's runs (nine, plus the 2- and 4-neighbour ones) and the two extra-data models |
| `scores_val.json`, `scores_test.json` | The new final model's nine runs and the simple baselines on validation and test |
| `scores_test_extras.json` | Test scores, also taken once, of the 2- and 4-neighbour runs and the two extra-data models |
| `ensemble_*.json` | Averages of the three everyone-graph seeds, with and without mirror images |
| `error_by_step.json` | Error at every 0.2 s up to 5 s, baselines and models |
| `subsets.json`, `what_if_summary.json`, `attention_weights.json`, `attention_example.json` | The first study's analyses repeated on the new final model (seed 0) |
| `datasets.json`, `second_dataset/` | Scores on the DFL validation matches, and of DFL-trained models on SoccerTrack validation |

Figures are in `figures/followup/`, drawn by `scripts/figures_followup.py` from these files.

## Reproduce

```bash
uv sync
uv run python scripts/train.py --neighbors all --loss distance --hidden-size 128 --rounds 3 \
    --aggregation attention --stride 5 --epochs 16 --schedule cosine --observed 46 \
    --history-every 1 --velocity-inputs --mirror --swap-ends --seed 0   # the new final model
uv run python scripts/results.py results/followup/runs   # every run's validation scores
uv run python scripts/figures_followup.py                # the figures
```

A run of the new final model takes about 10 minutes on an RTX 4070 SUPER (6 for no other
players) and about 8 GB of memory. `scripts/train.py` now uses CUDA when it is there. Running
several trainings at once on one GPU was slower than running them one after another.

## Code changes

Every new setting defaults to the first study's behaviour, and the saved checkpoints in
`results/runs/` still reproduce their saved validation scores exactly.

- `src/soccer_forecast/data.py`: `cut_window` takes the history length, its sampling
  (`history_every`), the forecast length and denser training windows (`stride`). "Now" and the
  rule for keeping a window never change, so every setting is scored on the same windows and
  players. DFL match lists.
- `src/soccer_forecast/graphs.py`: `swap_ends` (end-to-end flip with the teams swapped),
  `window_settings`; `mirror` no longer copies tensors it does not change.
- `src/soccer_forecast/model.py`: `Forecaster` takes the forecast length, movement inputs, the
  history rate, a deeper history encoder, dropout and a choice of message layer
  (`LibraryMessages` wraps GATv2Conv, TransformerConv, GINEConv and SAGEConv). `build_model`
  creates a model from a run's `config.json`.
- `scripts/train.py`: the settings above, `--schedule`, `--average`, `--data`, `--output-dir`,
  `--device`; writes each epoch to `log.txt`. Four settings are implemented but were not used
  in any run: `--weight-decay`, `--clip`, `--residual line`, `--decode steps`.
- New scripts: `ensemble.py`, `error_by_step.py`, `prepare_dfl.py`, `figures_followup.py`.
- `evaluate.py`, `what_if.py`, `attention.py`, `subsets.py`, `results.py`: read runs from any
  folder and honour each run's window settings; `what_if.py` uses the GPU when there is one.
- Tests: 59 pass (37 before). One existing test asserted that two forecasts were exactly equal;
  on this machine they differ by about 1e-8 m in most random initialisations, on the untouched
  code too, so it now allows 1e-6 m.

## Cautions

- Validation picks both the settings and each run's best epoch, so validation scores are a
  little optimistic. The test scores are the clean ones, and the new final recipe was scored on
  test once.
- Most single changes were run with one seed. Seeds differ by 0.001–0.003 m, so differences
  under about 0.005 m are not findings. The final recipe has three seeds and the layer
  comparison two.
- The Colab notebook has a new section 13 that builds the every-frame model, loads the new final
  runs from this folder and checks their scores, and a section 14 with the move-a-player demo;
  four earlier cells changed so that each moment also carries every frame. Its sections 1–12,
  the README and every file in `results/` outside this folder still describe the first final
  model. The sliders of section 14 were tested here by calling their function directly; they
  have not been seen running in Colab.
- The DFL results are validation scores; there is no DFL test split.
- All of this is uncommitted in the working tree.
