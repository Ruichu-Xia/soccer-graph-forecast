# Who acts next: actions added to the position model (10 Dec 2026)

The position model says where each player will be over the next 2 s. This adds three outputs,
read from the same network: **who** makes the next action on the ball within those 2 s (or
nobody), **what** it is, and **when**. There is also a first forecast of the ball, and a first
simulator that rolls a moment forward on these outputs to ask "what if a player had been
somewhere else".

Only SoccerTrack v2 is used. Every number is from the validation matches (M1, M2). The test
matches (M7, M9) were not scored for the new outputs. Nothing from the earlier studies was
changed; everything new is in this folder and in `figures/actions/`.

## The short version

How often the next player on the ball is named correctly, over the 6,327 validation moments
with an action in the next 2 s (58% of all moments), and the position error of the same model:

| | Next player named | Right after a pass or cross | Position error (m) |
|---|---:|---:|---:|
| Rule: the player nearest the held ball | 27.2% | 0.4% | |
| Rule: the same player as the latest event | 35.0% | 0.3% | |
| Rule: best guess from the latest event | 44.7% | 19.1% | |
| Final position model, frozen, new outputs added | 57.7% | 51.6% | 1.0521 (unchanged) |
| The same, also told the latest event | 71.7% | 60.6% | 1.0521 (unchanged) |
| The same, with two message rounds of its own | 75.8% | 66.5% | 1.0521 (unchanged) |
| Trained on positions and actions together (3 seeds) | 78.9% | 71.3% | 1.0519 ± 0.0054 |

The saved position model itself scores 1.0518 ± 0.0007 m over the same 3 seeds.

- **The saved final model already knows most of it.** With its weights frozen and only small
  output heads trained, the next player is named 57.7% of the time, against 44.7% for the best
  rule. Its position forecasts are untouched.
- **The gain is in finding the receiver.** Right after a pass the best rule is right 19% of the
  time, and more than half of the moments with an action follow a pass. The models are right 52%
  to 71%.
- **The graph matters far more here than for positions.** Trained together, a model with no other
  players names the next player 59.6% of the time; with the nearest 8, 78.4%; with everyone, 78.9%.
  Right after a pass it is 38.4% against 71.3%. For positions the same step is worth 13%.
- **Training on both tasks together gives the best actions and leaves position accuracy where
  it was, if actions are weighted lightly.** With the action loss counted at a tenth, the next
  player is named 78.9% of the time (3 seeds, 78.8 to 78.9) and the position error is 1.0519 ±
  0.0054 m, against 1.0518 ± 0.0007 m for positions only. Counted in full, the position error rises
  to 1.107 m.
- **What and when:** the action is right 83% of the time (a rule that knows the latest
  event: 78.4%), and its time is off by 0.41 s on average (always guessing the usual
  time: 0.74 s).
- **Ball, first attempt:** average error 5.6 m over 2 s when trained together with the rest, and
  6.6 m from the frozen model, against 14.5 m for "the ball stays where the model last saw it".

- **A first what-if simulation:** rolled forward on its own output, the model stays useful for
  about 4 seconds (4.7 m from the real positions, against 7.2 m if nobody moved) and then fades.
  Moving the player it expects to act next 8 m away takes a third off their chance, and in the
  simulation another player then acts first in 30% of moments; moving a far player changes next
  to nothing. A change can also last ("stands still") or remove a player. A picture and a
  replay of one such what-if are in `figures/actions/`.

The chart: `figures/actions/who_acts_next.png`. Four example moments from the model trained on
all three together, chosen by position in the list and not by hand: `figures/actions/examples.png`.

## 1. The task and the labels

For each moment (the same windows as the position model, one a second on validation), the target
is the **first action a player makes strictly after "now" and within the 2 s forecast**:

- **who**: one of the players on the pitch, or nobody (42% of moments);
- **what**: one of five actions;
- **when**: which of the ten 0.2 s steps.

An event exactly at "now" has already happened. It is an input (the held ball sits there), never
a target.

| Action | SoccerTrack classes | Events (10 matches) |
|---|---|---:|
| pass | PASS, HIGH PASS, THROW IN, FREE KICK, HEADER | 11,038 |
| takes the ball | DRIVE (a player starts moving with the ball) | 8,255 |
| wins the ball | PLAYER SUCCESSFUL TACKLE, BALL PLAYER BLOCK | 660 |
| cross | CROSS | 394 |
| shot | SHOT, GOAL (GOAL marks the shot that scored, not the goal line) | 310 |

`OUT` (771 events) is not a player's action and is never a target.

**Tying events to players.** Each event names a player id, but the processed tracking files have
no ids. `scripts/prepare_actions.py` first lets every event vote for the nearest player of the
acting team, so each track gets the id that most of its events carry, and then labels every event
through that table. The labelled player is also the nearest one for 96-97% of passes and takes,
but only 84-85% of tackles, blocks and shots, where the ball is often not at the player's feet.
"Nearest player" alone would mislabel those.

**Checks on the labels.** The raw event frames match the processed `event_frames` in all 20
halves (an off-by-one there would let the future leak in). Event times line up with the tracking
to within about 0.1 s: the named player is closest to the event's position at the event's frame,
not before or after.

## 2. The new outputs

Each player's final state from the network (after the ball and the message rounds) feeds four
small networks (`ActionHeads` in `src/soccer_forecast/actions.py`):

- **who**: one score per player, and one for "nobody" from the average of all states. A softmax
  over a moment's players and "nobody" gives the chances.
- **what** and **when**: read from a player's state: what that player would do, and in which step.

Options:

- **Told the latest event** (`--last-touch`): the heads also get whether this player made the
  latest event, what kind it was, and how long ago. Only the heads see this, not the position
  model. The held ball already comes from the same events, so it tells nothing about the future.
- **Message rounds of its own** (`--rounds 2`): before the heads read them, the players' states
  go through two more rounds of messages that belong to the heads. The position model's own
  states are only read.

Two ways to train (`scripts/train_heads.py`):

- **Frozen** (`--base RUN`): the saved model is not trained. About 3 minutes. Its position
  forecasts cannot change, and the script stops if its validation error differs from the saved
  one.
- **Together** (`--joint`): a fresh model with the same settings learns positions and actions at
  once, with the action loss multiplied by `--action-weight`. About 12 minutes.

## 3. Results

### 3.1 Who acts next

How often the next player on the ball is named (the highest score among the players), in % of the
6,327 validation moments with an action in the next 2 s. "In the top 3" counts the real player
among the three highest scores. 3,375 of these moments come after a pass or cross, 2,408 after a
player takes the ball, 544 after anything else.

| | All moments with an action | In the top 3 | After a pass or cross | After a player takes the ball | After anything else | Position error (m) |
|---|---:|---:|---:|---:|---:|---:|
| Rule: the player nearest the held ball | 27.2 | | 0.4 | 62.1 | 38.2 | |
| Rule: the same player as the latest event | 35.0 | | 0.3 | 88.9 | 11.6 | |
| Rule: best guess from the latest event | 44.7 | | 19.1 | 88.9 | 7.9 | |
| Final position model, frozen, new outputs added | 57.7 | 85.4 | 51.6 | 67.4 | 52.8 | 1.0521 |
| The same, also told the latest event | 71.7 | 89.5 | 60.6 | 89.5 | 61.9 | 1.0521 |
| The same, with two message rounds of its own | 75.8 | 92.0 | 66.5 | 90.1 | 69.5 | 1.0521 |
| Trained on positions and actions together (3 seeds) | 78.9 ± 0.1 | 93.2 ± 0.3 | 71.3 ± 0.3 | 90.3 ± 0.4 | 74.8 ± 0.9 | 1.0519 ± 0.0054 |
| Trained together with equal weight on actions | 78.0 | 93.0 | 70.0 | 90.0 | 73.5 | 1.1074 |

- **After a player takes the ball,** that player nearly always acts next (88.9%). Every version
  that is told the latest event matches this (89.5% to 90.3%). The frozen model without that
  input reaches 67.4%: it cannot see who has the ball.
- **After a pass** the rules have little to go on (19.1%). This is where the models earn their
  keep: 51.6% from the frozen position model, 71.3% when trained together.
- **Nearer actions are easier:** trained together, the model names the player 83.1% of the time
  when the action comes within 0.4 s, 79.7% at 0.4 to 1 s ahead and 75.1% at 1 to 2 s ahead (best
  rule: 47.3%, 46.4%, 41.2%).

### 3.2 The graph

The same scores when each player is connected to no other players, the nearest 8, or everyone.
"Frozen" reads the new outputs from the saved position model for that graph; "trained together"
trains a fresh model on both tasks (mean of 3 seeds for everyone, 1 seed otherwise). Told the
latest event in every column but the first.

| Each player is connected to | Frozen, not told | Frozen | Trained together | Frozen, after a pass | Trained together, after a pass |
|---|---:|---:|---:|---:|---:|
| No other players | 31.9 | 53.6 | 59.6 | 29.4 | 38.4 |
| Nearest 8 | 55.4 | 70.5 | 78.4 | 59.2 | 70.6 |
| Everyone | 57.7 | 71.7 | 78.9 | 60.6 | 71.3 |

- For positions, connecting everyone lowers the error by 13% (1.204 to 1.052 m). For naming the
  next player it adds 19 points when trained together (59.6% to 78.9%), and 33 points right after
  a pass (38.4% to 71.3%). Who receives a pass depends on where everyone else is.
- The nearest 8 give almost all of it (78.4% of 78.9%), as they did for positions.
- With no other players, each player's score sees only that player and the ball. That is enough
  when the player who has the ball acts next, but not for finding a receiver.

The chart of this table: `figures/actions/who_acts_next.png`.

### 3.3 Training together, and how much the action loss counts

| | Next player named (%) | Position error (m) |
|---|---:|---:|
| Positions only (the saved final model, 3 seeds) | | 1.0518 ± 0.0007 |
| Frozen position model, heads with rounds of their own | 75.8 | 1.0521 (unchanged) |
| Trained together, action loss × 0.1 (3 seeds) | 78.9 ± 0.1 | 1.0519 ± 0.0054 |
| Trained together, action loss × 1 | 78.0 | 1.1074 |

- **Counted in full, the action loss costs 5% in position error** (1.107 against 1.052 m).
- **Counted at a tenth,** the next player is named just as often (78.9%) and the position error is
  the same on average as for positions only. The seeds give 1.0477, 1.0502, 1.0579 m, against
  1.0521, 1.0509, 1.0523 m for the positions-only model with the same seeds, so it varies more from
  seed to seed.
- With the other graphs the position error also stays close: 1.2053 against 1.2038 m with no
  other players, 1.0709 against 1.0684 m with the nearest 8 (1 seed each).
- If the position forecasts must not move at all, the frozen model with rounds of its own gives
  75.8% and exactly the saved position error.

### 3.4 What and when

"What" and "when" are read from the real next player's state, so they are scored separately from
"who". "Who and what both right" needs the model to name the player and the action.

| | What is right | Who and what both right | When is off by | "Something happens" or not is right |
|---|---:|---:|---:|---:|
| Simple rule | 78.4 | | 0.74 s | 58.0 |
| Final position model, frozen, new outputs added | 74.8 | 46.5 | 0.50 s | 70.2 |
| The same, also told the latest event | 81.2 | 62.6 | 0.47 s | 75.2 |
| The same, with two message rounds of its own | 81.4 | 65.8 | 0.43 s | 76.3 |
| Trained on positions and actions together | 82.8 ± 0.2 | 68.9 ± 0.1 | 0.41 s | 77.0 ± 0.5 |
| Trained together with equal weight on actions | 82.7 | 68.1 | 0.42 s | 76.8 |

By action, for the model trained together (mean of 3 seeds). "Found" is the share of real
actions of that kind the model names; "right when named" is how often it is right when it names
that kind.

| Action | Validation moments | Found | Right when named |
|---|---:|---:|---:|
| pass | 3440 | 87.1 ± 0.2 | 86.1 ± 0.2 |
| cross | 165 | 55.8 ± 2.4 | 74.0 ± 1.3 |
| shot | 84 | 46.4 ± 1.2 | 41.6 ± 2.5 |
| takes the ball | 2494 | 83.2 ± 0.3 | 82.2 ± 0.4 |
| wins the ball | 144 | 27.8 ± 0.7 | 37.7 ± 2.8 |

Passes and takes are found well. Crosses, shots and "wins the ball" are rare and found about half
the time or less.

### 3.5 The ball, a first attempt

`BallHead` forecasts the ball as **one candidate path toward each player, plus "stays"**. The
candidate toward a player starts where the model last saw the ball and, at each step, is a
learned share of the way to where that player is forecast to be. Each candidate gets a score.
Only the candidate closest to the real ball is trained, and the scores learn to pick it, so the
forecast commits to one player instead of drifting between two. The comparison reads the ball's
movement straight from the moment's pooled state.

Average distance from the real ball over the 2 s, on the 8,514 validation moments where play is
on (78%):

| | Frozen model: average error (m) | after 2 s (m) | Trained together: average error (m) | after 2 s (m) |
|---|---:|---:|---:|---:|
| The ball stays where the model last saw it | 14.48 | 18.29 | 14.48 | 18.29 |
| Read straight from the moment's pooled state | 6.90 | 9.48 | 5.35 | 8.09 |
| Candidate paths: the one the model picks | 6.55 | 9.56 | 5.60 | 8.59 |
| Candidate paths: the closest one (needs the real ball, so optimistic) | 3.16 | 4.70 | 2.93 | 4.35 |

"Trained together" is one model trained on positions, actions and the ball at once (1 seed).

- Both forecasts more than halve the error of "the ball stays", and training the ball together
  with positions and actions takes about another metre off.
- The candidate paths are about as good on average as the plain read-out: a little better from
  the frozen model, a little worse when trained together. Their strength is that the right
  candidate is usually there (about 3 m if it could be picked every time); the model picks it 37%
  of the time (frozen) and 40% (trained together).
- Adding the ball to the joint training left the other outputs where they were: the next player
  is named 79.3% of the time and the position error is 1.0539 m.
- On SoccerTrack the ball is drawn between events, so these numbers mostly measure "who acts next
  and when". The Bundesliga matches, with a measured ball, are the real test.

## 4. A first what-if simulation

The model forecasts 2 s. `src/soccer_forecast/simulate.py` rolls a moment further forward on the
model's own output, by repeating three things:

1. **Look.** Run the model on the last 2 s: each player's path, who acts on the ball next (or
   nobody), in which step, and what they do.
2. **Move.** Every player follows their forecast path until that action, or for one second if
   no action comes sooner.
3. **Act.** At the action the ball is at that player, who becomes "the latest event" the next
   look is told about. The ball cannot jump: an action is put off while the ball would have
   had to travel faster than 23 m/s from where it was last touched. Between two events the
   recorded ball is faster than that after only 1% of the passes, crosses and shots in the
   training matches.

Nothing recorded after the starting moment is read. What the model is shown keeps the form it was
trained on: positions rounded to the recording's grid, and a ball that runs in straight lines
between the spots where it was touched and then stays at the last one.

### 4.1 How fast it drifts from what really happened

1,088 validation moments, one every 10 s, each rolled forward 10 s
(`scripts/simulation_drift.py`). Average distance between each player's simulated and real
position, in metres:

| Seconds ahead | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|
| Simulated, most likely actions | 2.03 | 4.65 | 7.38 | 9.93 | 12.12 |
| Simulated, actions drawn by their chances | 2.01 | 4.58 | 7.20 | 9.66 | 11.81 |
| Players simulated, real ball and events known | 1.97 | 4.49 | 7.12 | 9.62 | 11.84 |
| Fitted straight line | 2.71 | 6.31 | 10.27 | 14.39 | 18.48 |
| Nobody moves | 3.99 | 7.22 | 9.92 | 12.18 | 14.03 |
| Simulated is closer than nobody moving by | 49% | 36% | 26% | 18% | 14% |
| Distance simulated players cover, share of real | 84% | 79% | 73% | 69% | 66% |
| A model with three paths per player, most likely path | 2.36 | 5.55 | 8.92 | 12.09 | 14.76 |
| Distance its players cover, share of real | 100% | 105% | 108% | 109% | 110% |

- **It is useful for about 4 seconds.** After 4 s a simulated player is 4.7 m from where
  they really went, 36% closer than if nobody had moved. After 10 s it is 12.1 m and only
  14% closer.
- **Guessing the ball costs little.** Knowing the real ball and events improves the players'
  positions by 0.06 m at 2 s and 0.28 m at 10 s. The limit is the position forecast itself.
- **Simulated play slows down.** Each forecast is the most likely path, which is a cautious
  average, and that compounds: simulated players cover 84% of the real distance after 2 s
  and 66% after 10 s. A simulation also has fewer actions: 2.9 per 10 s against 3.8
  in the recording.
- **The ball's speed limit rarely bites.** In these simulations it puts off 2 actions in
  1,088 runs of 10 s: the model seldom asks for a ball that could not have arrived.
- **The slowing can be traded for accuracy.** A model trained to give each player three possible
  paths (`--paths 3`), following the most likely one, covers 100% to 110% of the real distance,
  but is further from the real positions: 5.5 m after 4 s instead of 4.7 m. It names the next
  player just as often. The what-ifs below use the single-path model.

### 4.2 What if a player had been somewhere else

**Across all moments, at the moment itself.** In each of the 3,375 validation moments right
after a pass, the player the model thinks most likely to act next was moved
(`scripts/what_if_actions.py`). Their last 2 s keep their shape; only where they are changes. As
recorded, the model gives that player a 65.5% chance.

| Moved by | Away from where the ball was last seen: their chance | the model's first choice changes | Toward it: their chance | first choice changes | Check, the player furthest from the ball moved instead: chance | first choice changes |
|---|---:|---:|---:|---:|---:|---:|
| 2 m | 62.1% | 10% | 64.3% | 8% | 65.4% | 0.1% |
| 4 m | 56.4% | 21% | 59.1% | 18% | 65.3% | 0.4% |
| 8 m | 43.8% | 36% | 43.0% | 40% | 64.9% | 0.8% |
| 12 m | 33.6% | 49% | 28.5% | 59% | 64.2% | 1.3% |
| 16 m | 25.8% | 58% | 19.1% | 72% | 63.2% | 2.0% |

The further the expected player is moved, the more the model's expectation shifts, and moving a
player far from the ball changes next to nothing.

**Across many moments, played forward.** 675 of those moments (every fifth), each simulated
4 s as recorded and with that player changed in three ways: starting 8 m further from the
ball; standing still for the whole 4 s (a change that lasts, made with a script the simulated
player must follow); and not being on the pitch at all.

| Who makes the first action in the simulation | As recorded | Starts 8 m further away | Stands still | Not on the pitch |
|---|---:|---:|---:|---:|
| The expected player | 85% | 59% | 85% | |
| Another player | 6% | 30% | 5% | 72% |
| Nobody within 4 s | 8% | 11% | 9% | 28% |

- Starting further away, the expected player loses the first action to someone else in 30% of
  moments, and when they still make it, it is 0.5 s later on average.
- Standing still changes almost nothing. That is partly a limit of the simulator: its ball goes
  to whoever the model names, so a pass cannot roll past a player who has stopped.
- Taken off the pitch, another player makes the first action in 72% of moments and nobody
  does within 4 s in 28%.

**One moment, played forward.** The third of the four example moments
(`figures/actions/what_if.png` for the moment itself, `figures/actions/what_if_replay.gif` for
the 4 s after it, beside what really happened):

- At the moment itself, with the expected player 8 m further from the ball, their chance of
  acting next falls from 56% to 14%, and a teammate's rises from 18% to 40%.
- As recorded, the simulation has that player take the ball after 2.0 s. Starting further
  away, after 2.4 s. Standing still, after 1.8 s.
- Not on the pitch, a teammate takes the ball after 1.6 s instead. Over 50 runs with drawn
  actions the ball ends with that teammate in 39.

The same changes in all four example moments (the first action in the simulation):

| Example | That player's chance, recorded | As recorded | Starts 8 m further away | Stands still | Not on the pitch |
|---|---:|---|---|---|---|
| 1 | 94% | takes the ball after 0.2 s | takes it after 0.8 s | takes it after 0.2 s | another player takes it after 0.2 s |
| 2 | 99% | passes after 0.2 s | takes the ball after 0.8 s | passes after 0.2 s | another player takes it after 1.0 s |
| 3 | 56% | takes the ball after 2.0 s | takes it after 2.4 s | takes it after 1.8 s | another player takes it after 1.6 s |
| 4 | 78% | passes after 1.8 s | takes the ball after 2.0 s | takes the ball after 1.8 s | another player takes it after 1.2 s |

### 4.3 The replay page

`demo/what_if_replay.html` plays seven such moments in a 3D view that can be turned: the
simulated players, the real ones as faint discs, the ball, the actions on a timeline, and who the
model expects to act next. Buttons switch between the moments and between five versions of each:
left alone, starting 8 m further away, standing still, not on the pitch, and closed down by the
nearest opponent, who runs straight at the player at 6 m/s. The moments are evenly spaced
through the list of validation moments after a pass, not hand-picked.

```bash
uv run python scripts/export_replay.py     # writes demo/clips.json and demo/index.html
python -m http.server --directory demo     # then open http://localhost:8000
```

**What this is and is not.** It shows a plausible continuation under the model, and how the
model's expectations shift when a player is moved. Nothing can check it against what would really
have happened. The simulated ball has a speed limit but no other physics: it goes in a straight
line to whoever the model says takes it next, and nothing can block it on the way.


## 5. Limits

- **Validation only.** Each version of the heads was trained in one setting, and the action
  weight was tried at two values, all judged on the validation matches. The test matches have not
  been scored for
  the new outputs.
- **Rare actions are weak.** Shots and "wins the ball" have about a hundred validation moments
  each and are mostly missed.
- **The labels are not perfect.** 3-4% of passes and takes, and about 15% of tackles, blocks and
  shots, are labelled on a player who is not the nearest one. Either can be the wrong one.
- **SoccerTrack's ball is drawn, not measured.** Between events the released ball track is a
  straight line to the next event, so a ball forecast here mostly measures "who acts next and
  when". Moments where play is stopped (after OUT or GOAL, 22% of moments) are left out of the
  ball scores.
- **"Told the latest event" needs the events.** In these files they are annotations. A live
  system would need to detect them.
- **With no other players, one thing still looks at everyone:** the "nobody" score reads the
  average of all players' states. No player's own score can see another player.

## 6. Reproduce

```bash
uv run python scripts/prepare_actions.py        # needs data/raw/bas/ from SoccerTrack v2
BASE=results/followup/runs/neighbors-all_ball-held_epochs-16_hidden-size-128_rounds-3_aggregation-attention_loss-distance_mirror-True_observed-46_history-every-1_stride-5_schedule-cosine_velocity-inputs-True_swap-ends-True_seed-0
uv run python scripts/train_heads.py --base "$BASE" --name heads_all
uv run python scripts/train_heads.py --base "$BASE" --name heads_all_touch --last-touch
uv run python scripts/train_heads.py --base "$BASE" --name heads_all_touch_r2 --last-touch --rounds 2
uv run python scripts/train_heads.py --base "$BASE" --name heads_all_touch_ball --last-touch --ball
uv run python scripts/train_heads.py --base "$BASE" --name joint_all_touch_w01 --last-touch --joint --action-weight 0.1
uv run python scripts/train_heads.py --base "$BASE" --name joint_all_touch_w01_ball --last-touch --joint --action-weight 0.1 --ball
uv run python scripts/action_examples.py --run outputs/actions/joint_all_touch_w01_ball
uv run python scripts/simulation_drift.py --run outputs/actions/joint_all_touch_w01 --every 10
uv run python scripts/train_heads.py --base "$BASE" --name joint_all_touch_w01_p3 --last-touch --joint --action-weight 0.1 --paths 3
uv run python scripts/simulation_drift.py --run outputs/actions/joint_all_touch_w01_p3 --every 10 --out simulation_paths.json
uv run python scripts/what_if_actions.py --run outputs/actions/joint_all_touch_w01_ball
uv run python scripts/figures_actions.py outputs/actions
```

For the other graphs, change `neighbors-all` in `BASE` to `neighbors-0` or `neighbors-8`; for the
other seeds, change `seed-0` and add `--seed`. Runs are written to `outputs/actions/`; the ones
reported here are copied to `results/actions/runs/` with their settings, scores, log and trained
heads. The trained model itself is kept for three joint runs only: positions and actions, the
one with the ball, and the one with three paths per player.
The label files in `data/processed/actions/` are not in the repository: they derive from
SoccerTrack's event files, which need access approval on Hugging Face.

## 7. What comes next

The same outputs on the Bundesliga matches, where the ball is measured. Three things were measured
for that step and are not yet fixed:

- Bundesliga event times are wrong by a different amount in each half, from about 2 s early to
  1 s late, so each half needs one shift and each event a snap to the frame where the ball is at
  that player's feet.
- The Bundesliga files have no "takes the ball" events. 97% of passes name who got the ball, and
  the frame where it arrives can be found for 93% of completed passes.
- The ball is out of play in 32-59% of frames; the raw files carry an in-play flag.

The follow-up study held the Bundesliga ball at the stamped event times, so its Bundesliga-only
numbers carry that clock error. Every SoccerTrack number is unaffected.
