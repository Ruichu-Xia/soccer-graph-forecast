# Soccer Graph Forecast

Forecasting soccer player movement with graph neural networks on
[SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2).

Given the last 2 seconds of every player and the ball, the model predicts where each
player will be over the next 2 seconds. We ask which other players a forecast needs (none,
the nearest few, or everyone), and use the trained model for what-if analysis: move one
player and see whose forecasts change.

## Setup

```bash
uv sync
```

## Data

Accept the dataset terms on Hugging Face, then log in and download the annotations
(no video, about 56 GB):

```bash
uv run hf auth login
scripts/download_data.sh
uv run python scripts/prepare_data.py  # turn the raw files into data/processed/
```

## Run

```bash
uv run python scripts/evaluate.py  # score the simple baselines (add --runs to score models)
uv run python scripts/train.py --neighbors 4 --ball held  # train one version
scripts/run_study.sh  # train every graph size and ball version with 3 seeds
uv run python scripts/results.py  # each version's scores, averaged over seeds
uv run python scripts/visualize.py  # compare saved models in outputs/viewer.html
uv run python scripts/what_if.py --run neighbors-all_ball-held_seed-0  # who reacts to whom
uv run python scripts/subsets.py --runs neighbors-all_ball-held_seed-0  # error by role, ball, speed
```

Each training run saves its settings, best scores, and model to `outputs/`. `--loss distance`
trains on distance instead of squared distance. `--paths 6` forecasts six paths per player, each
with a score for how likely it is; training updates only the path closest to the real future,
and the forecast is the most likely path. `--mirror` flips half the training batches top to
bottom, which leaves the game unchanged. `--aggregation attention` lets each player weigh the
messages it hears with learned GATv2 scores instead of averaging them. `evaluate.py --split test`
scores the test matches (M7, M9); run it once, after every choice is frozen on validation.
Scores include travel: how far forecasts go relative
to how far players really go (below 1 means cautious). The viewer plays
a few minutes of a validation match: each real player moves along their actual path while each
model's ghost of that player follows its forecast. Forecasts longer than 2 seconds (`--seconds`,
default 4) chain the model's 2-second forecasts and feed in the real ball. Pick up to three runs
with `--runs` and the stretch with `--match`, `--half`, `--start`, and `--minutes`.

The what-if analysis moves each player's observed path (`--group player`) or each whole team's
(`--group team`) by `--move` metres (default 1) in four directions and records how much every
other player's forecast changes, by distance, team, and whether the moved group holds the
player nearest the ball.

## Tests

```bash
uv run pytest
```
