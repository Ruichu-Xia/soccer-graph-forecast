# Forecasting Soccer Player Movement with Graph Neural Networks

How many players does a forecast need, and who reacts when one player moves? A Stanford CS224W project on
[SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2).

Given the last 2 seconds of every player and the ball, the model predicts where each
player will be over the next 2 seconds. We ask which other players a forecast needs (none,
the nearest few, or everyone), and use the trained model for what-if analysis: move one
player and see whose forecasts change.

![Real players and the model's forecasts on a validation match](figures/viewer.gif)

## Results

Average error over the next 2 s (ADE, metres; lower is better). Every choice was made on the
validation matches; the test matches were scored once, after the freeze. Graph models: final
settings, mean of 3 seeds.

| Forecast | Validation (M1, M2) | Test (M7, M9) |
|---|---:|---:|
| Stand still | 2.278 | 2.233 |
| Keep moving (last second's velocity) | 1.573 | 1.841 |
| Fitted straight line | 1.461 | 1.690 |
| Graph model, no other players | 1.297 | 1.506 |
| Graph model, nearest 8 | 1.169 | 1.427 |
| Graph model, everyone | **1.156** | **1.417** |

- The nearest 8 players give 91% of the gain from connecting every player (88% on test).
- Move one player 1 m and the final model's forecasts within 5 m change 2.12 cm, against
  0.43 cm at 20–40 m (5.0×). A mean-aggregation model of the same size spreads the change
  evenly (1.1×), so attention is what makes the reaction local.
- Final model: 128 units, 3 message rounds, GATv2-style attention, distance loss. See
  `figures/` for every chart and `results/` for the numbers behind them.

## Setup

```bash
uv sync
```

The processed data (`data/processed/`, 16 MB) is in the repo; see [data/README.md](data/README.md)
for its source, license and changes. To rebuild it from the raw annotations instead, accept the
dataset terms on Hugging Face, then:

```bash
uv run hf auth login
scripts/download_data.sh                # annotations without video, about 56 GB
uv run python scripts/prepare_data.py  # turn the raw files into data/processed/
```

## Trained models and results

`results/runs/` holds every run's settings (`config.json`) and best validation scores
(`metrics.json`), plus the weights (`model.pt`) of the 15 final runs and the two models the what-if
compares against. The scripts read runs from `outputs/`, so copy them there first:

```bash
mkdir -p outputs && cp -R results/runs/* outputs/
```

`results/` also holds the test scores (`scores_test.json`), error by player group
(`subsets.json`), the what-if summaries (`what_if_summary.json`), and the attention analysis
(`attention_weights.json`, `attention_example.json`).

## Run

```bash
uv run python scripts/evaluate.py  # score the simple baselines (add --runs to score models)
uv run python scripts/train.py --neighbors all --loss distance --hidden-size 128 --rounds 3 \
    --aggregation attention --seed 0  # the final model (about an hour on an M1 Max)
scripts/run_study.sh  # the first model's study: every graph size and ball version, 3 seeds
uv run python scripts/results.py  # each version's scores, averaged over seeds
uv run python scripts/what_if.py --run <run folder> --group player --move 1  # who reacts when one player moves
uv run python scripts/what_if_summary.py  # summarise every saved probe into results/
uv run python scripts/attention.py  # which players the attention model focuses on, by round
uv run python scripts/subsets.py --runs <run folders>  # error by role, ball, speed
uv run python scripts/figures.py  # result charts in figures/, from results/
scripts/render_diagrams.sh  # figures/diagrams/*.svg to PNG (needs Chrome)
uv run python scripts/visualize.py  # compare saved models in outputs/viewer.html
scripts/record_viewer.sh  # figures/viewer.gif (needs Chrome and ffmpeg)
```

Each training run saves its settings, best scores, and model to `outputs/`. `--loss distance`
trains on distance instead of squared distance. `--paths 6` forecasts six paths per player, each
with a score for how likely it is; training updates only the path closest to the real future,
and the forecast is the most likely path. `--mirror` flips half the training batches top to
bottom, which leaves the game unchanged. `--aggregation attention` lets each player weigh the
messages it receives with learned GATv2 scores instead of averaging them. `evaluate.py --split test`
scores the test matches (M7, M9); it was run once, after every choice was frozen on validation.
Scores include travel: how far forecasts go relative to how far players really go (below 1
means cautious). The viewer plays a few minutes of a validation match: each real player moves
along their actual path while each model's ghost of that player follows its forecast. Forecasts
longer than 2 seconds (`--seconds`, default 4) chain the model's 2-second forecasts and feed in
the real ball. Pick up to three runs with `--runs` and the stretch with `--match`, `--half`,
`--start`, and `--minutes`.

The what-if analysis moves each player's observed path (`--group player`) or each whole team's
(`--group team`) by `--move` metres (default 1) in four directions and records how much every
other player's forecast changes, by distance, team, and whether the moved group holds the
player nearest the ball. A player probe takes several hours on a laptop CPU; a team probe
about an hour and a half.

## Layout

```text
src/soccer_forecast/  data.py (read, cut windows, splits) · graphs.py (edges, PyG Data)
                      model.py (baselines, message passing, forecaster) · metrics.py
                      what_if.py (move players) · rollout.py (chain forecasts)
scripts/              one script per job (above)
data/processed/       the processed matches
results/              run settings, scores, checkpoints, and analysis summaries
figures/              charts and diagrams for the write-up (diagrams/ holds the SVG sources)
handoff/              visual guides to the project and the deliverables (open in a browser)
notebooks/            the Colab: the whole pipeline inline, reproducing the results from results/
tests/                pytest
```

## Tests

```bash
uv run pytest
```

## Data credit

SoccerTrack v2 (release v1.2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
paper: [arXiv:2508.01802](https://arxiv.org/abs/2508.01802). See [data/README.md](data/README.md).
