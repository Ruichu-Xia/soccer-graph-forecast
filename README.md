# Soccer Graph Forecast

Forecasting soccer player movement with graph neural networks on
[SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2).

Given the last 2 seconds of every player and the ball, the model predicts where each
player will be over the next 2 seconds. We compare models where each player gets
messages only from nearby players against models where each player hears from everyone.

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
uv run python scripts/evaluate.py  # score the simple baselines
uv run python scripts/train.py --neighbors 4 --ball held  # train one version
scripts/run_milestone.sh  # train every version in the milestone
```

Each training run saves its settings, best scores, and model to `outputs/`.

## Tests

```bash
uv run pytest
```
