#!/usr/bin/env bash
# Train the graph-size study (held ball) and the ball comparison, three seeds each.
# Seeds are the outer loop, so every version has a first seed before any has a second.
set -euo pipefail

for seed in 0 1 2; do
  for neighbors in 0 2 4 8 all; do
    echo "=== neighbors $neighbors, ball held, seed $seed"
    uv run python scripts/train.py --neighbors "$neighbors" --ball held --seed "$seed"
  done
  for neighbors in 0 4 all; do
    echo "=== neighbors $neighbors, ball original, seed $seed"
    uv run python scripts/train.py --neighbors "$neighbors" --ball original --seed "$seed"
  done
done
