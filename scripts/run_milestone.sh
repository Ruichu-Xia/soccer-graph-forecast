#!/usr/bin/env bash
# Train every version compared in the milestone, one at a time.
set -euo pipefail

for ball in held original; do
  for neighbors in 0 4 all; do
    echo "=== neighbors $neighbors, ball $ball"
    uv run python scripts/train.py --neighbors "$neighbors" --ball "$ball"
  done
done
