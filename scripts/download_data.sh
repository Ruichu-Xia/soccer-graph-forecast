#!/usr/bin/env bash
# Download the SoccerTrack v2 annotations, without video, into data/raw/.
set -euo pipefail

uv run hf download atomscott/soccertrack-v2 --repo-type dataset --revision v1.2 \
  --local-dir data/raw --include "gsr/*" --include "ball/*" --include "bas/*"
