#!/usr/bin/env bash
# Record figures/viewer.gif: three consecutive 2 s forecasts of the final model on a validation
# match, real players next to the model's ghosts (and the fitted line's, dashed).
# Needs Google Chrome and ffmpeg. Usage: scripts/record_viewer.sh [run folder in outputs/]
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:-neighbors-all_ball-held_hidden-size-128_rounds-3_aggregation-attention_loss-distance_seed-0}
chrome="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
tmp=$(mktemp -d)

uv run python scripts/visualize.py --runs "$run" --seconds 2 --minutes 0.2 --out "$tmp/viewer.html"

frame=0
for window in 0 2 4; do  # forecasts start a second apart, so these follow on from each other
  for step in $(seq 0 0.5 10); do  # 10 samples of 0.2 s: half a sample per frame is 10 fps
    name=$(printf "frame_%03d" "$frame")
    # Show only the legend and the pitch, at this window and forecast time.
    sed -e 's#</style>#h1,.sub,.controls,aside{display:none} body{padding:8px}</style>#' \
        -e "s#</body>#<script>goTo($window); state.step = $step; moveAll();</script></body>#" \
        "$tmp/viewer.html" > "$tmp/$name.html"
    # Chrome sometimes exits non-zero on teardown after writing the screenshot; the file is what counts.
    "$chrome" --headless=new --disable-gpu --hide-scrollbars --user-data-dir="$tmp/profile" \
      --window-size=1000,700 --virtual-time-budget=2000 --timeout=20000 \
      --screenshot="$tmp/$name.png" "file://$tmp/$name.html" 2>/dev/null || true
    frame=$((frame + 1))
  done
done

ffmpeg -loglevel error -y -framerate 10 -i "$tmp/frame_%03d.png" \
  -vf "scale=800:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" \
  -loop 0 figures/viewer.gif
echo "wrote figures/viewer.gif from $frame frames"
