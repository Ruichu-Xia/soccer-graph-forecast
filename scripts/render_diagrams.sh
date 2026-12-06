#!/usr/bin/env bash
# Render each hand-drawn diagram in figures/diagrams/*.svg to figures/<name>.png with Chrome.
# The SVG files are the source; edit them, then rerun this script.
set -euo pipefail
cd "$(dirname "$0")/.."
chrome="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
width=1000
tmp=$(mktemp -d)
for svg in figures/diagrams/*.svg; do
  name=$(basename "$svg" .svg)
  # Page height follows the drawing's aspect ratio: viewBox="X Y W H" (the first one is the svg's).
  read -r vw vh < <(grep -o 'viewBox="[-0-9.]* [-0-9.]* [0-9.]* [0-9.]*"' "$svg" | head -1 \
    | tr -d '"' | awk '{print $3, $4}')
  height=$(awk -v w="$width" -v vw="$vw" -v vh="$vh" 'BEGIN { printf "%d", w * vh / vw + 24 }')
  {
    printf '<!doctype html><html><head><meta charset="utf-8">'
    printf '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&display=swap">'
    printf '<style>html,body{margin:0;background:#fff}svg{display:block;width:%dpx;height:auto;padding:12px 0}</style>' "$width"
    printf '</head><body>'
    cat "$svg"
    printf '</body></html>'
  } > "$tmp/$name.html"
  # Chrome sometimes exits non-zero on teardown after writing the screenshot; the file is what counts.
  "$chrome" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 \
    --user-data-dir="$tmp/profile" --window-size="$width,$height" --virtual-time-budget=3000 --timeout=20000 \
    --screenshot="$PWD/figures/$name.png" "file://$tmp/$name.html" 2>/dev/null || true
  echo "wrote figures/$name.png"
done
