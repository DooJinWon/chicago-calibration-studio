#!/bin/bash
set -euo pipefail
RUNNER="$(cd "$(dirname "$0")" && pwd)"
PROJECT="${CHICAGO_PROJECT:-$HOME/vivado-mac/2022.2-home/HFT_PART1/multiview_geometry}"
PHOTO="${1:-$HOME/Downloads/alignment_examples_for_jinwond2-2/20261215_090822.jpg}"
AERIAL_DIR="${CHICAGO_AERIAL_DIR:-$HOME/Downloads/chicago_satellite_cache}"
EDGES="${CHICAGO_AERIAL:-$HOME/Downloads/chicago_step5.2nPmtT/global_reference_edges.json}"
PYTHON="${STUDIO_PYTHON:-/private/tmp/multiview-automatic-venv/bin/python}"
PORT="${CHICAGO_REVIEW_PORT:-8016}"
OUTPUT="${CHICAGO_REVIEW_OUTPUT:-$(mktemp -d "$HOME/Downloads/chicago_roof_review.XXXXXX")}"
mkdir -p "$OUTPUT"
if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/" >/dev/null 2>&1; then
  printf 'Port %s is in use. Set CHICAGO_REVIEW_PORT to another local port.\n' "$PORT" >&2
  exit 1
fi
"$PYTHON" -B -u "$RUNNER/review_roof_landmarks.py" "$PROJECT" "$PHOTO" "$AERIAL_DIR" "$EDGES" "$OUTPUT" --port "$PORT" &
APP_PID=$!
trap 'kill "$APP_PID" 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM
for attempt in {1..60}; do
  kill -0 "$APP_PID"
  if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/catalog" >/dev/null 2>&1; then
    open -a Safari "http://127.0.0.1:$PORT/"
    open "$OUTPUT"
    wait "$APP_PID"
    exit
  fi
  sleep 1
done
printf 'The review page did not start. See the error above.\n' >&2
exit 1
