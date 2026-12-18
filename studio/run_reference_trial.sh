#!/bin/bash
set -euo pipefail
STUDIO="$(cd "$(dirname "$0")" && pwd)"
PROJECT="${1:-$HOME/vivado-mac/2022.2-home/HFT_PART1/multiview_geometry}"
PYTHON="${STUDIO_PYTHON:-/private/tmp/multiview-automatic-venv/bin/python}"
PORT="${STUDIO_TRIAL_PORT:-8014}"
OUTPUT="$(mktemp -d /private/tmp/chicago-reference-trial.XXXXXX)"
"$PYTHON" -B "$STUDIO/studio.py" "$PROJECT" --port "$PORT" --state "$OUTPUT/reference.json" &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM
for attempt in {1..30}; do
  kill -0 "$SERVER_PID"
  if curl -fsS "http://127.0.0.1:$PORT/api/studio-reference" > "$OUTPUT/baseline.json" 2>/dev/null; then
    break
  fi
  sleep 1
done
"$PYTHON" -B "$STUDIO/verify.py" --port "$PORT" --fit-current --output "$OUTPUT/baseline-report.json"
"$PYTHON" -B "$STUDIO/verify.py" --port "$PORT" --fit-json "$STUDIO/reference_trial_annotations.json" --output "$OUTPUT/trial-report.json"
printf '\nReports: %s\n' "$OUTPUT"
if [[ "${STUDIO_TRIAL_OPEN:-1}" == 1 ]]; then
  open -a Safari "http://127.0.0.1:$PORT/"
  wait "$SERVER_PID"
fi
