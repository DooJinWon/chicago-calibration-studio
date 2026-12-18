#!/bin/bash
set -euo pipefail
STUDIO="$(cd "$(dirname "$0")" && pwd)"
PROJECT="${STUDIO_TRIAL_PROJECT:-$HOME/vivado-mac/2022.2-home/HFT_PART1/multiview_geometry}"
PHOTOS="${STUDIO_TRIAL_PHOTOS:-$HOME/Downloads/alignment_examples_for_jinwond2-2}"
PYTHON="${STUDIO_PYTHON:-/private/tmp/multiview-automatic-venv/bin/python}"
PORT="${STUDIO_TRIAL_PORT:-8015}"
OUTPUT="$(mktemp -d /private/tmp/chicago-left-trial.XXXXXX)"
if [[ "$#" == 0 ]]; then
  set -- "$PHOTOS"/20261215_090{753,757,806,822,828}.jpg
fi
printf 'Reports: %s\n' "$OUTPUT"
"$PYTHON" -B "$STUDIO/studio.py" "$PROJECT" --port "$PORT" --state "$OUTPUT/reference.json" &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM
for attempt in {1..30}; do
  kill -0 "$SERVER_PID"
  if curl -fsS "http://127.0.0.1:$PORT/api/studio-reference" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
"$PYTHON" -B "$STUDIO/verify.py" --port "$PORT" --fit-current --output "$OUTPUT/baseline-report.json" "$@"
"$PYTHON" -B "$STUDIO/verify.py" --port "$PORT" --fit-json "$STUDIO/left_reference_trial_annotations.json" --output "$OUTPUT/left-trial-report.json" "$@"
"$PYTHON" -B "$STUDIO/audit_building_features.py" "$PROJECT" "$OUTPUT" "$@"
open "$OUTPUT"
if [[ "${STUDIO_TRIAL_OPEN:-1}" == 1 ]]; then
  open -a Safari "http://127.0.0.1:$PORT/"
  wait "$SERVER_PID"
fi
