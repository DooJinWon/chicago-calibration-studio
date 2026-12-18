#!/bin/bash
set -euo pipefail
RUNNER="$(cd "$(dirname "$0")" && pwd)"
PROJECT="${CHICAGO_PROJECT:-$HOME/vivado-mac/2022.2-home/HFT_PART1/multiview_geometry}"
PHOTOS="${CHICAGO_PHOTOS:-$HOME/Downloads/alignment_examples_for_jinwond2-2}"
STEP16="${CHICAGO_STEP16:-$HOME/Downloads/chicago_step16.PxptkI/expanded_features.py}"
AERIAL="${CHICAGO_AERIAL:-$HOME/Downloads/chicago_step5.2nPmtT/global_reference_edges.json}"
PYTHON="${STUDIO_PYTHON:-/private/tmp/multiview-automatic-venv/bin/python}"
for input in "$PYTHON" "$STEP16" "$AERIAL"; do
  if [[ ! -r "$input" ]]; then
    printf 'Cannot read %s\n' "$input" >&2
    exit 1
  fi
done
OUTPUT="$(mktemp -d "$HOME/Downloads/chicago_west_benchmark_v3.XXXXXX")"
printf 'Reports will be saved in %s\n' "$OUTPUT"
HF_HUB_OFFLINE=1 "$PYTHON" -B -u "$RUNNER/benchmark_west_roofs_v3.py" "$PROJECT" "$PHOTOS" "$STEP16" "$AERIAL" "$OUTPUT" | tee "$OUTPUT/run.log"
open "$OUTPUT"
