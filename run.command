#!/bin/bash
set -e

cd "$(dirname "$0")"
ROOT="$PWD"

unset PYTHONPATH PYTHONHOME

exec "$ROOT/.venv/bin/python" -B \
    "$ROOT/studio/studio.py" \
    "$ROOT/multiview_geometry" \
    --port "${1:-8013}"
