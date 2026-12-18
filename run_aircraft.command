#!/bin/bash
set -e
cd "$(dirname "$0")"
ROOT="$PWD"
PY="$ROOT/.venv/bin/python"
unset PYTHONPATH PYTHONHOME
PORT="${1:-}"
if [ -z "$PORT" ]; then
    PORT="$("$PY" -c 'import socket
for port in range(8019, 8040):
    with socket.socket() as s:
        try: s.bind(("127.0.0.1",port))
        except OSError: continue
        print(port); break
else: raise SystemExit("No free port in 8019–8039")')"
fi
URL="http://127.0.0.1:$PORT/"
echo "Chicago Studio + 3D Aircraft: $URL"
(
    for i in $(seq 1 40); do
        if curl -fsS --max-time 1 "${URL}api/aircraft-auto-config" >/dev/null 2>&1; then
            open -a Safari "$URL"
            exit 0
        fi
        sleep 1
    done
) &
exec "$PY" -B "$ROOT/studio/aircraft_auto_server.py" "$ROOT/multiview_geometry" --port "$PORT"
