#!/usr/bin/env bash
# Tears down everything `make demo` starts, so a fresh `make demo` run
# truly starts clean. See docs/DEMO.md ("Running the live demo").
#
# Deliberately does NOT use `set -e`: every step below should run even if
# an earlier one finds nothing to clean up (e.g. no pidfile, container
# already stopped).
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PID_FILE="/tmp/trbc-demo-service.pid"

echo "=== Stopping background /service (if running) ==="
if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE")"
    if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null && echo "Stopped service (PID $pid)."
    else
        echo "Pidfile found but PID $pid isn't running (stale) — nothing to stop."
    fi
    rm -f "$PID_FILE"
else
    echo "No pidfile at $PID_FILE — nothing to stop."
fi
# Catch any stray service.main process not tracked by the pidfile above
# (e.g. started manually via `make serve` instead of `make demo`).
pkill -f "service\.main" 2>/dev/null && echo "Stopped stray service.main process(es)."

echo ""
echo "=== Stopping MySQL container ==="
make down

echo ""
echo "=== Removing generated artifacts ==="
rm -rf data/processed data/reports model/runs
echo "Removed data/processed, data/reports, model/runs."

echo ""
echo "demo-clean complete."
