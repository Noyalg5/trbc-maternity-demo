#!/usr/bin/env bash
# Runs the full prototype end-to-end from a clean state, with the fixed
# config.data.random_seed, so it can be run live in front of an audience
# or used to recover instantly if something breaks mid-presentation.
# See docs/DEMO.md ("Running the live demo").
#
# Invoked via `make demo`. Tear down with `make demo-clean`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PID_FILE="/tmp/trbc-demo-service.pid"
SERVICE_LOG="/tmp/trbc-demo-service.log"

# Fail loudly and clean up the background service if anything below fails
# partway through — never leave a half-started demo silently hanging.
#
# Trapped on EXIT (not ERR) and gated on $?: an explicit `exit 1` (used
# below for the health-check timeout) does NOT fire a bash ERR trap, only
# a naturally-failing command under `set -e` does — verified empirically
# while building this script. EXIT fires unconditionally, so checking the
# exit code inside the handler is the only way to catch both cases.
cleanup_on_failure() {
    local exit_code=$?
    if [[ $exit_code -ne 0 ]]; then
        echo "" >&2
        echo "demo: FAILED (exit code $exit_code) — see the error above." >&2
        if [[ -f "$PID_FILE" ]]; then
            pid="$(cat "$PID_FILE")"
            echo "demo: stopping background /service (PID $pid) started by this run." >&2
            kill "$pid" 2>/dev/null || true
            rm -f "$PID_FILE"
        fi
    fi
}
trap cleanup_on_failure EXIT

SERVICE_PORT="$(uv run python -c "from pipeline.config import load_config; print(load_config()['service']['port'])")"
HEALTH_URL="http://localhost:${SERVICE_PORT}/health"
PREDICT_URL="http://localhost:${SERVICE_PORT}/predict"

echo "=== [1/7] Confirming Docker + MySQL are healthy ==="
make up

echo ""
echo "=== [2/7] Regenerating data (fixed seed: config.data.random_seed) ==="
make data

echo ""
echo "=== [3/7] Training + evaluating the model (fixed seed) ==="
make train

echo ""
echo "=== [4/7] Starting /service in the background ==="
nohup uv run python -m service.main >"$SERVICE_LOG" 2>&1 &
SERVICE_PID=$!
echo "$SERVICE_PID" >"$PID_FILE"
echo "Service starting (PID $SERVICE_PID); logs at $SERVICE_LOG"

echo "Waiting for $HEALTH_URL ..."
healthy=0
for _ in $(seq 1 30); do
    status_code="$(curl -s -o /dev/null -w '%{http_code}' "$HEALTH_URL" || true)"
    if [[ "$status_code" == "200" ]]; then
        healthy=1
        break
    fi
    sleep 2
done
if [[ "$healthy" -ne 1 ]]; then
    echo "ERROR: /service never returned 200 from $HEALTH_URL (waited ~60s)." >&2
    echo "Check $SERVICE_LOG for details." >&2
    exit 1
fi
echo "Service is healthy."

echo ""
echo "=== [5/7] Running the PHP client against the live service (the bridge) ==="
TRBC_SERVICE_URL="$PREDICT_URL" php legacy-php/predict_client.php
echo ""

echo "=== [6/7] Key artifacts for the presenter ==="
echo "  Demographic balance (equity story): data/reports/demographic_balance.md"
echo "  Cohort summary (JSON):              data/reports/summary.json"
echo "  Fairness audit:                     model/reports/fairness.md"
echo "  Calibration curve (pre/post):        model/reports/calibration_curve.png"
echo "  Full evaluation report:             model/reports/evaluation.md"
echo "  Model metrics (JSON):               model/reports/metrics.json"

echo ""
echo "=== [7/7] Next steps (not started automatically — run in another terminal) ==="
echo "  make chatbot    # multilingual chatbot, talks to the /service instance already running"
echo "  make dashboard  # clinician/KTP dashboard, same /service instance"

echo ""
echo "Demo ready. /service is running in the background (PID $SERVICE_PID, logs at $SERVICE_LOG)."
echo "Run 'make demo-clean' when you're done to tear everything down."
