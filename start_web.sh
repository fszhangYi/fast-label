#!/usr/bin/env bash
# Launch fast-label Web UI (FastAPI + Ant Design) — aligned with rs-detect/start_web.sh
# Supports UI-triggered restart via .fast_label_restart flag.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ -f "$ROOT/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
  export PATH="$ROOT/.venv/bin:$PATH"
elif [[ -f "$ROOT/../rs-detect/.venv312/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/../rs-detect/.venv312/bin/activate"
  export PATH="$ROOT/../rs-detect/.venv312/bin:$PATH"
elif [[ -f "$ROOT/../rs-detect/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/../rs-detect/.venv/bin/activate"
fi

export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

if ! python -c "import fast_label" 2>/dev/null; then
  echo "[fast-label] installing editable package…"
  python -m pip install -e .
fi

HOST="${FAST_LABEL_WEB_HOST:-0.0.0.0}"
PORT="${FAST_LABEL_WEB_PORT:-6010}"
OPEN_BROWSER="${FAST_LABEL_OPEN_BROWSER:-1}"
URL="http://127.0.0.1:${PORT}/"
RESTART_FLAG="$ROOT/.fast_label_restart"

echo "[fast-label] root=$ROOT"
echo "[fast-label] python=$(command -v python) ($(python -c 'import sys; print(sys.version.split()[0])'))"
echo "[fast-label] web → ${URL}"
echo "[fast-label] bind ${HOST}:${PORT}"

open_browser_later() {
  sleep 3
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 || true
  elif command -v open >/dev/null 2>&1; then
    open "$URL" >/dev/null 2>&1 || true
  else
    python -c "import webbrowser; webbrowser.open('${URL}')" >/dev/null 2>&1 || true
  fi
}

if [[ "${OPEN_BROWSER}" == "1" ]]; then
  echo "[fast-label] will open browser in 3s → ${URL}"
  open_browser_later &
fi

rm -f "$RESTART_FLAG"

while true; do
  set +e
  FAST_LABEL_WEB_HOST="$HOST" FAST_LABEL_WEB_PORT="$PORT" \
    python -m uvicorn fast_label.api.server:app --host "$HOST" --port "$PORT"
  code=$?
  set -e
  if [[ -f "$RESTART_FLAG" ]]; then
    rm -f "$RESTART_FLAG"
    echo "[fast-label] restart requested — relaunching…"
    sleep 0.5
    continue
  fi
  exit "${code}"
done
