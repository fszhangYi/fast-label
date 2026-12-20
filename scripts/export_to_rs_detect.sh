#!/usr/bin/env bash
# Export labeled workspace → ../rs-detect/data/yolo (no UI)
# Usage: ./scripts/export_to_rs_detect.sh [--val-ratio 0.2] [--force]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VAL_RATIO=""
FORCE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --val-ratio) VAL_RATIO="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    -h|--help) echo "Usage: $0 [--val-ratio 0.2] [--force]"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -f "$ROOT/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
elif [[ -f "$ROOT/../rs-detect/.venv312/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/../rs-detect/.venv312/bin/activate"
fi

export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
FORCE="$FORCE" VAL_RATIO="$VAL_RATIO" python - <<'PY'
import os
from fast_label.config import load_config, ensure_dirs
from fast_label.export import ExportNeedsConfirm, export_to_rs_detect
from fast_label.validate import validate_workspace

cfg = load_config()
ensure_dirs(cfg)
report = validate_workspace(cfg)
print("[validate]", report)
if report["errors"]:
    raise SystemExit(1)

kw = {"force": os.environ.get("FORCE") == "1"}
vr = os.environ.get("VAL_RATIO") or ""
if vr:
    kw["val_ratio"] = float(vr)
try:
    r = export_to_rs_detect(cfg, **kw)
except ExportNeedsConfirm as exc:
    print("[warn]", exc)
    print("[hint] re-run with --force to export anyway")
    raise SystemExit(2) from exc
print("[export]", r)
print("[next]", r.get("next"))
PY
