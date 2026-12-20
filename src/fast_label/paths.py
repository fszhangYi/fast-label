from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
DEFAULT_CFG = CONFIG_DIR / "default.yaml"
DATA_DIR = ROOT / "data"
INBOX_DIR = DATA_DIR / "inbox"
WORKSPACE_DIR = DATA_DIR / "workspace"
IMAGES_DIR = WORKSPACE_DIR / "images"
LABELS_DIR = WORKSPACE_DIR / "labels"
LABELS_SEG_DIR = WORKSPACE_DIR / "labels_seg"
META_DIR = WORKSPACE_DIR / "meta"
HARD_CASES_DIR = DATA_DIR / "hard_cases"
RESTART_FLAG_PATH = ROOT / ".fast_label_restart"
WEB_STATIC = ROOT / "web" / "public"


def ensure_dirs() -> None:
    for p in (
        CONFIG_DIR,
        DATA_DIR,
        INBOX_DIR,
        IMAGES_DIR,
        LABELS_DIR,
        LABELS_SEG_DIR,
        META_DIR,
        HARD_CASES_DIR,
        WEB_STATIC,
    ):
        p.mkdir(parents=True, exist_ok=True)
