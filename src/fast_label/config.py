from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from fast_label.paths import DEFAULT_CFG, ROOT, ensure_dirs as _ensure_root_dirs

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _resolve_path(raw: str | Path, *, base: Path = ROOT) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = (base / p).resolve()
    return p


def _normalize_prompts(raw: Any) -> dict[str, bool]:
    src = raw if isinstance(raw, dict) else {}
    return {
        "text": bool(src.get("text", False)),
        "box": bool(src.get("box", False)),
        "points": bool(src.get("points", True)),
    }


def _normalize_capabilities(raw: Any) -> dict[str, bool]:
    src = raw if isinstance(raw, dict) else {}
    return {
        "prelabel": bool(src.get("prelabel", True)),
        "interact": bool(src.get("interact", True)),
    }


def _normalize_backend(item: dict[str, Any], *, fallback_id: str = "default") -> dict[str, Any]:
    bid = str(item.get("id") or fallback_id).strip() or fallback_id
    name = str(item.get("name") or item.get("label") or bid).strip()
    return {
        "id": bid,
        "name": name,
        "enabled": bool(item.get("enabled", True)),
        "base_url": str(item.get("base_url") or "").strip(),
        "token": str(item.get("token") or ""),
        "timeout_s": float(item.get("timeout_s") or 60),
        "prelabel_max_side": int(item.get("prelabel_max_side") or 1024),
        "prompts": _normalize_prompts(item.get("prompts")),
        "capabilities": _normalize_capabilities(item.get("capabilities")),
    }


def _load_assist(raw: dict[str, Any]) -> dict[str, Any]:
    """Build assist.backends from new `assist:` or legacy `sam:` block."""
    assist_raw = raw.get("assist") if isinstance(raw.get("assist"), dict) else {}
    backends_raw = assist_raw.get("backends")
    backends: list[dict[str, Any]] = []

    if isinstance(backends_raw, list) and backends_raw:
        for i, item in enumerate(backends_raw):
            if not isinstance(item, dict):
                continue
            backends.append(_normalize_backend(item, fallback_id=f"backend_{i}"))
    else:
        # legacy single sam: → one backend
        sam_raw = raw.get("sam") if isinstance(raw.get("sam"), dict) else {}
        if sam_raw or True:
            base = str(
                os.environ.get("FAST_LABEL_SAM_URL")
                or sam_raw.get("base_url")
                or "http://127.0.0.1:8100"
            ).strip()
            token = str(
                os.environ.get("FAST_LABEL_SAM_TOKEN")
                or sam_raw.get("token")
                or ""
            )
            backends.append(
                _normalize_backend(
                    {
                        "id": "sam_default",
                        "name": str(sam_raw.get("name") or "远程 SAM"),
                        "enabled": bool(sam_raw.get("enabled", False)),
                        "base_url": base,
                        "token": token,
                        "timeout_s": sam_raw.get("timeout_s") or 60,
                        "prelabel_max_side": sam_raw.get("prelabel_max_side") or 1024,
                        "prompts": sam_raw.get("prompts") or {"text": False, "box": False, "points": True},
                        "capabilities": sam_raw.get("capabilities")
                        or {"prelabel": True, "interact": True},
                    }
                )
            )

    default_id = str(
        os.environ.get("FAST_LABEL_ASSIST_ID")
        or assist_raw.get("default")
        or (backends[0]["id"] if backends else "")
    ).strip()
    if default_id and not any(b["id"] == default_id for b in backends) and backends:
        default_id = backends[0]["id"]

    # env override for URL on default backend
    env_url = os.environ.get("FAST_LABEL_SAM_URL")
    env_tok = os.environ.get("FAST_LABEL_SAM_TOKEN")
    if env_url or env_tok:
        for b in backends:
            if b["id"] == default_id:
                if env_url:
                    b["base_url"] = env_url.strip()
                if env_tok is not None:
                    b["token"] = env_tok
                break

    return {"default": default_id, "backends": backends}


def resolve_assist_backend(cfg: dict[str, Any], backend_id: str | None = None) -> dict[str, Any]:
    assist = cfg.get("assist") or {}
    backends: list[dict[str, Any]] = list(assist.get("backends") or [])
    if not backends:
        raise ValueError("no assist backends configured")
    bid = (backend_id or assist.get("default") or "").strip()
    for b in backends:
        if b["id"] == bid:
            if not b.get("enabled", True):
                raise ValueError(f"assist backend disabled: {bid}")
            if not b.get("base_url"):
                raise ValueError(f"assist backend missing base_url: {bid}")
            return b
    raise ValueError(f"unknown assist backend: {bid or '(empty)'}")


def public_assist(cfg: dict[str, Any]) -> dict[str, Any]:
    """Safe-for-browser view (no tokens)."""
    assist = cfg.get("assist") or {}
    backends = []
    for b in assist.get("backends") or []:
        backends.append(
            {
                "id": b["id"],
                "name": b["name"],
                "enabled": bool(b.get("enabled", True)),
                "base_url": b.get("base_url") or "",
                "timeout_s": b.get("timeout_s"),
                "prelabel_max_side": b.get("prelabel_max_side"),
                "prompts": dict(b.get("prompts") or {}),
                "capabilities": dict(b.get("capabilities") or {}),
                "has_token": bool(b.get("token")),
            }
        )
    return {"default": assist.get("default") or "", "backends": backends}


def load_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CFG
    # migrate hint: old configs/default.yaml
    if not cfg_path.is_file():
        legacy = ROOT / "configs" / "default.yaml"
        if legacy.is_file():
            cfg_path = legacy

    raw: dict[str, Any] = {}
    if cfg_path.is_file():
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    workspace = _resolve_path(raw.get("workspace") or "data/workspace")
    inbox = _resolve_path(raw.get("inbox") or "data/inbox")
    rs_root = _resolve_path(raw.get("rs_detect_root") or "../rs-detect")

    classes = list(raw.get("classes") or ["cardboard"])
    captures_dir_raw = raw.get("captures_dir")
    captures_dir = None
    if captures_dir_raw:
        captures_dir = _resolve_path(captures_dir_raw)

    label_mode = str(
        os.environ.get("FAST_LABEL_LABEL_MODE")
        or raw.get("label_mode")
        or "detect"
    ).strip().lower()
    if label_mode not in ("detect", "segment"):
        label_mode = "detect"

    try:
        guide_snap_px = int(raw.get("guide_snap_px") if raw.get("guide_snap_px") is not None else 12)
    except (TypeError, ValueError):
        guide_snap_px = 12
    guide_snap_px = max(0, min(64, guide_snap_px))

    assist = _load_assist(raw)
    # legacy sam mirror = default backend (for older callers)
    default_be = next((b for b in assist["backends"] if b["id"] == assist["default"]), None)
    if default_be is None and assist["backends"]:
        default_be = assist["backends"][0]
    sam_mirror = {
        "enabled": bool(default_be and default_be.get("enabled") and default_be.get("base_url")),
        "base_url": (default_be or {}).get("base_url") or "",
        "token": (default_be or {}).get("token") or "",
        "timeout_s": float((default_be or {}).get("timeout_s") or 60),
        "prelabel_max_side": int((default_be or {}).get("prelabel_max_side") or 1024),
    }

    hard_cases = raw.get("hard_cases_dir") or "data/hard_cases"
    hard_cases_dir = _resolve_path(hard_cases)

    return {
        "host": str(raw.get("host") or "0.0.0.0"),
        "port": int(raw.get("port") or 6010),
        "workspace": workspace,
        "inbox": inbox,
        "images_dir": workspace / "images",
        "labels_dir": workspace / "labels",
        "labels_seg_dir": workspace / "labels_seg",
        "meta_dir": workspace / "meta",
        "hard_cases_dir": hard_cases_dir,
        "classes": classes,
        "rs_detect_root": rs_root,
        "export_subdir": str(raw.get("export_subdir") or "data/yolo"),
        "export_seg_subdir": str(raw.get("export_seg_subdir") or "data/yolo_seg"),
        "captures_dir": captures_dir,
        "val_ratio": float(raw.get("val_ratio") or 0.2),
        "seed": int(raw.get("seed") or 42),
        "export_unlabeled": bool(raw.get("export_unlabeled") or False),
        "guide_snap_px": guide_snap_px,
        "label_mode": label_mode,
        "assist": assist,
        "sam": sam_mirror,
        "root": ROOT,
        "config_path": cfg_path.resolve(),
    }


def persist_config_fields(cfg: dict[str, Any], updates: dict[str, Any]) -> None:
    """Merge keys into on-disk yaml and refresh in-memory cfg for known fields."""
    cfg_path: Path = cfg["config_path"]
    raw: dict[str, Any] = {}
    if cfg_path.is_file():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    for key, val in updates.items():
        if key == "assist":
            if not isinstance(val, dict):
                continue
            assist_disk = raw.get("assist") if isinstance(raw.get("assist"), dict) else {}
            assist_disk = dict(assist_disk)
            if "default" in val and val["default"] is not None:
                default_id = str(val["default"]).strip()
                assist_disk["default"] = default_id
                cfg["assist"]["default"] = default_id
            # optional: update a single backend's connection fields by id
            if isinstance(val.get("backend"), dict):
                be_up = val["backend"]
                bid = str(be_up.get("id") or "").strip()
                list_disk = list(assist_disk.get("backends") or [])
                for i, item in enumerate(list_disk):
                    if not isinstance(item, dict):
                        continue
                    if str(item.get("id")) != bid:
                        continue
                    for sk in ("base_url", "token", "timeout_s", "prelabel_max_side", "enabled", "name"):
                        if sk in be_up and be_up[sk] is not None:
                            item[sk] = be_up[sk]
                    list_disk[i] = item
                    break
                assist_disk["backends"] = list_disk
            raw["assist"] = assist_disk
            # reload assist into cfg
            cfg["assist"] = _load_assist(raw)
            default_be = next(
                (b for b in cfg["assist"]["backends"] if b["id"] == cfg["assist"]["default"]),
                None,
            )
            if default_be:
                cfg["sam"] = {
                    "enabled": bool(default_be.get("enabled") and default_be.get("base_url")),
                    "base_url": default_be.get("base_url") or "",
                    "token": default_be.get("token") or "",
                    "timeout_s": float(default_be.get("timeout_s") or 60),
                    "prelabel_max_side": int(default_be.get("prelabel_max_side") or 1024),
                }
            continue

        if key == "sam":
            # legacy: write into default assist backend + keep sam block for old files
            sam_disk = raw.get("sam") if isinstance(raw.get("sam"), dict) else {}
            sam_disk = dict(sam_disk)
            if not isinstance(val, dict):
                continue
            for sk, sv in val.items():
                sam_disk[sk] = sv
            raw["sam"] = sam_disk
            # also patch default backend in assist if present
            assist_disk = raw.get("assist") if isinstance(raw.get("assist"), dict) else {}
            if isinstance(assist_disk.get("backends"), list) and assist_disk["backends"]:
                default_id = str(assist_disk.get("default") or "")
                for item in assist_disk["backends"]:
                    if not isinstance(item, dict):
                        continue
                    if default_id and str(item.get("id")) != default_id:
                        continue
                    for sk in ("base_url", "token", "timeout_s", "prelabel_max_side", "enabled"):
                        if sk in val and val[sk] is not None:
                            item[sk] = val[sk]
                    break
                raw["assist"] = assist_disk
            cfg["assist"] = _load_assist(raw)
            cfg["sam"] = {
                "enabled": bool(sam_disk.get("enabled", cfg["sam"].get("enabled"))),
                "base_url": str(sam_disk.get("base_url") or cfg["sam"].get("base_url") or ""),
                "token": str(sam_disk.get("token") if "token" in sam_disk else cfg["sam"].get("token") or ""),
                "timeout_s": float(sam_disk.get("timeout_s") or cfg["sam"].get("timeout_s") or 60),
                "prelabel_max_side": int(
                    sam_disk.get("prelabel_max_side") or cfg["sam"].get("prelabel_max_side") or 1024
                ),
            }
            continue

        raw[key] = val
        if key == "classes":
            cfg["classes"] = list(val)
        elif key == "val_ratio":
            cfg["val_ratio"] = float(val)
        elif key == "export_subdir":
            cfg["export_subdir"] = str(val)
        elif key == "export_seg_subdir":
            cfg["export_seg_subdir"] = str(val)
        elif key == "export_unlabeled":
            cfg["export_unlabeled"] = bool(val)
        elif key == "guide_snap_px":
            try:
                px = int(val)
            except (TypeError, ValueError) as exc:
                raise ValueError("guide_snap_px must be an integer 0–64") from exc
            if px < 0 or px > 64:
                raise ValueError("guide_snap_px must be an integer 0–64")
            cfg["guide_snap_px"] = px
            raw["guide_snap_px"] = px
        elif key == "label_mode":
            mode = str(val).strip().lower()
            if mode not in ("detect", "segment"):
                raise ValueError("label_mode must be detect|segment")
            cfg["label_mode"] = mode
            raw["label_mode"] = mode
        elif key == "rs_detect_root":
            p = Path(val)
            cfg["rs_detect_root"] = p if p.is_absolute() else (ROOT / p).resolve()
            raw["rs_detect_root"] = str(val)
        elif key == "inbox":
            p = Path(str(val))
            cfg["inbox"] = p if p.is_absolute() else (ROOT / p).resolve()
            raw["inbox"] = str(val)
        elif key == "hard_cases_dir":
            p = Path(str(val))
            cfg["hard_cases_dir"] = p if p.is_absolute() else (ROOT / p).resolve()
            raw["hard_cases_dir"] = str(val)
        elif key == "captures_dir":
            if val in ("", None):
                cfg["captures_dir"] = None
                raw.pop("captures_dir", None)
            else:
                p = Path(str(val))
                cfg["captures_dir"] = p if p.is_absolute() else (ROOT / p).resolve()
                raw["captures_dir"] = str(val)
        elif key == "seed":
            cfg["seed"] = int(val)

    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")


def ensure_dirs(cfg: dict[str, Any]) -> None:
    _ensure_root_dirs()
    cfg["images_dir"].mkdir(parents=True, exist_ok=True)
    cfg["labels_dir"].mkdir(parents=True, exist_ok=True)
    cfg["labels_seg_dir"].mkdir(parents=True, exist_ok=True)
    cfg["meta_dir"].mkdir(parents=True, exist_ok=True)
    cfg["hard_cases_dir"].mkdir(parents=True, exist_ok=True)
    cfg["inbox"].mkdir(parents=True, exist_ok=True)
