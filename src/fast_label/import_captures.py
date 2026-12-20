from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from fast_label.config import IMAGE_EXTS


def default_captures_dir(cfg: dict[str, Any]) -> Path:
    """Resolve captures folder: settings override, else rs-detect/data/captures."""
    override = cfg.get("captures_dir")
    if override:
        p = Path(override)
        if not p.is_absolute():
            p = (cfg["root"] / p).resolve()
        return p
    return (Path(cfg["rs_detect_root"]) / "data" / "captures").resolve()


def _is_color_capture(path: Path) -> bool:
    """Prefer rs-detect snapshot color frames; skip depth / meta."""
    name = path.name.lower()
    if path.suffix.lower() not in IMAGE_EXTS:
        return False
    if "_depth." in name or name.endswith("_depth" + path.suffix.lower()):
        return False
    if name.endswith(".json") or "_meta." in name:
        return False
    # Explicit color suffix (D435/D405 snapshots)
    if "_color." in name:
        return True
    # Generic images dropped into captures (no depth pair)
    if any(tag in name for tag in ("_depth", "_meta")):
        return False
    return True


def list_capture_candidates(captures_dir: Path) -> list[Path]:
    if not captures_dir.is_dir():
        return []
    files = [p for p in captures_dir.iterdir() if p.is_file() and _is_color_capture(p)]
    return sorted(files, key=lambda p: p.name.lower())


def import_from_captures(
    cfg: dict[str, Any],
    *,
    captures_dir: Path | None = None,
    only_missing: bool = True,
) -> dict[str, Any]:
    """Copy color captures into workspace/images for labeling."""
    src_dir = captures_dir or default_captures_dir(cfg)
    images_dir: Path = cfg["images_dir"]
    images_dir.mkdir(parents=True, exist_ok=True)

    if not src_dir.is_dir():
        raise FileNotFoundError(f"拍照目录不存在: {src_dir}")

    candidates = list_capture_candidates(src_dir)
    copied: list[str] = []
    skipped: list[str] = []

    existing = {p.name.lower() for p in images_dir.iterdir() if p.is_file()} if images_dir.is_dir() else set()

    for src in candidates:
        dest_name = src.name
        if only_missing and dest_name.lower() in existing:
            skipped.append(dest_name)
            continue
        dest = images_dir / dest_name
        if dest.exists() and not only_missing:
            n = 1
            while True:
                cand = images_dir / f"{src.stem}_{n}{src.suffix.lower()}"
                if not cand.exists():
                    dest = cand
                    break
                n += 1
        shutil.copy2(src, dest)
        copied.append(dest.name)
        existing.add(dest.name.lower())

    return {
        "captures_dir": str(src_dir),
        "candidates": len(candidates),
        "copied": copied,
        "skipped": skipped,
        "count": len(copied),
        "skipped_count": len(skipped),
    }
