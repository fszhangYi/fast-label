from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from fast_label.config import IMAGE_EXTS


def list_images(images_dir: Path) -> list[Path]:
    if not images_dir.is_dir():
        return []
    files = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files, key=lambda p: p.name.lower())


def label_path_for(image: Path, labels_dir: Path) -> Path:
    return labels_dir / f"{image.stem}.txt"


def parse_yolo_txt(text: str) -> list[dict[str, Any]]:
    boxes: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            continue
        boxes.append({"cls": cls, "cx": cx, "cy": cy, "w": w, "h": h})
    return boxes


def dump_yolo_txt(boxes: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for b in boxes:
        cls = int(b["cls"])
        cx = float(b["cx"])
        cy = float(b["cy"])
        w = float(b["w"])
        h = float(b["h"])
        # clamp to valid YOLO range
        cx = min(1.0, max(0.0, cx))
        cy = min(1.0, max(0.0, cy))
        w = min(1.0, max(1e-6, w))
        h = min(1.0, max(1e-6, h))
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return ("\n".join(lines) + ("\n" if lines else ""))


def load_boxes(image: Path, labels_dir: Path) -> list[dict[str, Any]]:
    lp = label_path_for(image, labels_dir)
    if not lp.is_file():
        return []
    return parse_yolo_txt(lp.read_text(encoding="utf-8"))


def save_boxes(image: Path, labels_dir: Path, boxes: list[dict[str, Any]]) -> Path:
    labels_dir.mkdir(parents=True, exist_ok=True)
    lp = label_path_for(image, labels_dir)
    text = dump_yolo_txt(boxes)
    if text.strip():
        lp.write_text(text, encoding="utf-8")
    elif lp.exists():
        lp.unlink()
    return lp


def is_labeled(image: Path, labels_dir: Path) -> bool:
    lp = label_path_for(image, labels_dir)
    if not lp.is_file():
        return False
    return bool(lp.read_text(encoding="utf-8").strip())


def ingest_inbox(inbox: Path, images_dir: Path) -> dict[str, Any]:
    images_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    skipped: list[str] = []
    if not inbox.is_dir():
        return {"copied": copied, "skipped": skipped}
    for src in sorted(inbox.rglob("*")):
        if not src.is_file() or src.suffix.lower() not in IMAGE_EXTS:
            continue
        if src.name.startswith("."):
            continue
        dest = images_dir / src.name
        if dest.exists():
            # avoid overwrite: stem_N.ext
            n = 1
            while True:
                cand = images_dir / f"{src.stem}_{n}{src.suffix.lower()}"
                if not cand.exists():
                    dest = cand
                    break
                n += 1
        shutil.copy2(src, dest)
        copied.append(dest.name)
    return {"copied": copied, "skipped": skipped, "count": len(copied)}
