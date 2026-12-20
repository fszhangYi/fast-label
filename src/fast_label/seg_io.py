from __future__ import annotations

from pathlib import Path
from typing import Any

from fast_label.yolo_io import label_path_for


def parse_yolo_seg_txt(text: str) -> list[dict[str, Any]]:
    """Parse YOLO-seg lines: cls x1 y1 x2 y2 ... xn yn (normalized)."""
    polys: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 7:  # cls + at least 3 points
            continue
        try:
            cls = int(float(parts[0]))
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            continue
        if len(coords) % 2 != 0 or len(coords) < 6:
            continue
        points: list[list[float]] = []
        for i in range(0, len(coords), 2):
            x = min(1.0, max(0.0, coords[i]))
            y = min(1.0, max(0.0, coords[i + 1]))
            points.append([x, y])
        polys.append({"cls": cls, "points": points})
    return polys


def dump_yolo_seg_txt(polys: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for p in polys:
        cls = int(p["cls"])
        pts = p.get("points") or []
        if len(pts) < 3:
            continue
        parts = [str(cls)]
        for xy in pts:
            x = min(1.0, max(0.0, float(xy[0])))
            y = min(1.0, max(0.0, float(xy[1])))
            parts.append(f"{x:.6f}")
            parts.append(f"{y:.6f}")
        lines.append(" ".join(parts))
    return ("\n".join(lines) + ("\n" if lines else ""))


def load_polygons(image: Path, labels_seg_dir: Path) -> list[dict[str, Any]]:
    lp = label_path_for(image, labels_seg_dir)
    if not lp.is_file():
        return []
    return parse_yolo_seg_txt(lp.read_text(encoding="utf-8"))


def save_polygons(image: Path, labels_seg_dir: Path, polys: list[dict[str, Any]]) -> Path:
    labels_seg_dir.mkdir(parents=True, exist_ok=True)
    lp = label_path_for(image, labels_seg_dir)
    text = dump_yolo_seg_txt(polys)
    if text.strip():
        lp.write_text(text, encoding="utf-8")
    elif lp.exists():
        lp.unlink()
    return lp


def is_seg_labeled(image: Path, labels_seg_dir: Path) -> bool:
    lp = label_path_for(image, labels_seg_dir)
    if not lp.is_file():
        return False
    return bool(lp.read_text(encoding="utf-8").strip())


def polygon_area_norm(points: list[list[float]]) -> float:
    """Shoelace area in normalized coords (absolute)."""
    if len(points) < 3:
        return 0.0
    s = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = float(points[i][0]), float(points[i][1])
        x2, y2 = float(points[(i + 1) % n][0]), float(points[(i + 1) % n][1])
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def clean_polygon(poly: dict[str, Any], n_cls: int) -> dict[str, Any]:
    cls = int(poly.get("cls", 0))
    if cls < 0 or cls >= n_cls:
        raise ValueError(f"cls out of range 0..{n_cls - 1}")
    raw = poly.get("points") or []
    points: list[list[float]] = []
    for xy in raw:
        if not isinstance(xy, (list, tuple)) or len(xy) < 2:
            raise ValueError("point must be [x, y]")
        points.append([min(1.0, max(0.0, float(xy[0]))), min(1.0, max(0.0, float(xy[1])))])
    if len(points) < 3:
        raise ValueError("polygon needs ≥3 points")
    out: dict[str, Any] = {"cls": cls, "points": points}
    if poly.get("score") is not None:
        out["score"] = float(poly["score"])
    if poly.get("source"):
        out["source"] = str(poly["source"])
    return out
