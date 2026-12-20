from __future__ import annotations

from pathlib import Path
from typing import Any

from fast_label.seg_io import is_seg_labeled, load_polygons, polygon_area_norm
from fast_label.yolo_io import is_labeled, list_images, load_boxes


def validate_workspace(cfg: dict[str, Any]) -> dict[str, Any]:
    """Pre-export checks. errors block export; warnings need confirm (force)."""
    images_dir: Path = cfg["images_dir"]
    labels_dir: Path = cfg["labels_dir"]
    n_cls = len(cfg["classes"])
    export_unlabeled = bool(cfg["export_unlabeled"])

    errors: list[str] = []
    warnings: list[str] = []
    unlabeled: list[str] = []
    bad_cls: list[dict[str, Any]] = []
    bad_geom: list[dict[str, Any]] = []

    images = list_images(images_dir)
    if not images:
        errors.append("workspace 无图片 — 请先 Upload / Ingest / 从 captures 导入")

    labeled_imgs: list[Path] = []
    for img in images:
        boxes = load_boxes(img, labels_dir)
        if not boxes:
            unlabeled.append(img.name)
            continue
        labeled_imgs.append(img)
        for i, b in enumerate(boxes):
            cls = int(b.get("cls", -1))
            if cls < 0 or cls >= n_cls:
                bad_cls.append({"name": img.name, "box": i, "cls": cls})
            w, h = float(b.get("w", 0)), float(b.get("h", 0))
            cx, cy = float(b.get("cx", 0)), float(b.get("cy", 0))
            if w <= 0 or h <= 0 or not (0 <= cx <= 1) or not (0 <= cy <= 1):
                bad_geom.append({"name": img.name, "box": i})

    if bad_cls:
        sample = ", ".join(f"{x['name']}#{x['box']}=cls{x['cls']}" for x in bad_cls[:5])
        more = f" 等{len(bad_cls)}处" if len(bad_cls) > 5 else ""
        errors.append(
            f"类别越界（有效 0..{n_cls - 1}）：{sample}{more} — 请改框类别或更新 classes"
        )
    if bad_geom:
        sample = ", ".join(f"{x['name']}#{x['box']}" for x in bad_geom[:5])
        more = f" 等{len(bad_geom)}处" if len(bad_geom) > 5 else ""
        errors.append(f"框几何非法（cx/cy∈[0,1] 且 w/h>0）：{sample}{more}")

    if not labeled_imgs and images:
        if export_unlabeled:
            warnings.append("没有带框标注；export_unlabeled=true 将导出空标签图（不推荐训练）")
        else:
            errors.append("没有已标注图片 — 请至少画一框并保存")

    if unlabeled and not export_unlabeled:
        preview = ", ".join(unlabeled[:8])
        more = f" 等共{len(unlabeled)}张" if len(unlabeled) > 8 else f"（{len(unlabeled)}张）"
        warnings.append(f"未标注图片将跳过：{preview}{more}")

    if 0 < len(labeled_imgs) < 5:
        warnings.append(f"已标注仅 {len(labeled_imgs)} 张，建议≥5 再划分 val / 训练")

    ok = not errors
    return {
        "ok": ok,
        "can_force": ok and bool(warnings),  # force only meaningful when warnings, no errors
        "errors": errors,
        "warnings": warnings,
        "stats": {
            "total": len(images),
            "labeled": len(labeled_imgs),
            "unlabeled": len(unlabeled),
            "bad_cls": len(bad_cls),
            "bad_geom": len(bad_geom),
            "n_classes": n_cls,
            "export_unlabeled": export_unlabeled,
        },
    }


def validate_workspace_seg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Pre-export checks for YOLO-seg polygons in labels_seg/."""
    images_dir: Path = cfg["images_dir"]
    labels_seg_dir: Path = cfg["labels_seg_dir"]
    n_cls = len(cfg["classes"])
    export_unlabeled = bool(cfg["export_unlabeled"])

    errors: list[str] = []
    warnings: list[str] = []
    unlabeled: list[str] = []
    bad_cls: list[dict[str, Any]] = []
    bad_geom: list[dict[str, Any]] = []
    tiny: list[dict[str, Any]] = []

    images = list_images(images_dir)
    if not images:
        errors.append("workspace 无图片 — 请先 Upload / Ingest / 从 captures 导入")

    labeled_imgs: list[Path] = []
    for img in images:
        polys = load_polygons(img, labels_seg_dir)
        if not polys:
            unlabeled.append(img.name)
            continue
        labeled_imgs.append(img)
        for i, p in enumerate(polys):
            cls = int(p.get("cls", -1))
            if cls < 0 or cls >= n_cls:
                bad_cls.append({"name": img.name, "poly": i, "cls": cls})
            pts = p.get("points") or []
            if len(pts) < 3:
                bad_geom.append({"name": img.name, "poly": i, "reason": "points<3"})
                continue
            for xy in pts:
                x, y = float(xy[0]), float(xy[1])
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    bad_geom.append({"name": img.name, "poly": i, "reason": "coord"})
                    break
            area = polygon_area_norm(pts)
            if area < 1e-6:
                tiny.append({"name": img.name, "poly": i, "area": area})

    if bad_cls:
        sample = ", ".join(f"{x['name']}#{x['poly']}=cls{x['cls']}" for x in bad_cls[:5])
        more = f" 等{len(bad_cls)}处" if len(bad_cls) > 5 else ""
        errors.append(
            f"类别越界（有效 0..{n_cls - 1}）：{sample}{more} — 请改多边形类别或更新 classes"
        )
    if bad_geom:
        sample = ", ".join(f"{x['name']}#{x['poly']}" for x in bad_geom[:5])
        more = f" 等{len(bad_geom)}处" if len(bad_geom) > 5 else ""
        errors.append(f"多边形非法（≥3 点且坐标∈[0,1]）：{sample}{more}")
    if tiny:
        sample = ", ".join(f"{x['name']}#{x['poly']}" for x in tiny[:5])
        more = f" 等{len(tiny)}处" if len(tiny) > 5 else ""
        warnings.append(f"多边形面积过小：{sample}{more}")

    if not labeled_imgs and images:
        if export_unlabeled:
            warnings.append("没有多边形标注；export_unlabeled=true 将导出空标签图（不推荐训练）")
        else:
            errors.append("没有已标注图片 — 请至少画一个多边形并保存")

    if unlabeled and not export_unlabeled:
        preview = ", ".join(unlabeled[:8])
        more = f" 等共{len(unlabeled)}张" if len(unlabeled) > 8 else f"（{len(unlabeled)}张）"
        warnings.append(f"未标注图片将跳过：{preview}{more}")

    if 0 < len(labeled_imgs) < 5:
        warnings.append(f"已标注仅 {len(labeled_imgs)} 张，建议≥5 再划分 val / 训练")

    ok = not errors
    return {
        "ok": ok,
        "can_force": ok and bool(warnings),
        "errors": errors,
        "warnings": warnings,
        "task": "segment",
        "stats": {
            "total": len(images),
            "labeled": len(labeled_imgs),
            "unlabeled": len(unlabeled),
            "bad_cls": len(bad_cls),
            "bad_geom": len(bad_geom),
            "tiny": len(tiny),
            "n_classes": n_cls,
            "export_unlabeled": export_unlabeled,
        },
    }


def is_image_labeled(cfg: dict[str, Any], image: Path) -> bool:
    mode = str(cfg.get("label_mode") or "detect")
    if mode == "segment":
        return is_seg_labeled(image, cfg["labels_seg_dir"])
    return is_labeled(image, cfg["labels_dir"])
