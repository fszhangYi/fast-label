from __future__ import annotations

import json
import mimetypes
import shutil
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import UploadFile

from fast_label.config import (
    ensure_dirs,
    load_config,
    persist_config_fields,
    public_assist,
    resolve_assist_backend,
)
from fast_label.export import export_to_rs_detect, export_to_rs_detect_seg
from fast_label.import_captures import default_captures_dir, import_from_captures, list_capture_candidates
from fast_label import sam_client
from fast_label.seg_io import clean_polygon, is_seg_labeled, load_polygons, save_polygons
from fast_label.validate import validate_workspace, validate_workspace_seg
from fast_label.yolo_io import ingest_inbox, is_labeled, list_images, load_boxes, save_boxes

_SERVICE: Optional["LabelService"] = None


class LabelService:
    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        ensure_dirs(self.cfg)

    def health(self) -> dict[str, Any]:
        from fast_label import __version__

        return {
            "ok": True,
            "service": "fast-label",
            "version": __version__,
            "workspace": str(self.cfg["workspace"]),
            "rs_detect_root": str(self.cfg["rs_detect_root"]),
            "rs_detect_exists": self.cfg["rs_detect_root"].is_dir(),
            "label_mode": self.cfg.get("label_mode", "detect"),
            "assist_default": (self.cfg.get("assist") or {}).get("default"),
        }

    def public_config(self) -> dict[str, Any]:
        sam = self.cfg.get("sam") or {}
        assist = public_assist(self.cfg)
        return {
            "classes": list(self.cfg["classes"]),
            "val_ratio": self.cfg["val_ratio"],
            "port": self.cfg["port"],
            "workspace": str(self.cfg["workspace"]),
            "inbox": str(self.cfg["inbox"]),
            "rs_detect_root": str(self.cfg["rs_detect_root"]),
            "rs_detect_exists": self.cfg["rs_detect_root"].is_dir(),
            "export_subdir": self.cfg["export_subdir"],
            "export_seg_subdir": self.cfg.get("export_seg_subdir") or "data/yolo_seg",
            "captures_dir": str(default_captures_dir(self.cfg)),
            "captures_dir_override": str(self.cfg["captures_dir"]) if self.cfg.get("captures_dir") else "",
            "export_unlabeled": self.cfg["export_unlabeled"],
            "guide_snap_px": int(self.cfg.get("guide_snap_px", 12)),
            "seed": self.cfg["seed"],
            "label_mode": self.cfg.get("label_mode", "detect"),
            "hard_cases_dir": str(self.cfg["hard_cases_dir"]),
            "assist": assist,
            # legacy mirror of default backend
            "sam": {
                "enabled": bool(sam.get("enabled")),
                "base_url": str(sam.get("base_url") or ""),
                "timeout_s": float(sam.get("timeout_s") or 60),
                "prelabel_max_side": int(sam.get("prelabel_max_side") or 1024),
                "has_token": bool(sam.get("token")),
            },
        }

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        allowed = {
            "classes",
            "val_ratio",
            "rs_detect_root",
            "export_subdir",
            "export_seg_subdir",
            "captures_dir",
            "inbox",
            "export_unlabeled",
            "guide_snap_px",
            "seed",
            "label_mode",
            "hard_cases_dir",
            "sam",
            "assist",
        }
        payload: dict[str, Any] = {}
        for k, v in updates.items():
            if k not in allowed or v is None:
                continue
            payload[k] = v

        if "classes" in payload:
            names = [str(c).strip() for c in payload["classes"] if str(c).strip()]
            if not names:
                raise ValueError("classes must be non-empty")
            payload["classes"] = names
        if "val_ratio" in payload:
            payload["val_ratio"] = float(payload["val_ratio"])
        if "guide_snap_px" in payload:
            try:
                px = int(payload["guide_snap_px"])
            except (TypeError, ValueError) as exc:
                raise ValueError("guide_snap_px must be an integer 0–64") from exc
            if px < 0 or px > 64:
                raise ValueError("guide_snap_px must be an integer 0–64")
            payload["guide_snap_px"] = px
        if "label_mode" in payload:
            mode = str(payload["label_mode"]).strip().lower()
            if mode not in ("detect", "segment"):
                raise ValueError("label_mode must be detect|segment")
            payload["label_mode"] = mode
        if "assist" in payload:
            if not isinstance(payload["assist"], dict):
                raise ValueError("assist must be an object")
        if "sam" in payload:
            if not isinstance(payload["sam"], dict):
                raise ValueError("sam must be an object")
            sam_in = payload["sam"]
            sam_clean: dict[str, Any] = {}
            if "enabled" in sam_in:
                sam_clean["enabled"] = bool(sam_in["enabled"])
            if "base_url" in sam_in and sam_in["base_url"] is not None:
                sam_clean["base_url"] = str(sam_in["base_url"]).strip()
            if "token" in sam_in and sam_in["token"] is not None:
                sam_clean["token"] = str(sam_in["token"])
            if "timeout_s" in sam_in and sam_in["timeout_s"] is not None:
                sam_clean["timeout_s"] = float(sam_in["timeout_s"])
            if "prelabel_max_side" in sam_in and sam_in["prelabel_max_side"] is not None:
                sam_clean["prelabel_max_side"] = int(sam_in["prelabel_max_side"])
            payload["sam"] = sam_clean
        persist_config_fields(self.cfg, payload)
        return self.public_config()

    def set_classes(self, classes: list[str]) -> dict[str, Any]:
        return self.update_settings({"classes": classes})

    def list_images(self) -> dict[str, Any]:
        images = list_images(self.cfg["images_dir"])
        items = []
        labeled_n = 0
        mode = self.cfg.get("label_mode", "detect")
        for p in images:
            if mode == "segment":
                lab = is_seg_labeled(p, self.cfg["labels_seg_dir"])
            else:
                lab = is_labeled(p, self.cfg["labels_dir"])
            if lab:
                labeled_n += 1
            items.append({"name": p.name, "stem": p.stem, "labeled": lab})
        return {
            "items": items,
            "total": len(items),
            "labeled": labeled_n,
            "label_mode": mode,
        }

    def image_path(self, name: str) -> Path:
        safe = Path(name).name
        path = self.cfg["images_dir"] / safe
        if not path.is_file():
            raise FileNotFoundError(f"image not found: {safe}")
        return path

    def image_media_type(self, path: Path) -> str:
        media, _ = mimetypes.guess_type(str(path))
        return media or "application/octet-stream"

    def get_labels(self, name: str) -> dict[str, Any]:
        path = self.image_path(name)
        boxes = load_boxes(path, self.cfg["labels_dir"])
        return {"name": path.name, "boxes": boxes, "labeled": bool(boxes)}

    def put_labels(self, name: str, boxes: list[dict[str, Any]]) -> dict[str, Any]:
        path = self.image_path(name)
        n_cls = len(self.cfg["classes"])
        cleaned: list[dict[str, Any]] = []
        for b in boxes:
            cls = int(b.get("cls", 0))
            cx, cy, w, h = float(b["cx"]), float(b["cy"]), float(b["w"]), float(b["h"])
            if cls < 0 or cls >= n_cls:
                raise ValueError(f"cls out of range 0..{n_cls - 1}")
            cleaned.append({"cls": cls, "cx": cx, "cy": cy, "w": w, "h": h})
        lp = save_boxes(path, self.cfg["labels_dir"], cleaned)
        return {
            "name": path.name,
            "boxes": cleaned,
            "label_file": str(lp),
            "labeled": bool(cleaned),
        }

    def get_labels_seg(self, name: str) -> dict[str, Any]:
        path = self.image_path(name)
        polys = load_polygons(path, self.cfg["labels_seg_dir"])
        return {"name": path.name, "polygons": polys, "labeled": bool(polys)}

    def put_labels_seg(self, name: str, polygons: list[dict[str, Any]]) -> dict[str, Any]:
        path = self.image_path(name)
        n_cls = len(self.cfg["classes"])
        cleaned = [clean_polygon(p, n_cls) for p in polygons]
        lp = save_polygons(path, self.cfg["labels_seg_dir"], cleaned)
        return {
            "name": path.name,
            "polygons": cleaned,
            "label_file": str(lp),
            "labeled": bool(cleaned),
        }

    def _resolve_dir(self, path: str | Path) -> Path:
        p = Path(path)
        if not p.is_absolute():
            p = (self.cfg["root"] / p).resolve()
        return p

    def inbox_status(self, path: str | None = None) -> dict[str, Any]:
        from fast_label.config import IMAGE_EXTS

        src = self._resolve_dir(path) if path else self.cfg["inbox"]
        count = 0
        sample: list[str] = []
        if src.is_dir():
            for p in sorted(src.rglob("*")):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("."):
                    count += 1
                    if len(sample) < 5:
                        sample.append(p.name)
        return {
            "inbox": str(src),
            "exists": src.is_dir(),
            "candidates": count,
            "sample": sample,
        }

    def ingest(self, path: str | None = None, *, persist: bool = False) -> dict[str, Any]:
        src = self._resolve_dir(path) if path else self.cfg["inbox"]
        if persist and path:
            self.update_settings({"inbox": str(path)})
            src = self.cfg["inbox"]
        if not src.is_dir():
            raise FileNotFoundError(f"收件箱目录不存在: {src}")
        result = ingest_inbox(src, self.cfg["images_dir"])
        result["inbox"] = str(src)
        return result

    def upload(self, files: list[UploadFile]) -> dict[str, Any]:
        saved: list[str] = []
        images_dir: Path = self.cfg["images_dir"]
        images_dir.mkdir(parents=True, exist_ok=True)
        for uf in files:
            raw_name = Path(uf.filename or "upload.bin").name
            dest = images_dir / raw_name
            if dest.exists():
                n = 1
                while True:
                    cand = images_dir / f"{dest.stem}_{n}{dest.suffix}"
                    if not cand.exists():
                        dest = cand
                        break
                    n += 1
            with dest.open("wb") as f:
                shutil.copyfileobj(uf.file, f)
            saved.append(dest.name)
        return {"saved": saved, "count": len(saved)}

    def validate_export(self) -> dict[str, Any]:
        return validate_workspace(self.cfg)

    def validate_export_seg(self) -> dict[str, Any]:
        return validate_workspace_seg(self.cfg)

    def export_rs_detect(self, val_ratio: float | None = None, force: bool = False) -> dict[str, Any]:
        return export_to_rs_detect(self.cfg, val_ratio=val_ratio, force=force)

    def export_rs_detect_seg(self, val_ratio: float | None = None, force: bool = False) -> dict[str, Any]:
        return export_to_rs_detect_seg(self.cfg, val_ratio=val_ratio, force=force)

    def captures_status(self, path: str | None = None) -> dict[str, Any]:
        if path:
            src = self._resolve_dir(path)
        else:
            src = default_captures_dir(self.cfg)
        cands = list_capture_candidates(src) if src.is_dir() else []
        return {
            "captures_dir": str(src),
            "exists": src.is_dir(),
            "candidates": len(cands),
            "sample": [p.name for p in cands[:5]],
        }

    def import_captures(
        self,
        only_missing: bool = True,
        *,
        path: str | None = None,
        persist: bool = False,
    ) -> dict[str, Any]:
        if persist and path:
            self.update_settings({"captures_dir": str(path)})
        src = self._resolve_dir(path) if path else default_captures_dir(self.cfg)
        return import_from_captures(self.cfg, captures_dir=src, only_missing=only_missing)

    # ── Assist / SAM proxy ─────────────────────────────────────

    def _backend_cfg(self, backend_id: str | None = None) -> dict[str, Any]:
        be = resolve_assist_backend(self.cfg, backend_id)
        return {
            "id": be["id"],
            "name": be["name"],
            "enabled": be.get("enabled", True),
            "base_url": be["base_url"],
            "token": be.get("token") or "",
            "timeout_s": float(be.get("timeout_s") or 60),
            "prelabel_max_side": int(be.get("prelabel_max_side") or 1024),
            "prompts": dict(be.get("prompts") or {}),
            "capabilities": dict(be.get("capabilities") or {}),
        }

    def sam_health(self, backend_id: str | None = None) -> dict[str, Any]:
        try:
            be = self._backend_cfg(backend_id)
        except ValueError as exc:
            return {"ok": False, "reachable": False, "detail": str(exc)}
        if not be.get("base_url"):
            return {"ok": False, "reachable": False, "detail": "base_url empty", "backend_id": be["id"]}
        try:
            remote = sam_client.health(be)
            return {"ok": True, "reachable": True, "backend_id": be["id"], "backend_name": be["name"], "remote": remote}
        except sam_client.SamClientError as exc:
            return {
                "ok": False,
                "reachable": False,
                "backend_id": be["id"],
                "detail": str(exc),
                "status": exc.status,
            }

    def sam_prelabel(
        self,
        name: str,
        *,
        backend_id: str | None = None,
        prompts: dict[str, Any] | None = None,
        apply: bool = True,
        default_cls: int | None = None,
        merge: str = "replace_class",
        existing_polygons: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        be = self._backend_cfg(backend_id)
        if not be.get("enabled"):
            raise RuntimeError(f"assist backend disabled: {be['id']}")
        caps = be.get("capabilities") or {}
        if caps.get("prelabel") is False:
            raise RuntimeError(f"backend {be['id']} does not support prelabel")
        need = be.get("prompts") or {}
        prompts = dict(prompts or {})
        # normalize text field
        if "text" in prompts:
            prompts["text"] = str(prompts.get("text") or "").strip()
        if need.get("text") and not prompts.get("text"):
            raise ValueError("this backend requires a text prompt (prompts.text)")
        if need.get("box"):
            box = prompts.get("box")
            if not (isinstance(box, (list, tuple)) and len(box) == 4):
                raise ValueError("this backend requires a box prompt [x1,y1,x2,y2] normalized")
        merge_mode = (merge or "replace_class").strip().lower()
        if merge_mode not in ("replace_class", "append", "replace_all"):
            raise ValueError("merge must be replace_class | append | replace_all")
        path = self.image_path(name)
        remote = sam_client.prelabel(be, image_path=path, prompts=prompts)
        instances = remote.get("instances") or []
        n_cls = len(self.cfg["classes"])
        cls0 = 0 if default_cls is None else int(default_cls)
        if cls0 < 0 or cls0 >= n_cls:
            raise ValueError(f"default_cls out of range 0..{n_cls - 1}")

        new_polys: list[dict[str, Any]] = []
        for inst in instances:
            pts = inst.get("polygon") or inst.get("points")
            if not pts or len(pts) < 3:
                continue
            # GPU 可能回传 cls: null；key 存在时 .get 默认值不生效
            cls_raw = inst.get("cls", cls0)
            try:
                cls = cls0 if cls_raw is None else int(cls_raw)
            except (TypeError, ValueError):
                cls = cls0
            if cls < 0 or cls >= n_cls:
                cls = cls0
            poly: dict[str, Any] = {
                "cls": cls,
                "points": [[float(p[0]), float(p[1])] for p in pts],
                "source": f"assist:{be['id']}",
            }
            if inst.get("score") is not None:
                try:
                    poly["score"] = float(inst["score"])
                except (TypeError, ValueError):
                    pass
            new_polys.append(clean_polygon(poly, n_cls))

        # 优先用前端当前列表（含未保存的删除/改类），否则读磁盘
        if existing_polygons is not None:
            existing = [clean_polygon(p, n_cls) for p in existing_polygons]
        else:
            existing = load_polygons(path, self.cfg["labels_seg_dir"])
        kept: list[dict[str, Any]] = []
        if merge_mode == "replace_all":
            merged = list(new_polys)
        elif merge_mode == "append":
            kept = list(existing)
            merged = kept + new_polys
        else:
            # replace_class: drop same-class instances, keep others, then append new
            kept = [p for p in existing if int(p.get("cls", 0)) != cls0]
            merged = kept + new_polys

        result: dict[str, Any] = {
            "name": path.name,
            "backend_id": be["id"],
            "backend_name": be["name"],
            "polygons": merged,
            "count": len(new_polys),
            "kept": len(kept),
            "total": len(merged),
            "merge": merge_mode,
            "default_cls": cls0,
            "prompts_sent": prompts,
            "accepted_prompts": remote.get("accepted_prompts") or prompts,
            "remote_meta": {
                k: remote.get(k)
                for k in ("model", "device", "elapsed_ms", "accepted_prompts")
                if k in remote
            },
        }
        if apply and new_polys:
            saved = self.put_labels_seg(name, merged)
            result["saved"] = True
            result["label_file"] = saved["label_file"]
            result["polygons"] = saved["polygons"]
        elif apply and not new_polys:
            # SAM 未检出：不改动已有标注
            result["saved"] = False
            result["polygons"] = existing
            result["total"] = len(existing)
        else:
            result["saved"] = False
        return result

    def sam_interact(
        self,
        name: str,
        *,
        backend_id: str | None = None,
        points: list[list[float]],
        labels: list[int],
        box: list[float] | None = None,
        prompts: dict[str, Any] | None = None,
        cls: int | None = None,
        apply_index: int | None = None,
    ) -> dict[str, Any]:
        be = self._backend_cfg(backend_id)
        if not be.get("enabled"):
            raise RuntimeError(f"assist backend disabled: {be['id']}")
        caps = be.get("capabilities") or {}
        if caps.get("interact") is False:
            raise RuntimeError(f"backend {be['id']} does not support interact")
        if len(points) != len(labels):
            raise ValueError("points and labels length mismatch")
        if not points:
            raise ValueError("need at least one point")
        prompts = dict(prompts or {})
        if "text" in prompts:
            prompts["text"] = str(prompts.get("text") or "").strip()
        path = self.image_path(name)
        remote = sam_client.interact(
            be,
            image_path=path,
            points=points,
            labels=labels,
            box=box,
            prompts=prompts,
        )
        poly_pts = remote.get("polygon") or remote.get("points")
        if not poly_pts or len(poly_pts) < 3:
            raise RuntimeError("SAM returned empty polygon")
        n_cls = len(self.cfg["classes"])
        cls_id = 0 if cls is None else int(cls)
        if cls_id < 0 or cls_id >= n_cls:
            raise ValueError(f"cls out of range 0..{n_cls - 1}")
        poly = clean_polygon(
            {
                "cls": cls_id,
                "points": [[float(p[0]), float(p[1])] for p in poly_pts],
                "source": f"assist:{be['id']}",
                "score": remote.get("score"),
            },
            n_cls,
        )
        result: dict[str, Any] = {
            "name": path.name,
            "backend_id": be["id"],
            "backend_name": be["name"],
            "polygon": poly,
            "prompts_sent": prompts,
            "accepted_prompts": remote.get("accepted_prompts") or prompts,
            "remote_meta": {
                k: remote.get(k)
                for k in ("model", "device", "elapsed_ms", "accepted_prompts")
                if k in remote
            },
        }
        if apply_index is not None:
            existing = load_polygons(path, self.cfg["labels_seg_dir"])
            idx = int(apply_index)
            if idx < 0:
                existing.append(poly)
                idx = len(existing) - 1
            elif idx >= len(existing):
                existing.append(poly)
                idx = len(existing) - 1
            else:
                existing[idx] = poly
            saved = self.put_labels_seg(name, existing)
            result["polygons"] = saved["polygons"]
            result["applied_index"] = idx
            result["saved"] = True
        else:
            result["saved"] = False
        return result

    def archive_hard_case(
        self,
        name: str,
        *,
        note: str = "",
        prompts: dict[str, Any] | None = None,
        refine_count: int = 0,
    ) -> dict[str, Any]:
        path = self.image_path(name)
        stem = path.stem
        ts = time.strftime("%Y%m%d_%H%M%S")
        case_id = f"{stem}_{ts}"
        dest = Path(self.cfg["hard_cases_dir"]) / case_id
        dest.mkdir(parents=True, exist_ok=False)
        shutil.copy2(path, dest / path.name)

        polys = load_polygons(path, self.cfg["labels_seg_dir"])
        (dest / "final_polygons.json").write_text(
            json.dumps({"polygons": polys}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # also dump YOLO-seg txt for convenience
        from fast_label.seg_io import dump_yolo_seg_txt

        (dest / "final_seg.txt").write_text(dump_yolo_seg_txt(polys), encoding="utf-8")
        prompt_payload = prompts or {}
        (dest / "prompts.json").write_text(
            json.dumps(prompt_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        meta = {
            "id": case_id,
            "image": path.name,
            "note": note,
            "refine_count": int(refine_count),
            "created_at": ts,
            "classes": list(self.cfg["classes"]),
            "polygon_count": len(polys),
        }
        (dest / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if note:
            (dest / "note.txt").write_text(note + "\n", encoding="utf-8")
        return {"ok": True, "id": case_id, "dir": str(dest), "meta": meta}


def get_service() -> LabelService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = LabelService()
    return _SERVICE


def reset_service(cfg: dict[str, Any] | None = None) -> LabelService:
    global _SERVICE
    _SERVICE = LabelService(cfg)
    return _SERVICE
