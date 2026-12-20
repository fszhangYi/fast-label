from __future__ import annotations

import logging
import os
import signal
import threading
import time
from typing import Any, List, Optional

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fast_label import __version__
from fast_label import sam_client
from fast_label.paths import RESTART_FLAG_PATH, WEB_STATIC, ensure_dirs
from fast_label.service import get_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("fast_label.api")

app = FastAPI(title="fast-label", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class BoxesPayload(BaseModel):
    boxes: list[dict[str, Any]] = Field(default_factory=list)


class PolygonsPayload(BaseModel):
    polygons: list[dict[str, Any]] = Field(default_factory=list)


class ClassesPayload(BaseModel):
    classes: list[str]


class ExportPayload(BaseModel):
    val_ratio: Optional[float] = None
    force: bool = False


class ImportCapturesPayload(BaseModel):
    only_missing: bool = True
    path: Optional[str] = None
    persist: bool = False


class IngestPayload(BaseModel):
    path: Optional[str] = None
    persist: bool = False


class SamSettings(BaseModel):
    enabled: Optional[bool] = None
    base_url: Optional[str] = None
    token: Optional[str] = None
    timeout_s: Optional[float] = None
    prelabel_max_side: Optional[int] = None


class AssistSettings(BaseModel):
    default: Optional[str] = None


class SettingsPayload(BaseModel):
    classes: Optional[List[str]] = None
    val_ratio: Optional[float] = None
    rs_detect_root: Optional[str] = None
    export_subdir: Optional[str] = None
    export_seg_subdir: Optional[str] = None
    captures_dir: Optional[str] = None
    inbox: Optional[str] = None
    export_unlabeled: Optional[bool] = None
    guide_snap_px: Optional[int] = None
    seed: Optional[int] = None
    label_mode: Optional[str] = None
    hard_cases_dir: Optional[str] = None
    sam: Optional[SamSettings] = None
    assist: Optional[AssistSettings] = None


class SamPrelabelPayload(BaseModel):
    name: str
    backend_id: Optional[str] = None
    prompts: Optional[dict[str, Any]] = None
    text: Optional[str] = None  # alias → prompts.text (SAM3)
    apply: bool = True
    default_cls: Optional[int] = None
    # replace_class: 只替换同类别，保留其它类（多轮标注默认）
    # append: 全部保留并追加
    # replace_all: 整页覆盖（旧行为）
    merge: str = "replace_class"
    # 浏览器当前多边形（含未落盘编辑）；优先于磁盘作 merge 基底，避免删/改丢失
    existing_polygons: Optional[list[dict[str, Any]]] = None


class SamInteractPayload(BaseModel):
    name: str
    backend_id: Optional[str] = None
    points: list[list[float]]
    labels: list[int]
    box: Optional[list[float]] = None
    prompts: Optional[dict[str, Any]] = None
    text: Optional[str] = None  # alias → prompts.text
    cls: Optional[int] = None
    apply_index: Optional[int] = None  # None=don't save; -1=append; >=0 replace


class HardCasePayload(BaseModel):
    name: str
    note: str = ""
    prompts: Optional[dict[str, Any]] = None
    refine_count: int = 0


def _schedule_process_exit(*, restart: bool, delay_s: float = 0.45) -> None:
    def _worker() -> None:
        time.sleep(delay_s)
        if restart:
            try:
                RESTART_FLAG_PATH.write_text("1\n", encoding="utf-8")
            except Exception:  # noqa: BLE001
                logger.exception("failed to write restart flag")
        try:
            os.kill(os.getpid(), signal.SIGTERM)
        except Exception:  # noqa: BLE001
            os._exit(0)

    threading.Thread(target=_worker, daemon=True, name="fast-label-exit").start()


@app.get("/api/health")
def health() -> dict[str, Any]:
    return get_service().health()


@app.post("/api/system/restart")
def api_system_restart() -> dict[str, Any]:
    _schedule_process_exit(restart=True)
    return {"ok": True, "action": "restart", "message": "backend restarting"}


@app.post("/api/system/shutdown")
def api_system_shutdown() -> dict[str, Any]:
    if RESTART_FLAG_PATH.exists():
        try:
            RESTART_FLAG_PATH.unlink()
        except Exception:  # noqa: BLE001
            pass
    _schedule_process_exit(restart=False)
    return {"ok": True, "action": "shutdown", "message": "backend shutting down"}


@app.get("/api/config")
@app.get("/api/settings")
def api_get_settings() -> dict[str, Any]:
    return get_service().public_config()


@app.put("/api/settings")
def api_put_settings(body: SettingsPayload) -> dict[str, Any]:
    try:
        data = body.model_dump(exclude_none=True)
        if "sam" in data and data["sam"] is not None:
            data["sam"] = {k: v for k, v in data["sam"].items() if v is not None}
        if "assist" in data and data["assist"] is not None:
            data["assist"] = {k: v for k, v in data["assist"].items() if v is not None}
        return get_service().update_settings(data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.put("/api/classes")
def put_classes(body: ClassesPayload) -> dict[str, Any]:
    try:
        cfg = get_service().set_classes(body.classes)
        return {"classes": cfg["classes"]}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/images")
def api_images() -> dict[str, Any]:
    return get_service().list_images()


@app.get("/api/image/{name}")
def api_image_file(name: str) -> FileResponse:
    svc = get_service()
    try:
        path = svc.image_path(name)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return FileResponse(path, media_type=svc.image_media_type(path))


@app.get("/api/labels/{name}")
def api_get_labels(name: str) -> dict[str, Any]:
    try:
        return get_service().get_labels(name)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.put("/api/labels/{name}")
def api_put_labels(name: str, body: BoxesPayload) -> dict[str, Any]:
    try:
        return get_service().put_labels(name, body.boxes)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, f"bad box: {exc}") from exc


@app.get("/api/labels_seg/{name}")
def api_get_labels_seg(name: str) -> dict[str, Any]:
    try:
        return get_service().get_labels_seg(name)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.put("/api/labels_seg/{name}")
def api_put_labels_seg(name: str, body: PolygonsPayload) -> dict[str, Any]:
    try:
        return get_service().put_labels_seg(name, body.polygons)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, f"bad polygon: {exc}") from exc


@app.get("/api/sam/health")
def api_sam_health(backend_id: Optional[str] = None) -> dict[str, Any]:
    return get_service().sam_health(backend_id)


@app.post("/api/sam/prelabel")
def api_sam_prelabel(body: SamPrelabelPayload) -> dict[str, Any]:
    try:
        prompts = dict(body.prompts or {})
        if body.text is not None and "text" not in prompts:
            prompts["text"] = body.text
        return get_service().sam_prelabel(
            body.name,
            backend_id=body.backend_id,
            prompts=prompts,
            apply=body.apply,
            default_cls=body.default_cls,
            merge=body.merge or "replace_class",
            existing_polygons=body.existing_polygons,
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc
    except sam_client.SamClientError as exc:
        code = 504 if exc.status is None else min(599, max(502, exc.status if exc.status >= 400 else 502))
        if exc.status and 400 <= exc.status < 500:
            code = exc.status
        raise HTTPException(code, str(exc)) from exc


@app.post("/api/sam/interact")
def api_sam_interact(body: SamInteractPayload) -> dict[str, Any]:
    try:
        prompts = dict(body.prompts or {})
        if body.text is not None and "text" not in prompts:
            prompts["text"] = body.text
        return get_service().sam_interact(
            body.name,
            backend_id=body.backend_id,
            points=body.points,
            labels=body.labels,
            box=body.box,
            prompts=prompts,
            cls=body.cls,
            apply_index=body.apply_index,
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc
    except sam_client.SamClientError as exc:
        code = 504 if exc.status is None else min(599, max(502, exc.status if exc.status >= 400 else 502))
        if exc.status and 400 <= exc.status < 500:
            code = exc.status
        raise HTTPException(code, str(exc)) from exc


@app.post("/api/hard_cases")
def api_hard_cases(body: HardCasePayload) -> dict[str, Any]:
    try:
        return get_service().archive_hard_case(
            body.name,
            note=body.note,
            prompts=body.prompts,
            refine_count=body.refine_count,
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(409, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/import/inbox")
def api_inbox_status(path: Optional[str] = None) -> dict[str, Any]:
    return get_service().inbox_status(path)


@app.post("/api/ingest")
def api_ingest(body: IngestPayload | None = None) -> dict[str, Any]:
    body = body or IngestPayload()
    try:
        return get_service().ingest(path=body.path, persist=body.persist)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/upload")
async def api_upload(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    return get_service().upload(files)


@app.get("/api/export/validate")
def api_export_validate() -> dict[str, Any]:
    return get_service().validate_export()


@app.get("/api/export/validate_seg")
def api_export_validate_seg() -> dict[str, Any]:
    return get_service().validate_export_seg()


@app.post("/api/export/rs-detect")
def api_export(body: ExportPayload | None = None) -> dict[str, Any]:
    from fastapi.responses import JSONResponse

    from fast_label.export import ExportNeedsConfirm

    body = body or ExportPayload()
    try:
        return get_service().export_rs_detect(val_ratio=body.val_ratio, force=body.force)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ExportNeedsConfirm as exc:
        return JSONResponse(
            status_code=409,
            content={
                **exc.report,
                "ok": False,
                "needs_confirm": True,
                "detail": str(exc),
            },
        )
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/export/rs-detect-seg")
def api_export_seg(body: ExportPayload | None = None) -> dict[str, Any]:
    from fastapi.responses import JSONResponse

    from fast_label.export import ExportNeedsConfirm

    body = body or ExportPayload()
    try:
        return get_service().export_rs_detect_seg(val_ratio=body.val_ratio, force=body.force)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ExportNeedsConfirm as exc:
        return JSONResponse(
            status_code=409,
            content={
                **exc.report,
                "ok": False,
                "needs_confirm": True,
                "detail": str(exc),
            },
        )
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/import/captures")
def api_captures_status(path: Optional[str] = None) -> dict[str, Any]:
    return get_service().captures_status(path)


@app.post("/api/import/captures")
def api_import_captures(body: ImportCapturesPayload | None = None) -> dict[str, Any]:
    body = body or ImportCapturesPayload()
    try:
        return get_service().import_captures(
            only_missing=body.only_missing,
            path=body.path,
            persist=body.persist,
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


def _mount_frontend() -> None:
    ensure_dirs()
    if WEB_STATIC.exists() and (WEB_STATIC / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(WEB_STATIC), html=True), name="web")
        logger.info("Serving web public from %s", WEB_STATIC)


_mount_frontend()


def main() -> None:
    from fast_label.config import load_config

    cfg = load_config()
    host = str(os.environ.get("FAST_LABEL_WEB_HOST") or cfg["host"])
    port = int(os.environ.get("FAST_LABEL_WEB_PORT") or cfg["port"])
    uvicorn.run("fast_label.api.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
