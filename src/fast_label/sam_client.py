from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


class SamClientError(Exception):
    def __init__(self, message: str, *, status: int | None = None, body: Any = None) -> None:
        super().__init__(message)
        self.status = status
        self.body = body


def _auth_headers(token: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def image_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def post_json(
    base_url: str,
    path: str,
    payload: dict[str, Any],
    *,
    token: str = "",
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        **_auth_headers(token),
    }
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        body: Any = None
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            body = None
        detail = ""
        if isinstance(body, dict):
            detail = str(body.get("detail") or body.get("message") or "")
        raise SamClientError(
            detail or f"SAM HTTP {exc.code}",
            status=exc.code,
            body=body,
        ) from exc
    except urllib.error.URLError as exc:
        raise SamClientError(f"SAM unreachable: {exc.reason}") from exc
    except TimeoutError as exc:
        raise SamClientError("SAM request timed out") from exc


def get_json(
    base_url: str,
    path: str,
    *,
    token: str = "",
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    headers = {"Accept": "application/json", **_auth_headers(token)}
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raise SamClientError(f"SAM HTTP {exc.code}", status=exc.code) from exc
    except urllib.error.URLError as exc:
        raise SamClientError(f"SAM unreachable: {exc.reason}") from exc


def health(cfg_sam: dict[str, Any]) -> dict[str, Any]:
    return get_json(
        str(cfg_sam.get("base_url") or ""),
        "/health",
        token=str(cfg_sam.get("token") or ""),
        timeout_s=min(10.0, float(cfg_sam.get("timeout_s") or 60)),
    )


def prelabel(
    cfg_sam: dict[str, Any],
    *,
    image_path: Path,
    prompts: dict[str, Any] | None = None,
    max_side: int | None = None,
) -> dict[str, Any]:
    prompts = dict(prompts or {})
    payload: dict[str, Any] = {
        "image_b64": image_to_b64(image_path),
        "image_name": image_path.name,
        "coord_space": "normalized",
        "prompts": prompts,
    }
    # top-level alias for SAM3 text-prompt backends
    if prompts.get("text") is not None:
        payload["text"] = prompts.get("text")
    side = max_side if max_side is not None else cfg_sam.get("prelabel_max_side")
    if side:
        payload["max_side"] = int(side)
    return post_json(
        str(cfg_sam["base_url"]),
        "/v1/prelabel",
        payload,
        token=str(cfg_sam.get("token") or ""),
        timeout_s=float(cfg_sam.get("timeout_s") or 60),
    )


def interact(
    cfg_sam: dict[str, Any],
    *,
    image_path: Path,
    points: list[list[float]],
    labels: list[int],
    box: list[float] | None = None,
    prompts: dict[str, Any] | None = None,
    max_side: int | None = None,
) -> dict[str, Any]:
    prompts = dict(prompts or {})
    payload: dict[str, Any] = {
        "image_b64": image_to_b64(image_path),
        "image_name": image_path.name,
        "points": points,
        "labels": labels,
        "coord_space": "normalized",
        "prompts": prompts,
    }
    if box:
        payload["box"] = box
        prompts.setdefault("box", box)
        payload["prompts"] = prompts
    if prompts.get("text") is not None:
        payload["text"] = prompts.get("text")
    side = max_side if max_side is not None else cfg_sam.get("prelabel_max_side")
    if side:
        payload["max_side"] = int(side)
    return post_json(
        str(cfg_sam["base_url"]),
        "/v1/interact",
        payload,
        token=str(cfg_sam.get("token") or ""),
        timeout_s=float(cfg_sam.get("timeout_s") or 60),
    )
