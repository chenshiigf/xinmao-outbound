"""FastAPI web server for Xinmao's 3-step Docker-ready outbound workbench."""

from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
import threading
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .config import DEFAULT_VL_MODEL
from .credentials import CredentialError, read_api_key
from .outbound_service import OutboundService

ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_UPLOAD_COUNT = 30
SESSION_COOKIE_NAME = "xinmao_session"
STATIC_INDEX_PATH = Path(__file__).resolve().parents[2] / "frontend" / "index.html"


class LoginBody(BaseModel):
    access_key: str


class ItemPatchBody(BaseModel):
    customer_code: str | None = None
    formal_code: str | None = None
    field_qty: str | None = None
    delivery_qty: str | None = None
    remark: str | None = None
    match_confirmed: bool | None = None


class RecropBody(BaseModel):
    source_image: str
    bbox: list[float]


class AddItemBody(BaseModel):
    customer_code: str = ""
    field_qty: str = ""
    delivery_qty: str = ""
    remark: str = ""
    source_image: str | None = None
    bbox: list[float] | None = None


class ExportBody(BaseModel):
    customer_name: str | None = None
    delivery_no: str | None = None


class VLSettingsBody(BaseModel):
    model: str | None = None
    api_key: str | None = None
    clear_api_key: bool = False
    endpoint: str | None = None
    reset_defaults: bool = False


def _session_token(access_key: str) -> str:
    return hmac.new(
        access_key.encode("utf-8"),
        b"xinmao-outbound-session-v1",
        hashlib.sha256,
    ).hexdigest()


def _is_authenticated(request: Request, access_key: str) -> bool:
    if not access_key:
        return True
    cookie = request.cookies.get(SESSION_COOKIE_NAME, "")
    expected = _session_token(access_key)
    return bool(cookie) and hmac.compare_digest(cookie, expected)


def _check_api_key_configured(service: OutboundService) -> bool:
    if service.embed_fn is not None and service.vl_fn is not None:
        return True
    if service.get_vl_settings().get("custom_api_key_set"):
        return True
    try:
        read_api_key()
        return True
    except CredentialError:
        return False


async def _read_validated_uploads(files: list[UploadFile], label: str) -> list[tuple[str, bytes]]:
    if len(files) > MAX_UPLOAD_COUNT:
        raise HTTPException(status_code=400, detail=f"{label}最多一次上传 {MAX_UPLOAD_COUNT} 张")
    out: list[tuple[str, bytes]] = []
    for up in files:
        fname = up.filename or "upload.jpg"
        suffix = Path(fname).suffix.lower()
        if suffix and suffix not in ALLOWED_IMAGE_SUFFIXES:
            raise HTTPException(status_code=400, detail=f"不支持的图片格式: {fname}")
        data = await up.read()
        if not data:
            raise HTTPException(status_code=400, detail=f"图片文件为空: {fname}")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail=f"单张图片超过 20MB 限制: {fname}")
        out.append((fname, data))
    return out


def create_app(
    service: OutboundService | None = None,
    *,
    access_key: str | None = None,
) -> FastAPI:
    ttl_raw = os.environ.get("XINMAO_WORK_TTL_DAYS", "7")
    try:
        ttl_days = int(ttl_raw)
    except ValueError:
        ttl_days = 7

    svc = service or OutboundService(ttl_days=ttl_days)
    configured_key = (
        access_key if access_key is not None else os.environ.get("APP_ACCESS_KEY", "")
    ).strip()

    app = FastAPI(title="鑫茂出库视觉核对工作台", version="1.0.0")

    @app.middleware("http")
    async def _auth_guard(request: Request, call_next):
        path = request.url.path
        if (
            configured_key
            and path.startswith("/api/")
            and path not in ("/api/health", "/api/auth/login", "/api/auth/logout")
            and not _is_authenticated(request, configured_key)
        ):
            from fastapi.responses import JSONResponse

            return JSONResponse(status_code=401, content={"detail": "请输入访问口令后再操作"})
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    async def index_page() -> HTMLResponse:
        if not STATIC_INDEX_PATH.is_file():
            raise HTTPException(status_code=500, detail="Frontend page missing")
        return HTMLResponse(STATIC_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        vl_info = svc.get_vl_settings()
        return {
            "ok": True,
            "auth_required": bool(configured_key),
            "authenticated": _is_authenticated(request, configured_key),
            "api_key_configured": _check_api_key_configured(svc),
            "vl_model": vl_info["model"] or DEFAULT_VL_MODEL,
            "vl_custom_key_set": vl_info["custom_api_key_set"],
            "index": svc.index_cache.stats(),
        }

    @app.get("/api/settings/vl")
    async def get_vl_settings() -> dict[str, Any]:
        return svc.get_vl_settings()

    @app.post("/api/settings/vl")
    async def update_vl_settings(body: VLSettingsBody) -> dict[str, Any]:
        try:
            return svc.update_vl_settings(
                model=body.model,
                api_key=body.api_key,
                clear_api_key=body.clear_api_key,
                endpoint=body.endpoint,
                reset_defaults=body.reset_defaults,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/api/auth/login")
    async def auth_login(body: LoginBody, response: Response) -> dict[str, Any]:
        if not configured_key:
            return {"authenticated": True}
        if not hmac.compare_digest(body.access_key.strip(), configured_key):
            raise HTTPException(status_code=401, detail="访问口令不正确")
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=_session_token(configured_key),
            httponly=True,
            samesite="lax",
            max_age=7 * 86400,
        )
        return {"authenticated": True}

    @app.post("/api/auth/logout")
    async def auth_logout(response: Response) -> dict[str, Any]:
        response.delete_cookie(SESSION_COOKIE_NAME)
        return {"authenticated": False}

    @app.post("/api/tasks")
    async def create_task(
        customer_name: str = Form(default=""),
        delivery_no: str = Form(default=""),
        field_images: list[UploadFile] = File(...),
        delivery_images: list[UploadFile] = File(default=[]),
    ) -> dict[str, Any]:
        field_bytes = await _read_validated_uploads(field_images, "现场下单图")
        delivery_bytes = await _read_validated_uploads(delivery_images, "仓管出库单") if delivery_images else []
        try:
            session = svc.create_task(
                customer_name=customer_name,
                delivery_no=delivery_no,
                field_files=field_bytes,
                delivery_files=delivery_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

        worker = threading.Thread(
            target=svc.run_task_pipeline,
            args=(session["task_id"],),
            daemon=True,
        )
        worker.start()
        return {"task_id": session["task_id"], "status": session["status"]}

    @app.get("/api/tasks/{task_id}")
    async def get_task(task_id: str) -> dict[str, Any]:
        try:
            return svc.get_task(task_id)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

    @app.patch("/api/tasks/{task_id}/items/{item_id}")
    async def patch_item(task_id: str, item_id: str, body: ItemPatchBody) -> dict[str, Any]:
        try:
            return svc.update_item(task_id, item_id, body.model_dump(exclude_unset=True))
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

    @app.post("/api/tasks/{task_id}/items/{item_id}/recrop")
    async def recrop_item(task_id: str, item_id: str, body: RecropBody) -> dict[str, Any]:
        try:
            return svc.recrop_and_search(
                task_id,
                item_id,
                source_image_rel=body.source_image,
                bbox_norm_1000=body.bbox,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/api/tasks/{task_id}/items")
    async def add_item(task_id: str, body: AddItemBody) -> dict[str, Any]:
        try:
            return svc.add_item(
                task_id,
                customer_code=body.customer_code,
                field_qty=body.field_qty,
                delivery_qty=body.delivery_qty,
                remark=body.remark,
                source_image_rel=body.source_image,
                bbox_norm_1000=body.bbox,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.delete("/api/tasks/{task_id}/items/{item_id}")
    async def delete_item(task_id: str, item_id: str) -> dict[str, Any]:
        try:
            return svc.delete_item(task_id, item_id)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

    @app.post("/api/tasks/{task_id}/export")
    async def export_task(task_id: str, body: ExportBody | None = None) -> dict[str, Any]:
        try:
            return svc.export_task(
                task_id,
                customer_name=body.customer_name if body else None,
                delivery_no=body.delivery_no if body else None,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/api/catalog/lookup")
    async def catalog_lookup(q: str = Query(default="", max_length=64)) -> dict[str, Any]:
        try:
            items = svc.index_cache.lookup_products(q, limit=20)
            return {"items": items}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None

    @app.get("/api/catalog/images/{rel_path:path}")
    async def catalog_image(rel_path: str) -> FileResponse:
        target = (svc.image_root / rel_path).resolve()
        if not target.is_relative_to(svc.image_root) or not target.is_file():
            raise HTTPException(status_code=404, detail="Catalog image not found")
        return FileResponse(target)

    @app.get("/api/tasks/{task_id}/files/{rel_path:path}")
    async def task_file(task_id: str, rel_path: str, download: int = 0) -> FileResponse:
        try:
            target = svc.resolve_task_file(task_id, rel_path)
        except (ValueError, FileNotFoundError):
            raise HTTPException(status_code=404, detail="File not found") from None
        headers = None
        if download == 1:
            encoded = quote(target.name)
            headers = {"Content-Disposition": f"attachment; filename*=UTF-8''{encoded}"}
        return FileResponse(target, headers=headers)

    return app


app = create_app()
