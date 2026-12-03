"""Stateless session-based outbound workflow service and read-only index cache."""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
import uuid

from .config import (
    DASHSCOPE_EMBED_ENDPOINT,
    DASHSCOPE_VL_ENDPOINT,
    DEFAULT_DATA_ROOT,
    DEFAULT_DB_PATH,
    DEFAULT_HIGH_CONFIDENCE_SCORE,
    DEFAULT_IMAGE_ROOT,
    DEFAULT_MIN_CONFIDENCE_MARGIN,
    DEFAULT_TOP_K,
    DEFAULT_VL_MODEL,
    DEFAULT_WORK_DIR,
    MODEL_NAME,
    PREPROCESS_VERSION,
    VECTOR_DIMENSION,
    assert_safe_output_dir,
    utc_now_iso,
)
from .credentials import CredentialError, read_api_key, validate_api_key
from .embed_client import normalize_vector, prepare_image, request_embedding
from .picking_sheet import compare_quantities, parse_quantity_spec, render_picking_sheet_from_search
from .vector_index import IndexCache, evaluate_uncertainty
from .vision_parser import (
    crop_image_norm,
    merge_field_and_delivery,
    normalize_bbox,
    parse_delivery_sheet_image,
    parse_field_order_image,
    save_normalized_original,
)

TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


def _safe_slug(text: str, max_len: int = 32) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (text or "").strip()).strip("_")
    return (cleaned or "item")[:max_len]


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _extract_target_packings(field_qty: str, delivery_qty: str) -> set[int]:
    targets: set[int] = set()
    for raw in (field_qty, delivery_qty):
        parsed = parse_quantity_spec(raw)
        if parsed.packing_qty and parsed.packing_qty > 0:
            targets.add(parsed.packing_qty)
    return targets


def _parse_int_remark(remark: object) -> int | None:
    if remark is None:
        return None
    s = str(remark).strip()
    if s.isdigit():
        val = int(s)
        return val if val > 0 else None
    return None


def _annotate_candidates_packing(
    candidates: list[dict],
    field_qty: str,
    delivery_qty: str,
) -> list[dict]:
    targets = _extract_target_packings(field_qty, delivery_qty)
    annotated: list[dict] = []
    for cand in candidates:
        prods_out: list[dict] = []
        cand_match = False
        for prod in cand.get("products", []):
            pack_qtys = [
                int(pk["packing_qty"])
                for pk in prod.get("packagings", [])
                if pk.get("packing_qty") is not None
            ]
            remark_qty = _parse_int_remark(prod.get("remark"))
            source: str | None = None
            if targets and any(q in targets for q in pack_qtys):
                source = "packaging"
            elif targets and remark_qty is not None and remark_qty in targets:
                source = "remark"
            p_match = source is not None
            if p_match:
                cand_match = True
            prods_out.append({**prod, "packing_match": p_match, "packing_match_source": source})
        annotated.append({**cand, "packing_match": cand_match, "products": prods_out})
    return annotated


def _pick_suggested_code(active_candidates: list[dict]) -> str:
    if not active_candidates:
        return ""
    top1 = active_candidates[0]
    top1_sim = float(top1.get("similarity") or 0.0)
    if top1_sim < 0.75:
        return ""
    prods = top1.get("products", [])
    for prod in prods:
        if prod.get("packing_match"):
            return str(prod["product_code"])
    if top1_sim >= 0.85:
        tied_matches: list[str] = []
        for cand in active_candidates:
            if top1_sim - float(cand.get("similarity") or 0.0) <= 0.03:
                for prod in cand.get("products", []):
                    if prod.get("packing_match"):
                        tied_matches.append(str(prod["product_code"]))
        if len(tied_matches) == 1:
            return tied_matches[0]
    if prods:
        return str(prods[0]["product_code"])
    return ""


class OutboundService:
    """Orchestrates stateless outbound tasks without a business database."""

    def __init__(
        self,
        *,
        db_path: Path | str = DEFAULT_DB_PATH,
        image_root: Path | str = DEFAULT_IMAGE_ROOT,
        work_dir: Path | str = DEFAULT_WORK_DIR,
        data_root: Path | str = DEFAULT_DATA_ROOT,
        vl_model: str = DEFAULT_VL_MODEL,
        vl_endpoint: str = DASHSCOPE_VL_ENDPOINT,
        embed_endpoint: str = DASHSCOPE_EMBED_ENDPOINT,
        ttl_days: int = 7,
        credential_reader=None,
        embed_fn=None,
        vl_fn=None,
        transport=None,
    ):
        self.db_path = Path(db_path).resolve()
        self.image_root = Path(image_root).resolve()
        self.data_root = Path(data_root).resolve()
        self.work_dir = assert_safe_output_dir(work_dir, data_root=self.data_root)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.vl_model = vl_model
        self.vl_endpoint = vl_endpoint
        self._default_vl_model = vl_model
        self._default_vl_endpoint = vl_endpoint
        self._custom_vl_api_key: str | None = None
        self._vl_config_lock = threading.Lock()
        self.embed_endpoint = embed_endpoint
        self.ttl_days = ttl_days
        self.credential_reader = credential_reader
        self.embed_fn = embed_fn
        self.vl_fn = vl_fn
        self.transport = transport
        self.index_cache = IndexCache(self.db_path)
        self._locks_guard = threading.Lock()
        self._task_locks: dict[str, threading.Lock] = {}

    def get_vl_settings(self) -> dict[str, object]:
        """Return current in-memory VL model configuration without ever exposing raw API keys."""
        with self._vl_config_lock:
            return {
                "model": self.vl_model,
                "endpoint": self.vl_endpoint,
                "custom_api_key_set": bool(self._custom_vl_api_key),
                "default_model": self._default_vl_model,
                "default_endpoint": self._default_vl_endpoint,
            }

    def update_vl_settings(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        clear_api_key: bool = False,
        endpoint: str | None = None,
        reset_defaults: bool = False,
    ) -> dict[str, object]:
        """Update runtime VL model, API key, and endpoint strictly in process memory."""
        with self._vl_config_lock:
            if reset_defaults:
                self.vl_model = self._default_vl_model
                self.vl_endpoint = self._default_vl_endpoint
                self._custom_vl_api_key = None
            else:
                if model is not None:
                    cleaned_model = model.strip()
                    if not cleaned_model or len(cleaned_model) > 128:
                        raise ValueError("模型名称不能为空且不超过 128 字符")
                    self.vl_model = cleaned_model
                if endpoint is not None:
                    cleaned_ep = endpoint.strip()
                    if not cleaned_ep:
                        self.vl_endpoint = self._default_vl_endpoint
                    elif not cleaned_ep.startswith(("http://", "https://")):
                        raise ValueError("API 地址必须以 http:// 或 https:// 开头")
                    else:
                        self.vl_endpoint = cleaned_ep
                if clear_api_key:
                    self._custom_vl_api_key = None
                elif api_key is not None and api_key.strip():
                    try:
                        self._custom_vl_api_key = validate_api_key(api_key.strip())
                    except CredentialError as exc:
                        raise ValueError(str(exc)) from None
        return self.get_vl_settings()

    def _get_vl_runtime(self) -> tuple[str, str, str | None]:
        with self._vl_config_lock:
            return self.vl_model, self.vl_endpoint, self._custom_vl_api_key

    def _get_task_lock(self, task_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._task_locks.get(task_id)
            if lock is None:
                lock = threading.Lock()
                self._task_locks[task_id] = lock
            return lock

    def _task_dir(self, task_id: str) -> Path:
        if not TASK_ID_RE.match(task_id):
            raise ValueError(f"Invalid task_id: {task_id!r}")
        target = (self.work_dir / task_id).resolve()
        if target.parent != self.work_dir or not target.is_dir():
            raise FileNotFoundError(f"Task not found: {task_id}")
        return target

    def resolve_task_file(self, task_id: str, rel_path: str) -> Path:
        task_dir = self._task_dir(task_id)
        candidate = (task_dir / rel_path).resolve()
        if not candidate.is_relative_to(task_dir) or not candidate.is_file():
            raise FileNotFoundError(f"Task file not found: {rel_path}")
        return candidate

    def _read_session(self, task_id: str) -> dict:
        session_path = self._task_dir(task_id) / "session.json"
        if not session_path.is_file():
            raise FileNotFoundError(f"Session file missing for task: {task_id}")
        return json.loads(session_path.read_text(encoding="utf-8"))

    def _write_session(self, task_id: str, session: dict) -> dict:
        session["updated_at"] = utc_now_iso()
        session_path = self._task_dir(task_id) / "session.json"
        _atomic_write_json(session_path, session)
        return session

    def _resolve_api_key(self) -> str:
        if self.credential_reader is not None:
            return self.credential_reader()
        return read_api_key()

    def _resolve_embed_api_key(self, custom_vl_key: str | None = None) -> str:
        try:
            return self._resolve_api_key()
        except CredentialError:
            if custom_vl_key:
                return custom_vl_key
            raise

    def cleanup_expired_tasks(self, *, now_ts: float | None = None) -> list[str]:
        """Remove only web-created task_* directories containing session.json past TTL."""
        if self.ttl_days <= 0 or not self.work_dir.is_dir():
            return []
        cutoff = (now_ts if now_ts is not None else time.time()) - self.ttl_days * 86400.0
        removed: list[str] = []
        for entry in self.work_dir.iterdir():
            if not entry.is_dir() or not entry.name.startswith("task_"):
                continue
            session_file = entry / "session.json"
            if not session_file.is_file():
                continue
            try:
                if session_file.stat().st_mtime < cutoff:
                    shutil.rmtree(entry, ignore_errors=True)
                    removed.append(entry.name)
            except OSError:
                continue
        return removed

    def create_task(
        self,
        *,
        customer_name: str,
        delivery_no: str,
        field_files: list[tuple[str, bytes]],
        delivery_files: list[tuple[str, bytes]],
    ) -> dict:
        if not field_files:
            raise ValueError("请至少上传 1 张【现场拍摄商品下单图】")
        self.cleanup_expired_tasks()

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        task_id = f"task_{stamp}_{uuid.uuid4().hex[:6]}"
        task_dir = (self.work_dir / task_id).resolve()
        (task_dir / "originals" / "field").mkdir(parents=True, exist_ok=True)
        (task_dir / "originals" / "delivery").mkdir(parents=True, exist_ok=True)
        (task_dir / "crops").mkdir(parents=True, exist_ok=True)
        (task_dir / "out").mkdir(parents=True, exist_ok=True)

        field_meta: list[dict] = []
        for idx, (fname, raw_bytes) in enumerate(field_files, start=1):
            rel = f"originals/field/{idx:03d}.jpg"
            w, h = save_normalized_original(raw_bytes, task_dir / rel)
            field_meta.append({"rel_path": rel, "original_name": fname, "width": w, "height": h})

        delivery_meta: list[dict] = []
        for idx, (fname, raw_bytes) in enumerate(delivery_files, start=1):
            rel = f"originals/delivery/{idx:03d}.jpg"
            w, h = save_normalized_original(raw_bytes, task_dir / rel)
            delivery_meta.append({"rel_path": rel, "original_name": fname, "width": w, "height": h})

        now_iso = utc_now_iso()
        session = {
            "task_id": task_id,
            "status": "queued",
            "progress_message": "任务已创建，等待开始解析...",
            "error_message": None,
            "customer_name": (customer_name or "").strip(),
            "delivery_no": (delivery_no or "").strip(),
            "created_at": now_iso,
            "updated_at": now_iso,
            "field_images": field_meta,
            "delivery_images": delivery_meta,
            "items": [],
            "exports": None,
        }
        _atomic_write_json(task_dir / "session.json", session)
        return session

    def get_task(self, task_id: str) -> dict:
        with self._get_task_lock(task_id):
            return self._read_session(task_id)

    def _search_crop(
        self,
        crop_abs_path: Path,
        *,
        customer_code: str,
        field_qty: str,
        delivery_qty: str,
        api_key: str | None,
    ) -> dict:
        raw_bytes = crop_abs_path.read_bytes()
        prep = prepare_image(raw_bytes)
        if self.embed_fn is not None:
            q_vec, _ = normalize_vector(self.embed_fn(prep.jpeg_bytes, customer_code))
        else:
            assert api_key is not None
            res = request_embedding(
                prep.jpeg_bytes,
                api_key,
                model=MODEL_NAME,
                dimension=VECTOR_DIMENSION,
                endpoint=self.embed_endpoint,
                transport=self.transport,
            )
            q_vec = res.vector

        active_raw, inactive_raw = self.index_cache.search_both(q_vec, top_k=DEFAULT_TOP_K)
        active_cands = _annotate_candidates_packing(active_raw, field_qty, delivery_qty)
        inactive_cands = _annotate_candidates_packing(inactive_raw, field_qty, delivery_qty)
        review_status, reasons = evaluate_uncertainty(
            active_cands,
            high_threshold=DEFAULT_HIGH_CONFIDENCE_SCORE,
            margin_threshold=DEFAULT_MIN_CONFIDENCE_MARGIN,
        )
        return {
            "review_status": review_status,
            "uncertainty_reasons": reasons,
            "active_candidates": active_cands,
            "inactive_candidates": inactive_cands,
            "suggested_code": _pick_suggested_code(active_cands),
        }

    def run_task_pipeline(self, task_id: str) -> dict:
        task_dir = self._task_dir(task_id)
        vl_model, vl_endpoint, custom_vl_key = self._get_vl_runtime()
        vl_api_key: str | None = None
        embed_api_key: str | None = None
        try:
            with self._get_task_lock(task_id):
                session = self._read_session(task_id)
                session["status"] = "parsing_field"
                session["progress_message"] = "正在识别现场下单图中的商品位置与手写货号数量..."
                self._write_session(task_id, session)

            if self.vl_fn is None:
                vl_api_key = custom_vl_key or self._resolve_api_key()
            if self.embed_fn is None:
                embed_api_key = self._resolve_embed_api_key(custom_vl_key)

            # 1. Parse field order photos & crop detected items
            parsed_field_items: list[dict] = []
            crop_seq = 0
            for img_meta in session["field_images"]:
                img_rel = img_meta["rel_path"]
                img_abs = task_dir / img_rel
                if self.vl_fn is not None:
                    vl_res = self.vl_fn("field", img_abs)
                else:
                    assert vl_api_key is not None
                    vl_res = parse_field_order_image(
                        img_abs,
                        vl_api_key,
                        model=vl_model,
                        endpoint=vl_endpoint,
                        transport=self.transport,
                    )
                detected = vl_res.get("items") or []
                if not detected:
                    crop_seq += 1
                    crop_rel = f"crops/{crop_seq:03d}_manual.jpg"
                    crop_image_norm(img_abs, [0, 0, 1000, 1000], task_dir / crop_rel, pad_ratio=0.0)
                    parsed_field_items.append(
                        {
                            "customer_code": f"待识别_{crop_seq}",
                            "field_qty": "",
                            "remark": "未自动检测到商品框，请拉框重裁",
                            "source_image": img_rel,
                            "bbox": [0, 0, 1000, 1000],
                            "crop_image": crop_rel,
                        }
                    )
                    continue

                w, h = img_meta["width"], img_meta["height"]
                for entry in detected:
                    crop_seq += 1
                    cust_code = str(entry.get("customer_code") or "").strip() or f"UNKNOWN_{crop_seq}"
                    normed = normalize_bbox(entry.get("bbox"), w, h)
                    bbox_norm = normed[0] if normed else [0, 0, 1000, 1000]
                    remark = str(entry.get("remark") or "").strip()
                    if normed is None:
                        remark = f"{remark}; 框选坐标无效，请拉框重裁".lstrip("; ")
                    crop_rel = f"crops/{crop_seq:03d}_{_safe_slug(cust_code)}.jpg"
                    crop_image_norm(img_abs, bbox_norm, task_dir / crop_rel)
                    parsed_field_items.append(
                        {
                            "customer_code": cust_code,
                            "field_qty": str(entry.get("field_qty") or "").strip(),
                            "remark": remark,
                            "source_image": img_rel,
                            "bbox": bbox_norm,
                            "crop_image": crop_rel,
                        }
                    )

            # 2. Parse warehouse delivery sheets (if uploaded)
            parsed_delivery_items: list[dict] = []
            if session["delivery_images"]:
                with self._get_task_lock(task_id):
                    session = self._read_session(task_id)
                    session["status"] = "parsing_delivery"
                    session["progress_message"] = "正在识别仓管出库单实际数量与备注..."
                    self._write_session(task_id, session)

                for img_meta in session["delivery_images"]:
                    img_abs = task_dir / img_meta["rel_path"]
                    if self.vl_fn is not None:
                        del_res = self.vl_fn("delivery", img_abs)
                    else:
                        assert vl_api_key is not None
                        del_res = parse_delivery_sheet_image(
                            img_abs,
                            vl_api_key,
                            model=vl_model,
                            endpoint=vl_endpoint,
                            transport=self.transport,
                        )
                    if not session["customer_name"] and del_res.get("customer_name"):
                        session["customer_name"] = str(del_res["customer_name"]).strip()
                    if not session["delivery_no"] and del_res.get("delivery_no"):
                        session["delivery_no"] = str(del_res["delivery_no"]).strip()
                    for entry in del_res.get("items") or []:
                        parsed_delivery_items.append(entry)

            # 3. Merge & run single-embedding dual vector search
            merged_rows = merge_field_and_delivery(parsed_field_items, parsed_delivery_items)
            with self._get_task_lock(task_id):
                session["status"] = "searching"
                session["progress_message"] = f"正在比对向量索引库（共 {len(merged_rows)} 项）..."
                self._write_session(task_id, session)

            items_out: list[dict] = []
            for idx, row in enumerate(merged_rows, start=1):
                item_id = f"item_{idx:03d}"
                crop_rel = row.get("crop_image")
                field_qty = row["field_qty"]
                delivery_qty = row["delivery_qty"]
                comp = asdict(compare_quantities(field_qty, delivery_qty))

                if crop_rel:
                    try:
                        search_info = self._search_crop(
                            task_dir / crop_rel,
                            customer_code=row["customer_code"],
                            field_qty=field_qty,
                            delivery_qty=delivery_qty,
                            api_key=embed_api_key,
                        )
                    except Exception as exc:
                        err_txt = str(exc)
                        for secret in (embed_api_key, vl_api_key):
                            if secret:
                                err_txt = err_txt.replace(secret, "[REDACTED]")
                        search_info = {
                            "review_status": "QUERY_FAILED",
                            "uncertainty_reasons": [f"检索失败: {type(exc).__name__}: {err_txt[:160]}"],
                            "active_candidates": [],
                            "inactive_candidates": [],
                            "suggested_code": "",
                        }
                else:
                    search_info = {
                        "review_status": "UNCERTAIN_MANUAL_CHECK",
                        "uncertainty_reasons": ["仅出库单出现，无现场裁图，请手动确认或补裁"],
                        "active_candidates": [],
                        "inactive_candidates": [],
                        "suggested_code": "",
                    }

                items_out.append(
                    {
                        "item_id": item_id,
                        "item_index": idx,
                        "customer_code": row["customer_code"],
                        "formal_code": "",
                        "match_confirmed": False,
                        "suggested_code": search_info["suggested_code"],
                        "field_qty": field_qty,
                        "delivery_qty": delivery_qty,
                        "remark": row["remark"],
                        "source_image": row["source_image"],
                        "bbox": row["bbox"],
                        "crop_image": crop_rel,
                        "crop_version": 1 if crop_rel else 0,
                        "review_status": search_info["review_status"],
                        "uncertainty_reasons": search_info["uncertainty_reasons"],
                        "active_candidates": search_info["active_candidates"],
                        "inactive_candidates": search_info["inactive_candidates"],
                        "comparison": comp,
                    }
                )

            with self._get_task_lock(task_id):
                latest = self._read_session(task_id)
                latest["customer_name"] = latest.get("customer_name") or session["customer_name"] or "客户"
                latest["delivery_no"] = latest.get("delivery_no") or session["delivery_no"] or "订单"
                latest["items"] = items_out
                latest["status"] = "ready"
                latest["progress_message"] = f"解析与检索完成，共 {len(items_out)} 项商品"
                latest["error_message"] = None
                return self._write_session(task_id, latest)
        except Exception as exc:
            err_msg = str(exc)
            for secret in (embed_api_key, vl_api_key):
                if secret:
                    err_msg = err_msg.replace(secret, "[REDACTED]")
            with self._get_task_lock(task_id):
                session = self._read_session(task_id)
                session["status"] = "error"
                session["progress_message"] = "处理失败"
                session["error_message"] = f"{type(exc).__name__}: {err_msg[:260]}"
                return self._write_session(task_id, session)

    def update_item(self, task_id: str, item_id: str, patch: dict) -> dict:
        with self._get_task_lock(task_id):
            session = self._read_session(task_id)
            target = next((it for it in session["items"] if it["item_id"] == item_id), None)
            if target is None:
                raise FileNotFoundError(f"Item not found: {item_id}")

            for key in ("customer_code", "formal_code", "field_qty", "delivery_qty", "remark"):
                if key in patch and patch[key] is not None:
                    target[key] = str(patch[key]).strip()
            if "match_confirmed" in patch and patch["match_confirmed"] is not None:
                target["match_confirmed"] = bool(patch["match_confirmed"])
            elif "formal_code" in patch:
                target["match_confirmed"] = bool(target["formal_code"])

            target["comparison"] = asdict(compare_quantities(target["field_qty"], target["delivery_qty"]))
            target["active_candidates"] = _annotate_candidates_packing(
                target.get("active_candidates", []), target["field_qty"], target["delivery_qty"]
            )
            target["inactive_candidates"] = _annotate_candidates_packing(
                target.get("inactive_candidates", []), target["field_qty"], target["delivery_qty"]
            )
            target["suggested_code"] = _pick_suggested_code(target["active_candidates"])
            session["exports"] = None
            return self._write_session(task_id, session)

    def recrop_and_search(
        self,
        task_id: str,
        item_id: str,
        *,
        source_image_rel: str,
        bbox_norm_1000: list[float | int],
    ) -> dict:
        task_dir = self._task_dir(task_id)
        src_abs = self.resolve_task_file(task_id, source_image_rel)
        if not src_abs.is_relative_to((task_dir / "originals").resolve()):
            raise ValueError("source_image must reside inside task originals/")

        _, _, custom_vl_key = self._get_vl_runtime()
        api_key = None if self.embed_fn is not None else self._resolve_embed_api_key(custom_vl_key)
        with self._get_task_lock(task_id):
            session = self._read_session(task_id)
            target = next((it for it in session["items"] if it["item_id"] == item_id), None)
            if target is None:
                raise FileNotFoundError(f"Item not found: {item_id}")
            next_ver = int(target.get("crop_version", 0)) + 1
            crop_rel = f"crops/{item_id}_v{next_ver}.jpg"
            crop_abs = task_dir / crop_rel
            crop_image_norm(src_abs, bbox_norm_1000, crop_abs)

            search_info = self._search_crop(
                crop_abs,
                customer_code=target["customer_code"],
                field_qty=target["field_qty"],
                delivery_qty=target["delivery_qty"],
                api_key=api_key,
            )
            target["source_image"] = source_image_rel
            target["bbox"] = [int(round(float(v))) for v in bbox_norm_1000]
            target["crop_image"] = crop_rel
            target["crop_version"] = next_ver
            target["formal_code"] = ""
            target["match_confirmed"] = False
            target["review_status"] = search_info["review_status"]
            target["uncertainty_reasons"] = search_info["uncertainty_reasons"]
            target["active_candidates"] = search_info["active_candidates"]
            target["inactive_candidates"] = search_info["inactive_candidates"]
            target["suggested_code"] = search_info["suggested_code"]
            session["exports"] = None
            return self._write_session(task_id, session)

    def add_item(
        self,
        task_id: str,
        *,
        customer_code: str,
        field_qty: str = "",
        delivery_qty: str = "",
        remark: str = "",
        source_image_rel: str | None = None,
        bbox_norm_1000: list[float | int] | None = None,
    ) -> dict:
        task_dir = self._task_dir(task_id)
        crop_rel: str | None = None
        search_info = {
            "review_status": "UNCERTAIN_MANUAL_CHECK",
            "uncertainty_reasons": ["新增商品项，请选定或填写库存货号"],
            "active_candidates": [],
            "inactive_candidates": [],
            "suggested_code": "",
        }
        api_key = None
        if source_image_rel and bbox_norm_1000:
            src_abs = self.resolve_task_file(task_id, source_image_rel)
            if not src_abs.is_relative_to((task_dir / "originals").resolve()):
                raise ValueError("source_image must reside inside task originals/")
            _, _, custom_vl_key = self._get_vl_runtime()
            api_key = None if self.embed_fn is not None else self._resolve_embed_api_key(custom_vl_key)

        with self._get_task_lock(task_id):
            session = self._read_session(task_id)
            next_idx = max((int(it["item_index"]) for it in session["items"]), default=0) + 1
            item_id = f"item_{uuid.uuid4().hex[:6]}"
            if source_image_rel and bbox_norm_1000:
                crop_rel = f"crops/{item_id}_v1.jpg"
                crop_abs = task_dir / crop_rel
                crop_image_norm(src_abs, bbox_norm_1000, crop_abs)
                search_info = self._search_crop(
                    crop_abs,
                    customer_code=customer_code,
                    field_qty=field_qty,
                    delivery_qty=delivery_qty,
                    api_key=api_key,
                )

            session["items"].append(
                {
                    "item_id": item_id,
                    "item_index": next_idx,
                    "customer_code": customer_code.strip() or f"MANUAL_{next_idx}",
                    "formal_code": "",
                    "match_confirmed": False,
                    "suggested_code": search_info["suggested_code"],
                    "field_qty": field_qty.strip(),
                    "delivery_qty": delivery_qty.strip(),
                    "remark": remark.strip(),
                    "source_image": source_image_rel,
                    "bbox": [int(round(float(v))) for v in bbox_norm_1000] if bbox_norm_1000 else None,
                    "crop_image": crop_rel,
                    "crop_version": 1 if crop_rel else 0,
                    "review_status": search_info["review_status"],
                    "uncertainty_reasons": search_info["uncertainty_reasons"],
                    "active_candidates": search_info["active_candidates"],
                    "inactive_candidates": search_info["inactive_candidates"],
                    "comparison": asdict(compare_quantities(field_qty, delivery_qty)),
                }
            )
            session["exports"] = None
            return self._write_session(task_id, session)

    def delete_item(self, task_id: str, item_id: str) -> dict:
        with self._get_task_lock(task_id):
            session = self._read_session(task_id)
            before = len(session["items"])
            session["items"] = [it for it in session["items"] if it["item_id"] != item_id]
            if len(session["items"]) == before:
                raise FileNotFoundError(f"Item not found: {item_id}")
            session["exports"] = None
            return self._write_session(task_id, session)

    def export_task(
        self,
        task_id: str,
        *,
        customer_name: str | None = None,
        delivery_no: str | None = None,
    ) -> dict:
        task_dir = self._task_dir(task_id)
        out_dir = task_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        with self._get_task_lock(task_id):
            session = self._read_session(task_id)
            if customer_name is not None and customer_name.strip():
                session["customer_name"] = customer_name.strip()
            if delivery_no is not None and delivery_no.strip():
                session["delivery_no"] = delivery_no.strip()
            cust = session.get("customer_name") or "客户"
            deliv = session.get("delivery_no") or "订单"

            confirmed_csv_path = out_dir / "confirmed.csv"
            with confirmed_csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(["customer_code", "formal_code", "field_qty", "delivery_qty"])
                for it in session["items"]:
                    writer.writerow(
                        [
                            it["customer_code"],
                            it.get("formal_code") or "",
                            it.get("field_qty") or "",
                            it.get("delivery_qty") or "",
                        ]
                    )

            search_items: list[dict] = []
            for it in session["items"]:
                crop_rel = it.get("crop_image")
                cust_img_abs = str((task_dir / crop_rel).resolve()) if crop_rel else ""
                cands = it.get("active_candidates") or it.get("inactive_candidates") or []
                search_items.append(
                    {
                        "item_index": it["item_index"],
                        "customer_code": it["customer_code"],
                        "field_qty": it.get("field_qty") or "",
                        "delivery_qty": it.get("delivery_qty") or "",
                        "confirmed_product_code": it.get("formal_code") or None,
                        "customer_image_path": cust_img_abs,
                        "candidates": cands,
                    }
                )
            search_payload = {
                "generated_at": utc_now_iso(),
                "db_path": str(self.db_path),
                "index_version": "v1",
                "model_name": MODEL_NAME,
                "vector_dimension": VECTOR_DIMENSION,
                "preprocess_version": PREPROCESS_VERSION,
                "items": search_items,
            }
            (out_dir / "search_results.json").write_text(
                json.dumps(search_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            sheet_res = render_picking_sheet_from_search(
                search_payload,
                customer_name=cust,
                delivery_no=deliv,
                output_dir=out_dir,
                db_path=self.db_path,
                image_root=self.image_root,
                confirmed_file=confirmed_csv_path,
            )
            png_abs = Path(str(sheet_res["picking_sheet_png"])).resolve()
            png_rel = png_abs.relative_to(task_dir).as_posix()

            exports = {
                "generated_at": utc_now_iso(),
                "confirmed_csv_rel": "out/confirmed.csv",
                "confirmed_csv_name": "confirmed.csv",
                "picking_sheet_png_rel": png_rel,
                "picking_sheet_png_name": png_abs.name,
                "total_items": sheet_res["total_items"],
                "has_qty_diff": sheet_res["has_qty_diff"],
                "qty_diff_items": sheet_res["qty_diff_items"],
                "qty_check_items": sheet_res["qty_check_items"],
                "unconfirmed_match_items": sheet_res["unconfirmed_match_items"],
            }
            session["exports"] = exports
            return self._write_session(task_id, session)
