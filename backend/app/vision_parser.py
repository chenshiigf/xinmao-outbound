"""Qwen-VL vision parser for field order photos, delivery sheets, cropping, and item merging."""

from __future__ import annotations

import base64
from collections import defaultdict, deque
from io import BytesIO
import json
from pathlib import Path
import re
import time
from typing import Sequence

import httpx
from PIL import Image, ImageOps

from .config import DASHSCOPE_VL_ENDPOINT, DEFAULT_VL_MODEL, MAX_IMAGE_PIXELS
from .credentials import CredentialError, validate_api_key

FIELD_ORDER_PROMPT = """你是仓库出库单据视觉识别助手。请仔细分析这张【现场拍摄的商品下单图】。
图中有 1 个或多个商品，每个商品下方通常有手写信息（客户临时货号、箱数×装箱数、备注等）。
请严格按【手写临时货号】分组提取，返回纯 JSON（不要输出解释文字），格式如下：
{
  "items": [
    {
      "customer_code": "客户临时货号，如 M26-1 或 66259-65；若实在看不清写 UNKNOWN_1",
      "field_qty": "现场定货数量，规范为 <箱数>箱×<装箱数><单位>，例如 2箱×48pcs、2箱×12set；其中手写 p/pc/ps 统一写为 pcs；若带尾箱或无法确定，原样抄写手写文本；若无则空字符串",
      "remark": "手写备注（如 mix、混款、完、外箱尺寸等）；注意不要把 mix 写进 customer_code；无则空字符串",
      "bbox": [x1, y1, x2, y2]
    }
  ]
}
重要规则：
1. 按【手写临时货号】一对一输出：如果图中有 2 个或 3 个不同颜色/花色的同款商品摆在一起，但下方只写了一个临时货号（例如 M26-1 下面摆了 2 个花瓶，或 m26-93 下面摆了 3 个花瓶），它们属于同一个混色款，必须合并成 1 条记录，bbox 框住这几个同款商品的整体区域；严禁拆成多条或给伴随颜色编造 UNKNOWN_1！
2. 只有当图上明确并排写了多个不同的临时货号时（如 M26-10、M26-11、M26-12），才分别框出每个货号对应的商品。
3. bbox 使用 0~1000 的归一化整数坐标 [x1, y1, x2, y2]（左上角到右下角），尽量只框选商品实物外观区域，减少下方手写文字与白边干扰。
4. 按照从左到右、从上到下的顺序输出，不要遗漏。"""

DELIVERY_SHEET_PROMPT = """你是仓库出库单视觉识别助手。请仔细分析这张【仓管开的订货出库单/送货单】。
请提取单据头信息以及每一行商品的实际出库数量与备注，严格返回纯 JSON（不要输出解释文字），格式如下：
{
  "customer_name": "客户名称，未见则空字符串",
  "delivery_no": "送货单号/出库单号（多个用短横线连接），未见则空字符串",
  "items": [
    {
      "customer_code": "品名及规格列中的临时货号/客户货号（如 M26-1）",
      "delivery_qty": "实际出库数量，严格按 <单位列数字>箱×<数量列数字> 格式输出（例如 单位=2、数量=48 则输出 2箱×48）；若有拆箱/尾箱或括号备注（如 2箱×24pcs+1箱×21pcs(完欠1个)），必须完整原样保留",
      "remark": "单价列/金额列/行尾的备注（如 完、欠、47×47×51 外箱尺寸等）；无则空字符串"
    }
  ]
}
核心表格规则（极其重要，切勿算错）：
1. 鑫茂手写送货单的列含义：
   - 【品名及规格】= 临时货号（customer_code）
   - 【单位】列 = 箱数（如 2、4，底部“合计 xx 件”即所有箱数之和）
   - 【数量】列 = 每箱装箱数（如 48、96、12、144）——严禁把【数量】列当成总件数再除以【单位】列箱数！例如 单位=2、数量=48 时，delivery_qty 必须是 2箱×48，绝不能写成 2箱×24！
2. 如果送货单上没有写单位（没写 pcs 或 set），delivery_qty 就不要自己猜测补 pcs，直接写 2箱×48 或 2箱×12。
3. 【单价】列常手写“完”、“欠”等仓库状态，【金额】列常手写外箱尺寸（如 47×47×51），请放到 remark 中。"""


class VLCallError(RuntimeError):
    """Structured error from a DashScope vision-language call without leaking secrets."""

    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        http_status: int | None = None,
        request_id: str | None = None,
        is_auth_error: bool = False,
        elapsed_ms: int = 0,
    ):
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.http_status = http_status
        self.request_id = request_id
        self.is_auth_error = is_auth_error
        self.elapsed_ms = elapsed_ms


def _sanitize_text(text: str | None, api_key: str, max_len: int = 240) -> str:
    if not text:
        return ""
    cleaned = str(text).replace(api_key, "[REDACTED]")
    cleaned = " ".join(cleaned.split())
    return cleaned[:max_len]


def _to_rgb_white_bg(img: Image.Image) -> Image.Image:
    transposed = ImageOps.exif_transpose(img)
    if "A" in transposed.getbands() or "transparency" in transposed.info:
        rgba = transposed.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return transposed if transposed.mode == "RGB" else transposed.convert("RGB")


def save_normalized_original(raw_bytes: bytes, dest_path: Path) -> tuple[int, int]:
    """EXIF-transpose and persist an uploaded photo as RGB JPEG so canvas & crop coordinates match 1:1."""
    if not raw_bytes:
        raise ValueError("Uploaded image is empty")
    prev_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(BytesIO(raw_bytes)) as src:
            w, h = src.size
            if w * h > MAX_IMAGE_PIXELS:
                raise ValueError(f"Image pixel count {w * h} exceeds limit {MAX_IMAGE_PIXELS}")
            rgb = _to_rgb_white_bg(src)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(dest_path, format="JPEG", quality=92, optimize=True)
            return rgb.size
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max


def prepare_vl_jpeg(
    source: Path | bytes,
    *,
    max_dimension: int = 1600,
    quality: int = 88,
) -> tuple[bytes, int, int]:
    """Encode image as EXIF-transposed RGB JPEG sized for legible handwritten OCR & bbox localization."""
    prev_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        cm = Image.open(source) if isinstance(source, Path) else Image.open(BytesIO(source))
        with cm as src:
            rgb = _to_rgb_white_bg(src)
            orig_w, orig_h = rgb.size
            if max(orig_w, orig_h) > max_dimension:
                rgb.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
            buf = BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            return buf.getvalue(), orig_w, orig_h
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max


def normalize_bbox(
    bbox: object,
    width: int,
    height: int,
) -> tuple[list[int], tuple[int, int, int, int]] | None:
    """Convert 0..1, 0..1000, or pixel [x1, y1, x2, y2] into clamped norm-1000 and pixel boxes."""
    if width <= 0 or height <= 0:
        return None
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        coords = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if any(v != v for v in coords):  # NaN check
        return None

    x1, y1, x2, y2 = coords
    max_val = max(coords)
    if max_val <= 1.0 and min(coords) >= 0.0:
        nx1, ny1, nx2, ny2 = x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0
    elif max_val > 1000.0:
        nx1 = x1 / width * 1000.0
        ny1 = y1 / height * 1000.0
        nx2 = x2 / width * 1000.0
        ny2 = y2 / height * 1000.0
    else:
        nx1, ny1, nx2, ny2 = x1, y1, x2, y2

    lo_x, hi_x = sorted((nx1, nx2))
    lo_y, hi_y = sorted((ny1, ny2))
    clamped_norm = [
        max(0, min(1000, int(round(lo_x)))),
        max(0, min(1000, int(round(lo_y)))),
        max(0, min(1000, int(round(hi_x)))),
        max(0, min(1000, int(round(hi_y)))),
    ]
    px1 = max(0, min(width - 1, int(round(clamped_norm[0] / 1000.0 * width))))
    py1 = max(0, min(height - 1, int(round(clamped_norm[1] / 1000.0 * height))))
    px2 = max(0, min(width, int(round(clamped_norm[2] / 1000.0 * width))))
    py2 = max(0, min(height, int(round(clamped_norm[3] / 1000.0 * height))))

    if px2 - px1 < 16 or py2 - py1 < 16:
        return None
    return clamped_norm, (px1, py1, px2, py2)


def crop_image_norm(
    source_path: Path,
    bbox_norm_1000: Sequence[float | int],
    dest_path: Path,
    *,
    pad_ratio: float = 0.02,
) -> Path:
    """Crop source_path using normalized [0..1000] bbox and save high-quality RGB JPEG."""
    with Image.open(source_path) as src:
        rgb = _to_rgb_white_bg(src)
        w, h = rgb.size
        normed = normalize_bbox(list(bbox_norm_1000), w, h)
        if normed is None:
            raise ValueError(f"Invalid bounding box for {source_path.name}: {bbox_norm_1000!r}")
        _, (px1, py1, px2, py2) = normed
        pad_x = int(round((px2 - px1) * pad_ratio))
        pad_y = int(round((py2 - py1) * pad_ratio))
        crop_box = (
            max(0, px1 - pad_x),
            max(0, py1 - pad_y),
            min(w, px2 + pad_x),
            min(h, py2 + pad_y),
        )
        cropped = rgb.crop(crop_box)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        cropped.save(dest_path, format="JPEG", quality=92, optimize=True)
        return dest_path


def _extract_json_object(text: str) -> dict:
    raw = text.strip()
    if not raw:
        raise ValueError("Model returned empty response")
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw, flags=re.IGNORECASE)
    if fenced:
        raw = fenced.group(1).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    idx = raw.find("{")
    if idx != -1:
        parsed, _ = json.JSONDecoder().raw_decode(raw, idx)
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Model response is not a valid JSON object")


def _extract_message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def request_vl_json(
    jpeg_bytes: bytes,
    prompt: str,
    api_key: str,
    *,
    model: str = DEFAULT_VL_MODEL,
    endpoint: str = DASHSCOPE_VL_ENDPOINT,
    timeout: float = 90.0,
    transport: httpx.BaseTransport | None = None,
) -> dict:
    """Call DashScope OpenAI-compatible vision endpoint and parse JSON output."""
    try:
        validate_api_key(api_key)
    except CredentialError as exc:
        raise VLCallError("INVALID_CREDENTIAL", str(exc), is_auth_error=True) from None

    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }

    started = time.monotonic()
    try:
        with httpx.Client(
            transport=transport,
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
        ) as client:
            response = client.post(
                endpoint,
                json=payload,
                headers={"Authorization": f"Bearer {api_key}"},
            )
    except httpx.TimeoutException:
        elapsed_ms = int((time.monotonic() - started) * 1000)
        raise VLCallError("TRANSPORT_TIMEOUT", "DashScope VL request timed out", elapsed_ms=elapsed_ms) from None
    except httpx.TransportError as exc:
        elapsed_ms = int((time.monotonic() - started) * 1000)
        raise VLCallError(
            "TRANSPORT_ERROR",
            f"DashScope VL transport error ({type(exc).__name__})",
            elapsed_ms=elapsed_ms,
        ) from None

    elapsed_ms = int((time.monotonic() - started) * 1000)
    if response.status_code != 200:
        err_code = f"HTTP_{response.status_code}"
        req_id = None
        detail = f"DashScope VL returned HTTP {response.status_code}"
        try:
            err_body = response.json()
            if isinstance(err_body, dict):
                req_id = err_body.get("request_id") if isinstance(err_body.get("request_id"), str) else None
                err_obj = err_body.get("error") if isinstance(err_body.get("error"), dict) else err_body
                api_code = err_obj.get("code") if isinstance(err_obj.get("code"), str) else None
                api_msg = _sanitize_text(err_obj.get("message"), api_key)
                if api_code:
                    err_code = f"HTTP_{response.status_code}:{api_code}"
                if api_msg:
                    detail = f"HTTP {response.status_code}: {api_msg}"
        except ValueError:
            pass
        raise VLCallError(
            err_code,
            detail,
            http_status=response.status_code,
            request_id=req_id,
            is_auth_error=response.status_code in (401, 403),
            elapsed_ms=elapsed_ms,
        )

    try:
        body = response.json()
        choices = body["choices"]
        if not isinstance(choices, list) or not choices:
            raise ValueError("Missing choices in VL response")
        content = choices[0]["message"]["content"]
        text = _extract_message_text(content)
        return _extract_json_object(text)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise VLCallError(
            "INVALID_RESPONSE",
            f"DashScope VL JSON response invalid: {_sanitize_text(str(exc), api_key)}",
            http_status=response.status_code,
            elapsed_ms=elapsed_ms,
        ) from None


def parse_field_order_image(
    image_path: Path,
    api_key: str,
    *,
    model: str = DEFAULT_VL_MODEL,
    endpoint: str = DASHSCOPE_VL_ENDPOINT,
    transport: httpx.BaseTransport | None = None,
) -> dict:
    """Detect all product boxes + handwritten codes/quantities in a field order photo."""
    jpeg_bytes, width, height = prepare_vl_jpeg(image_path)
    raw = request_vl_json(
        jpeg_bytes,
        FIELD_ORDER_PROMPT,
        api_key,
        model=model,
        endpoint=endpoint,
        transport=transport,
    )
    raw_items = raw.get("items")
    if not isinstance(raw_items, list):
        raw_items = []

    parsed_items: list[dict] = []
    for idx, entry in enumerate(raw_items, start=1):
        if not isinstance(entry, dict):
            continue
        code = str(entry.get("customer_code") or "").strip() or f"UNKNOWN_{idx}"
        field_qty = str(entry.get("field_qty") or "").strip()
        remark = str(entry.get("remark") or "").strip()
        normed = normalize_bbox(entry.get("bbox"), width, height)
        parsed_items.append(
            {
                "customer_code": code,
                "field_qty": field_qty,
                "remark": remark,
                "bbox": normed[0] if normed else None,
            }
        )
    parsed_items = _merge_same_photo_items(parsed_items)
    return {"image_width": width, "image_height": height, "items": parsed_items}


def parse_delivery_sheet_image(
    image_path: Path,
    api_key: str,
    *,
    model: str = DEFAULT_VL_MODEL,
    endpoint: str = DASHSCOPE_VL_ENDPOINT,
    transport: httpx.BaseTransport | None = None,
) -> dict:
    """Extract customer_name, delivery_no, and actual delivered quantities from a warehouse sheet."""
    jpeg_bytes, _, _ = prepare_vl_jpeg(image_path)
    raw = request_vl_json(
        jpeg_bytes,
        DELIVERY_SHEET_PROMPT,
        api_key,
        model=model,
        endpoint=endpoint,
        transport=transport,
    )
    raw_items = raw.get("items")
    if not isinstance(raw_items, list):
        raw_items = []
    parsed_items: list[dict] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        code = str(entry.get("customer_code") or "").strip()
        delivery_qty = str(entry.get("delivery_qty") or "").strip()
        remark = str(entry.get("remark") or "").strip()
        if not code and not delivery_qty and not remark:
            continue
        parsed_items.append(
            {
                "customer_code": code or "UNKNOWN",
                "delivery_qty": delivery_qty,
                "remark": remark,
            }
        )
    return {
        "customer_name": str(raw.get("customer_name") or "").strip(),
        "delivery_no": str(raw.get("delivery_no") or "").strip(),
        "items": parsed_items,
    }


_SIMPLE_QTY_RE = re.compile(
    r"^\s*(\d+)\s*(?:箱|件|ctn|ctns)?\s*[×xX*]\s*(\d+)\s*([a-zA-Z\u4e00-\u9fff]*)\s*$"
)
_UNIT_ALIAS_MAP = {
    "p": "pcs",
    "pc": "pcs",
    "ps": "pcs",
    "pes": "pcs",
    "pce": "pcs",
    "pcs": "pcs",
    "set": "set",
    "sets": "set",
}


def normalize_unit_alias(unit: str) -> str:
    """Normalize common handwritten unit abbreviations such as p/pc/ps -> pcs."""
    cleaned = (unit or "").strip()
    if not cleaned:
        return ""
    return _UNIT_ALIAS_MAP.get(cleaned.lower(), cleaned)


def normalize_qty_text(text: str) -> str:
    """Normalize simple '<cartons>x<packing><unit>' strings while preserving split-carton remarks."""
    raw = (text or "").strip()
    if not raw:
        return ""
    if any(ch in raw for ch in ("+", "(", "（")):
        return raw
    m = _SIMPLE_QTY_RE.match(raw)
    if not m:
        return raw
    cartons, packing, unit = m.group(1), m.group(2), normalize_unit_alias(m.group(3))
    return f"{int(cartons)}箱×{int(packing)}{unit}"


def _union_bbox(boxes: list[list[int] | None]) -> list[int] | None:
    valid = [b for b in boxes if isinstance(b, list) and len(b) == 4]
    if not valid:
        return None
    return [
        min(int(b[0]) for b in valid),
        min(int(b[1]) for b in valid),
        max(int(b[2]) for b in valid),
        max(int(b[3]) for b in valid),
    ]


def _merge_same_photo_items(items: list[dict]) -> list[dict]:
    """Merge duplicate codes or unlabeled companion variants on the same photo into one union bbox."""
    if len(items) <= 1:
        return items

    grouped: list[dict] = []
    index_by_key: dict[str, int] = {}
    for entry in items:
        code = str(entry.get("customer_code") or "").strip()
        key = normalize_customer_code(code)
        is_unknown = not key or key.startswith("UNKNOWN")
        if not is_unknown and key in index_by_key:
            existing = grouped[index_by_key[key]]
            existing["bbox"] = _union_bbox([existing.get("bbox"), entry.get("bbox")])
            if not existing.get("field_qty") and entry.get("field_qty"):
                existing["field_qty"] = str(entry["field_qty"]).strip()
            existing["remark"] = _join_remarks(str(existing.get("remark") or ""), str(entry.get("remark") or ""))
        else:
            if not is_unknown:
                index_by_key[key] = len(grouped)
            grouped.append(dict(entry))

    named = [it for it in grouped if not normalize_customer_code(str(it.get("customer_code") or "")).startswith("UNKNOWN")]
    unknowns = [it for it in grouped if normalize_customer_code(str(it.get("customer_code") or "")).startswith("UNKNOWN")]
    if len(named) == 1 and unknowns and all(not str(u.get("field_qty") or "").strip() for u in unknowns):
        named[0]["bbox"] = _union_bbox([named[0].get("bbox"), *[u.get("bbox") for u in unknowns]])
        for u in unknowns:
            named[0]["remark"] = _join_remarks(str(named[0].get("remark") or ""), str(u.get("remark") or ""))
        return named
    return grouped


def normalize_customer_code(code: str) -> str:
    """Normalize customer temporary codes for matching across handwritten sheets."""
    s = (code or "").strip().upper()
    s = re.sub(r"[－—–−]", "-", s)
    s = re.sub(r"\s+", "", s)
    return s


def _join_remarks(*parts: str) -> str:
    seen: list[str] = []
    for part in parts:
        clean = (part or "").strip()
        if clean and clean not in seen:
            seen.append(clean)
    return "; ".join(seen)


def _inherit_unit_from_field(field_qty: str, delivery_qty: str) -> str:
    if not delivery_qty or any(ch in delivery_qty for ch in ("+", "(", "（")):
        return delivery_qty
    dm = _SIMPLE_QTY_RE.match(delivery_qty)
    fm = _SIMPLE_QTY_RE.match(field_qty) if field_qty else None
    if dm and not dm.group(3).strip() and fm and fm.group(3).strip():
        unit = normalize_unit_alias(fm.group(3))
        return f"{int(dm.group(1))}箱×{int(dm.group(2))}{unit}"
    return delivery_qty


def merge_field_and_delivery(
    field_items: list[dict],
    delivery_items: list[dict],
) -> list[dict]:
    """Merge field photo items with delivery sheet rows by normalized customer_code."""
    delivery_queues: dict[str, deque[dict]] = defaultdict(deque)
    for d in delivery_items:
        key = normalize_customer_code(str(d.get("customer_code") or ""))
        delivery_queues[key].append(d)

    merged: list[dict] = []
    for f in field_items:
        cust_code = str(f.get("customer_code") or "").strip()
        field_qty = normalize_qty_text(str(f.get("field_qty") or ""))
        key = normalize_customer_code(cust_code)
        d_match = delivery_queues[key].popleft() if key and delivery_queues.get(key) else None
        if d_match is not None:
            deliv_code = str(d_match.get("customer_code") or "").strip()
            if deliv_code and normalize_customer_code(deliv_code) == key and deliv_code != cust_code:
                cust_code = deliv_code
            delivery_qty = normalize_qty_text(str(d_match.get("delivery_qty") or ""))
            delivery_qty = _inherit_unit_from_field(field_qty, delivery_qty)
            remark = _join_remarks(str(f.get("remark") or ""), str(d_match.get("remark") or ""))
        else:
            delivery_qty = ""
            miss_note = "出库单未见此款" if delivery_items else ""
            remark = _join_remarks(str(f.get("remark") or ""), miss_note)

        merged.append(
            {
                "customer_code": cust_code,
                "field_qty": field_qty,
                "delivery_qty": delivery_qty,
                "remark": remark,
                "source_image": f.get("source_image"),
                "bbox": f.get("bbox"),
                "crop_image": f.get("crop_image"),
            }
        )

    for queue in delivery_queues.values():
        while queue:
            d = queue.popleft()
            merged.append(
                {
                    "customer_code": str(d.get("customer_code") or "").strip(),
                    "field_qty": "",
                    "delivery_qty": normalize_qty_text(str(d.get("delivery_qty") or "")),
                    "remark": _join_remarks(str(d.get("remark") or ""), "现场下单图未见此款"),
                    "source_image": None,
                    "bbox": None,
                    "crop_image": None,
                }
            )
    return merged
