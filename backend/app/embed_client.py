"""Deterministic image preprocessing and DashScope qwen3-vl-embedding client."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
from io import BytesIO
import time
import warnings

import httpx
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import (
    DASHSCOPE_EMBED_ENDPOINT,
    JPEG_QUALITY,
    MAX_DIMENSION_PX,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    MODEL_NAME,
    VECTOR_DIMENSION,
)
from .credentials import CredentialError, validate_api_key


class PreprocessError(ValueError):
    """Raised when an image fails validation or preprocessing rules."""


@dataclass(frozen=True)
class PreprocessedImage:
    jpeg_bytes: bytes
    preprocessed_sha256: str
    preprocessed_size_bytes: int
    orig_width: int
    orig_height: int
    orig_format: str
    orig_mode: str
    out_width: int
    out_height: int


def prepare_image(
    data: bytes,
    *,
    max_bytes: int = MAX_IMAGE_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
    max_side: int = MAX_DIMENSION_PX,
    jpeg_quality: int = JPEG_QUALITY,
) -> PreprocessedImage:
    """Apply exif-rgb-white-jpeg90-1024-v1 deterministically to raw image bytes."""
    if not data or len(data) > max_bytes:
        raise PreprocessError(f"Image must be non-empty and <= {max_bytes} bytes")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise PreprocessError(f"Unsupported image format: {source.format}")
                orig_width, orig_height = source.size
                orig_format = str(source.format)
                orig_mode = str(source.mode)
                if orig_width * orig_height > max_pixels:
                    raise PreprocessError(
                        f"Image resolution {orig_width}x{orig_height} exceeds {max_pixels} pixels"
                    )
                if getattr(source, "n_frames", 1) > 1:
                    raise PreprocessError("Animated images are not supported")

                image = ImageOps.exif_transpose(source)
                has_alpha = "A" in image.getbands() or "transparency" in image.info
                if has_alpha:
                    if image.mode != "RGBA":
                        image = image.convert("RGBA")
                    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                    background = Image.new("RGB", image.size, "white")
                    background.paste(image, mask=image.getchannel("A"))
                else:
                    background = image if image.mode == "RGB" else image.convert("RGB")
                    background.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

                out = BytesIO()
                background.save(out, "JPEG", quality=jpeg_quality)
                jpeg_bytes = out.getvalue()
                out_width, out_height = background.size
                return PreprocessedImage(
                    jpeg_bytes=jpeg_bytes,
                    preprocessed_sha256=hashlib.sha256(jpeg_bytes).hexdigest(),
                    preprocessed_size_bytes=len(jpeg_bytes),
                    orig_width=orig_width,
                    orig_height=orig_height,
                    orig_format=orig_format,
                    orig_mode=orig_mode,
                    out_width=out_width,
                    out_height=out_height,
                )
    except PreprocessError:
        raise
    except (
        OSError,
        ValueError,
        SyntaxError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise PreprocessError(f"Failed to decode or preprocess image: {type(exc).__name__}") from exc


def normalize_vector(vector: object, dimension: int = VECTOR_DIMENSION) -> tuple[np.ndarray, float]:
    """Validate finite float32 vector of expected dimension and return L2-normalized <f4 array and norm."""
    value = np.asarray(vector, dtype=np.dtype("<f4"))
    if value.shape != (dimension,) or not np.isfinite(value).all():
        raise ValueError(f"Vector shape or finiteness invalid: shape={value.shape}")
    length = float(np.linalg.norm(value))
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError("Vector L2 norm is non-positive or non-finite")
    normalized = (value / np.float32(length)).astype(np.dtype("<f4"), copy=False)
    norm_after = float(np.linalg.norm(normalized))
    if not np.isfinite(norm_after) or abs(norm_after - 1.0) >= 1e-4:
        raise ValueError(f"Post-normalization L2 norm out of tolerance: {norm_after}")
    return normalized, norm_after


@dataclass(frozen=True)
class EmbeddingResult:
    vector: np.ndarray
    vector_norm: float
    request_id: str | None
    usage_input_tokens: int | None
    usage_image_tokens: int | None
    usage_total_tokens: int | None
    elapsed_ms: int


class EmbeddingCallError(RuntimeError):
    """Structured error from a single embedding attempt without leaking secrets or raw payloads."""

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


def _extract_int_or_none(mapping: dict, key: str) -> int | None:
    val = mapping.get(key)
    return val if type(val) is int and val >= 0 else None


def request_embedding(
    jpeg_bytes: bytes,
    api_key: str,
    *,
    model: str = MODEL_NAME,
    dimension: int = VECTOR_DIMENSION,
    endpoint: str = DASHSCOPE_EMBED_ENDPOINT,
    timeout: float = 30.0,
    transport: httpx.BaseTransport | None = None,
) -> EmbeddingResult:
    """Execute one DashScope embedding call and return an L2-normalized float32 vector."""
    try:
        validate_api_key(api_key)
    except CredentialError as exc:
        raise EmbeddingCallError("INVALID_CREDENTIAL", str(exc), is_auth_error=True) from None

    payload = {
        "model": model,
        "input": {
            "contents": [
                {"image": "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")}
            ]
        },
        "parameters": {"dimension": dimension},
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
        raise EmbeddingCallError(
            "TRANSPORT_TIMEOUT",
            "DashScope request timed out; no auto-retry performed",
            elapsed_ms=elapsed_ms,
        ) from None
    except httpx.TransportError as exc:
        elapsed_ms = int((time.monotonic() - started) * 1000)
        raise EmbeddingCallError(
            "TRANSPORT_ERROR",
            f"DashScope transport error ({type(exc).__name__}); no auto-retry performed",
            elapsed_ms=elapsed_ms,
        ) from None

    elapsed_ms = int((time.monotonic() - started) * 1000)

    if response.status_code != 200:
        err_code = f"HTTP_{response.status_code}"
        req_id = None
        detail = f"DashScope returned HTTP {response.status_code}"
        try:
            err_body = response.json()
            if isinstance(err_body, dict):
                req_id = err_body.get("request_id") if isinstance(err_body.get("request_id"), str) else None
                api_code = err_body.get("code") if isinstance(err_body.get("code"), str) else None
                api_msg = _sanitize_text(err_body.get("message"), api_key)
                if api_code:
                    err_code = f"HTTP_{response.status_code}:{api_code}"
                if api_msg:
                    detail = f"HTTP {response.status_code}: {api_msg}"
        except ValueError:
            pass
        is_auth = response.status_code in (401, 403)
        raise EmbeddingCallError(
            err_code,
            detail,
            http_status=response.status_code,
            request_id=req_id,
            is_auth_error=is_auth,
            elapsed_ms=elapsed_ms,
        )

    try:
        body = response.json()
        if not isinstance(body, dict):
            raise ValueError("Response JSON root is not an object")
        req_id = body.get("request_id") if isinstance(body.get("request_id"), str) else None
        raw_usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        usage_input = _extract_int_or_none(raw_usage, "input_tokens")
        usage_image = _extract_int_or_none(raw_usage, "image_tokens")
        usage_total = _extract_int_or_none(raw_usage, "total_tokens")

        embeddings = body["output"]["embeddings"]
        if not isinstance(embeddings, list) or len(embeddings) != 1:
            raise ValueError(f"Expected 1 embedding item, got {type(embeddings).__name__}")
        item = embeddings[0]
        if not isinstance(item, dict) or item.get("type") not in {"image", "fused", "vl"}:
            raise ValueError(f"Unexpected embedding type: {item.get('type') if isinstance(item, dict) else None}")

        vector, norm_after = normalize_vector(item["embedding"], dimension=dimension)
        return EmbeddingResult(
            vector=vector,
            vector_norm=norm_after,
            request_id=req_id,
            usage_input_tokens=usage_input,
            usage_image_tokens=usage_image,
            usage_total_tokens=usage_total,
            elapsed_ms=elapsed_ms,
        )
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise EmbeddingCallError(
            "INVALID_RESPONSE",
            f"DashScope response or vector invalid: {_sanitize_text(str(exc), api_key)}",
            http_status=response.status_code,
            elapsed_ms=elapsed_ms,
        ) from None
