"""Immutable vector-index compatibility constants and environment path configuration."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path

MODEL_NAME = "qwen3-vl-embedding"
VECTOR_DIMENSION = 2560
VECTOR_DTYPE = "float32_le"
VECTOR_NORMALIZATION = "l2"
PREPROCESS_VERSION = "exif-rgb-white-jpeg90-1024-v1"
INDEX_VERSION = "v1"
SCHEMA_VERSION = "1.0"
SQLITE_USER_VERSION = 1

DASHSCOPE_EMBED_ENDPOINT = os.environ.get(
    "XINMAO_EMBED_ENDPOINT",
    "https://dashscope.aliyuncs.com/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding",
)
DASHSCOPE_VL_ENDPOINT = os.environ.get(
    "XINMAO_VL_ENDPOINT",
    "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
)
DEFAULT_VL_MODEL = os.environ.get("XINMAO_VL_MODEL", "qwen3-vl-plus")

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_DIMENSION_PX = 1024
JPEG_QUALITY = 90
EXPECTED_EMBEDDING_BYTES = VECTOR_DIMENSION * 4

DEFAULT_TOP_K = 3
MAX_TOP_K = 3
DEFAULT_HIGH_CONFIDENCE_SCORE = 0.85
DEFAULT_MIN_CONFIDENCE_MARGIN = 0.05

DEFAULT_DATA_ROOT = Path(os.environ.get("XINMAO_DATA_ROOT", "/data"))
DEFAULT_IMAGE_ROOT = (
    Path(os.environ["XINMAO_IMAGE_ROOT"])
    if os.environ.get("XINMAO_IMAGE_ROOT")
    else DEFAULT_DATA_ROOT / "01_商品图片" / "展示图片"
)
DEFAULT_DB_PATH = (
    Path(os.environ["XINMAO_DB_PATH"])
    if os.environ.get("XINMAO_DB_PATH")
    else DEFAULT_DATA_ROOT / "03_向量索引" / "xinmao_product_vectors_v1.sqlite"
)
DEFAULT_WORK_DIR = Path(os.environ.get("XINMAO_WORK_DIR", "/work"))


def assert_safe_output_dir(output_dir: Path | str, *, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
    """Reject writing customer order artifacts anywhere inside the read-only data directory."""
    resolved_out = Path(output_dir).resolve()
    resolved_data = data_root.resolve()
    if resolved_out == resolved_data or resolved_out.is_relative_to(resolved_data):
        raise ValueError(
            f"Customer order output directory must NOT be inside data root ({resolved_data}): {resolved_out}"
        )
    return resolved_out


def compute_index_key(
    model_name: str = MODEL_NAME,
    dimension: int = VECTOR_DIMENSION,
    preprocess_version: str = PREPROCESS_VERSION,
    index_version: str = INDEX_VERSION,
) -> str:
    """Compute deterministic key locking model, dimension, preprocessing, and version."""
    raw = f"{model_name}|{dimension}|{preprocess_version}|{index_version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()
