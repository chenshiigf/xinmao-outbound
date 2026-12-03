"""Read-only SQLite vector index loader, similarity search, and mtime-reloading cache."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
import threading

import numpy as np

from .config import (
    DEFAULT_HIGH_CONFIDENCE_SCORE,
    DEFAULT_MIN_CONFIDENCE_MARGIN,
    DEFAULT_TOP_K,
    INDEX_VERSION,
    MAX_TOP_K,
    MODEL_NAME,
    PREPROCESS_VERSION,
    SQLITE_USER_VERSION,
    VECTOR_DIMENSION,
    compute_index_key,
)
from .embed_client import normalize_vector


class VersionMismatchError(ValueError):
    """Raised when an existing index database's model, dimension, or preprocessing version differs."""


@contextmanager
def open_readonly_db(db_path: Path | str):
    """Open SQLite index database strictly in read-only mode."""
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SQLite index not found: {path}")
    wal_exists = path.with_name(path.name + "-wal").exists()
    uri = path.as_uri() + ("?mode=ro" if wal_exists else "?mode=ro&immutable=1")
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    try:
        yield conn
    finally:
        conn.close()


def verify_metadata_compatibility(
    conn: sqlite3.Connection,
    *,
    model_name: str = MODEL_NAME,
    vector_dimension: int = VECTOR_DIMENSION,
    preprocess_version: str = PREPROCESS_VERSION,
    index_version: str = INDEX_VERSION,
) -> sqlite3.Row:
    """Ensure DB metadata strictly matches target model, dimension, and preprocessing version."""
    uv = conn.execute("PRAGMA user_version").fetchone()[0]
    if uv != SQLITE_USER_VERSION:
        raise VersionMismatchError(f"Unexpected SQLite user_version: {uv} (expected {SQLITE_USER_VERSION})")
    row = conn.execute("SELECT * FROM index_metadata WHERE id = 1").fetchone()
    if row is None:
        raise VersionMismatchError("Missing index_metadata row")
    expected_key = compute_index_key(model_name, vector_dimension, preprocess_version, index_version)
    mismatches = []
    if row["model_name"] != model_name:
        mismatches.append(f"model_name: {row['model_name']} != {model_name}")
    if row["vector_dimension"] != vector_dimension:
        mismatches.append(f"vector_dimension: {row['vector_dimension']} != {vector_dimension}")
    if row["preprocess_version"] != preprocess_version:
        mismatches.append(f"preprocess_version: {row['preprocess_version']} != {preprocess_version}")
    if row["index_version"] != index_version:
        mismatches.append(f"index_version: {row['index_version']} != {index_version}")
    if row["index_key"] != expected_key:
        mismatches.append("index_key mismatch")
    if mismatches:
        raise VersionMismatchError(
            "Model/preprocessing/version mismatch: " + "; ".join(mismatches)
        )
    return row


class LoadedVectorIndex:
    """In-memory read-only normalized vector matrix and linked formal product catalog."""

    def __init__(
        self,
        *,
        db_path: Path,
        metadata: dict,
        image_shas: list[str],
        image_paths: list[str],
        matrix: np.ndarray,
        products_by_sha: dict[str, list[dict]],
    ):
        self.db_path = db_path
        self.metadata = metadata
        self.image_shas = image_shas
        self.image_paths = image_paths
        self.matrix = matrix
        self.products_by_sha = products_by_sha

    @classmethod
    def load(cls, db_path: Path | str, *, include_inactive: bool = False) -> LoadedVectorIndex:
        """Load formal product vectors once from read-only SQLite into a NumPy matrix."""
        resolved = Path(db_path).resolve()
        with open_readonly_db(resolved) as conn:
            meta_row = verify_metadata_compatibility(conn)
            metadata = dict(meta_row)

            pkg_rows = conn.execute(
                """
                SELECT packaging_id, product_id, packing_qty, carton_count, sort_order
                FROM product_packagings
                WHERE is_deleted = 0
                ORDER BY product_id, sort_order, packaging_id
                """
            ).fetchall()
            pkgs_by_pid: dict[int, list[dict]] = {}
            for pk in pkg_rows:
                pkgs_by_pid.setdefault(pk["product_id"], []).append(
                    {
                        "packaging_id": pk["packaging_id"],
                        "packing_qty": pk["packing_qty"],
                        "carton_count": pk["carton_count"],
                        "sort_order": pk["sort_order"],
                    }
                )

            active_filter = "" if include_inactive else "AND p.is_active = 1"
            prod_rows = conn.execute(
                f"""
                SELECT p.product_id, p.product_code, p.original_product_code, p.is_active,
                       p.category_id, c.name AS category_name, p.warehouse_id,
                       p.size, p.unit, p.remark, p.image_path, p.image_sha256
                FROM products p
                LEFT JOIN categories c ON c.category_id = p.category_id
                WHERE p.is_deleted = 0 {active_filter}
                ORDER BY p.product_code, p.product_id
                """
            ).fetchall()

            products_by_sha: dict[str, list[dict]] = {}
            for pr in prod_rows:
                prod_dict = {
                    "product_id": pr["product_id"],
                    "product_code": pr["product_code"],
                    "original_product_code": pr["original_product_code"],
                    "is_active": pr["is_active"],
                    "category_id": pr["category_id"],
                    "category_name": pr["category_name"],
                    "warehouse_id": pr["warehouse_id"],
                    "size": pr["size"],
                    "unit": pr["unit"],
                    "remark": pr["remark"],
                    "image_path": pr["image_path"],
                    "packagings": pkgs_by_pid.get(pr["product_id"], []),
                }
                products_by_sha.setdefault(pr["image_sha256"], []).append(prod_dict)

            vec_rows = conn.execute(
                """
                SELECT image_sha256, image_path, embedding
                FROM image_vectors
                WHERE status = 'succeeded' AND embedding IS NOT NULL
                ORDER BY image_sha256
                """
            ).fetchall()

            image_shas: list[str] = []
            image_paths: list[str] = []
            vectors: list[np.ndarray] = []

            for vr in vec_rows:
                sha = vr["image_sha256"]
                if sha not in products_by_sha:
                    continue
                vec, _ = normalize_vector(np.frombuffer(vr["embedding"], dtype=np.dtype("<f4")))
                image_shas.append(sha)
                image_paths.append(vr["image_path"])
                vectors.append(vec)

            if not vectors:
                raise ValueError("No eligible succeeded vectors found in index database")

            matrix = np.stack(vectors).astype(np.dtype("<f4"), copy=False)
            return cls(
                db_path=resolved,
                metadata=metadata,
                image_shas=image_shas,
                image_paths=image_paths,
                matrix=matrix,
                products_by_sha=products_by_sha,
            )

    def search_vector(self, query_vector: object, *, top_k: int = DEFAULT_TOP_K) -> list[dict]:
        """Rank indexed images by cosine similarity and expand all formal product_codes per image."""
        if not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}, got {top_k}")
        q_norm, _ = normalize_vector(query_vector)
        scores = np.clip(self.matrix @ q_norm, -1.0, 1.0)
        k = min(top_k, len(self.image_shas))
        ranked = sorted(
            zip(self.image_shas, self.image_paths, scores.tolist()),
            key=lambda item: (-item[2], item[0]),
        )[:k]

        candidates: list[dict] = []
        for rank, (sha, img_path, sim) in enumerate(ranked, start=1):
            prods = self.products_by_sha[sha]
            codes = [p["product_code"] for p in prods]
            candidates.append(
                {
                    "rank": rank,
                    "similarity": round(float(sim), 6),
                    "image_sha256": sha,
                    "image_path": img_path,
                    "is_shared_image": len(prods) > 1,
                    "shared_product_count": len(prods),
                    "product_codes": codes,
                    "products": prods,
                }
            )
        return candidates


def evaluate_uncertainty(
    candidates: list[dict],
    *,
    high_threshold: float = DEFAULT_HIGH_CONFIDENCE_SCORE,
    margin_threshold: float = DEFAULT_MIN_CONFIDENCE_MARGIN,
) -> tuple[str, list[str]]:
    """Determine review status without ever auto-confirming a match."""
    if not candidates:
        return "UNCERTAIN_MANUAL_CHECK", ["未找到任何候选商品"]

    reasons: list[str] = []
    top1 = candidates[0]
    top1_sim = float(top1["similarity"])
    if top1_sim < high_threshold:
        reasons.append(f"最高相似度({top1_sim:.4f})低于阈值({high_threshold:.2f})")

    if len(candidates) >= 2:
        margin = top1_sim - float(candidates[1]["similarity"])
        if margin < margin_threshold:
            reasons.append(f"Top1与Top2分差({margin:.4f})小于阈值({margin_threshold:.2f})")

    if top1["is_shared_image"]:
        codes_str = "、".join(top1["product_codes"])
        reasons.append(f"Top1为共用图片(对应{top1['shared_product_count']}个正式货号: {codes_str})，需人工核对规格")

    if any(p["is_active"] == 0 for p in top1["products"]):
        reasons.append("Top1包含已停用商品，需人工确认是否可售")

    if reasons:
        return "UNCERTAIN_MANUAL_CHECK", reasons
    return "CANDIDATE_REVIEW", []


class IndexCache:
    """Thread-safe read-only cache of active and all (including inactive) vector indexes with mtime reload."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path).resolve()
        self._lock = threading.Lock()
        self._mtime_ns: int | None = None
        self._active_index: LoadedVectorIndex | None = None
        self._all_index: LoadedVectorIndex | None = None
        self._products_by_code: dict[str, dict] = {}

    def _ensure_loaded(self) -> tuple[LoadedVectorIndex, LoadedVectorIndex]:
        with self._lock:
            if not self.db_path.is_file():
                raise FileNotFoundError(f"SQLite index not found: {self.db_path}")
            cur_mtime = self.db_path.stat().st_mtime_ns
            if self._active_index is None or self._all_index is None or self._mtime_ns != cur_mtime:
                active_idx = LoadedVectorIndex.load(self.db_path, include_inactive=False)
                all_idx = LoadedVectorIndex.load(self.db_path, include_inactive=True)
                by_code: dict[str, dict] = {}
                for prods in all_idx.products_by_sha.values():
                    for prod in prods:
                        by_code[str(prod["product_code"])] = prod
                self._active_index = active_idx
                self._all_index = all_idx
                self._products_by_code = by_code
                self._mtime_ns = cur_mtime
            return self._active_index, self._all_index

    def stats(self) -> dict:
        try:
            active_idx, all_idx = self._ensure_loaded()
            return {
                "ready": True,
                "db_path": str(self.db_path),
                "active_vectors": len(active_idx.image_shas),
                "total_vectors": len(all_idx.image_shas),
                "total_products": len(self._products_by_code),
                "source_export_time": active_idx.metadata.get("source_export_time"),
                "index_version": active_idx.metadata.get("index_version"),
            }
        except Exception as exc:
            return {
                "ready": False,
                "db_path": str(self.db_path),
                "error": f"{type(exc).__name__}: {exc}",
            }

    def search_both(self, query_vec: object, *, top_k: int = DEFAULT_TOP_K) -> tuple[list[dict], list[dict]]:
        """Search active catalog and extract inactive fallback candidates using the same embedding."""
        active_idx, all_idx = self._ensure_loaded()
        active_cands = active_idx.search_vector(query_vec, top_k=top_k)
        all_cands = all_idx.search_vector(query_vec, top_k=top_k)

        active_shas = {c["image_sha256"] for c in active_cands}
        inactive_cands: list[dict] = []
        for cand in all_cands:
            has_inactive = any(p.get("is_active") == 0 for p in cand.get("products", []))
            if cand["image_sha256"] not in active_shas or has_inactive:
                inactive_cands.append(cand)
        return active_cands, inactive_cands[:top_k]

    def lookup_products(self, query: str, *, limit: int = 20) -> list[dict]:
        """Search indexed formal products (active and inactive) by product_code substring."""
        self._ensure_loaded()
        q = (query or "").strip().lower()
        if not q:
            return []
        exact: list[dict] = []
        prefix: list[dict] = []
        contains: list[dict] = []
        for code, prod in self._products_by_code.items():
            low = code.lower()
            if low == q:
                exact.append(prod)
            elif low.startswith(q):
                prefix.append(prod)
            elif q in low:
                contains.append(prod)
        ordered = exact + sorted(prefix, key=lambda p: p["product_code"]) + sorted(
            contains, key=lambda p: p["product_code"]
        )
        return ordered[:limit]
