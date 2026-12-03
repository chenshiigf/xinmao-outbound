"""Self-contained offline tests for the standalone xinmao-outbound backend."""

from __future__ import annotations

import csv
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

import httpx
import numpy as np
from PIL import Image

from app.config import (
    INDEX_VERSION,
    MODEL_NAME,
    PREPROCESS_VERSION,
    SCHEMA_VERSION,
    SQLITE_USER_VERSION,
    VECTOR_DIMENSION,
    compute_index_key,
)
from app.credentials import CredentialError, read_api_key
from app.outbound_service import OutboundService, _annotate_candidates_packing, _pick_suggested_code
from app.picking_sheet import compare_quantities
from app.vision_parser import (
    VLCallError,
    _merge_same_photo_items,
    crop_image_norm,
    merge_field_and_delivery,
    normalize_bbox,
    normalize_customer_code,
    normalize_qty_text,
    request_vl_json,
    save_normalized_original,
)

try:
    from fastapi.testclient import TestClient
    from app.main import create_app

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


TEST_SCHEMA_SQL = """
CREATE TABLE index_metadata (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    schema_version TEXT NOT NULL,
    index_version TEXT NOT NULL,
    index_key TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_endpoint TEXT NOT NULL,
    vector_dimension INTEGER NOT NULL,
    vector_dtype TEXT NOT NULL,
    vector_normalization TEXT NOT NULL,
    preprocess_version TEXT NOT NULL,
    source_system TEXT NOT NULL,
    source_export_time TEXT NOT NULL,
    source_archive_name TEXT NOT NULL,
    source_archive_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE image_vectors (
    image_sha256 TEXT PRIMARY KEY,
    image_path TEXT NOT NULL,
    embedding BLOB,
    vector_norm REAL,
    status TEXT NOT NULL
);
CREATE TABLE categories (
    category_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    is_deleted INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    product_code TEXT NOT NULL,
    original_product_code TEXT,
    image_path TEXT NOT NULL,
    image_sha256 TEXT NOT NULL,
    is_active INTEGER NOT NULL,
    is_deleted INTEGER NOT NULL DEFAULT 0,
    category_id INTEGER NOT NULL,
    warehouse_id INTEGER NOT NULL,
    size TEXT NOT NULL DEFAULT '',
    unit TEXT NOT NULL,
    remark TEXT
);
CREATE TABLE product_packagings (
    packaging_id INTEGER PRIMARY KEY,
    product_id INTEGER NOT NULL,
    packing_qty INTEGER,
    carton_count INTEGER NOT NULL,
    sort_order INTEGER NOT NULL,
    is_deleted INTEGER NOT NULL DEFAULT 0
);
"""


def _make_webp(color: tuple[int, int, int], size: tuple[int, int] = (200, 200)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, "WEBP", quality=90)
    return buf.getvalue()


def _make_jpeg_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def _basis_vector(idx: int) -> np.ndarray:
    v = np.zeros(VECTOR_DIMENSION, dtype=np.dtype("<f4"))
    v[idx] = 1.0
    return v


def _build_temp_index(root: Path) -> tuple[Path, Path, Path]:
    data_center = root / "data_center"
    img_root = data_center / "01_商品图片" / "展示图片"
    db_path = data_center / "03_向量索引" / "test_vectors.sqlite"
    (img_root / "products" / "main").mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    specs = {
        "products/main/red.webp": (_make_webp((220, 40, 40)), _basis_vector(0)),
        "products/main/shared_blue.webp": (_make_webp((40, 80, 220)), _basis_vector(1)),
        "products/main/inactive_green.webp": (_make_webp((40, 190, 60)), _basis_vector(2)),
    }
    shas = {}
    for rel, (raw, _) in specs.items():
        (img_root / rel).write_bytes(raw)
        shas[rel] = hashlib.sha256(raw).hexdigest()

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(TEST_SCHEMA_SQL)
        conn.execute(f"PRAGMA user_version = {SQLITE_USER_VERSION}")
        conn.execute(
            """
            INSERT INTO index_metadata VALUES (1, ?, ?, ?, ?, 'https://example', ?, 'float32_le', 'l2', ?,
            'inventory-system-v1', '20261126-160927', 'test.tar.gz', '0000', '2026-12-01T00:00:00Z', '2026-12-01T00:00:00Z')
            """,
            (SCHEMA_VERSION, INDEX_VERSION, compute_index_key(), MODEL_NAME, VECTOR_DIMENSION, PREPROCESS_VERSION),
        )
        conn.execute("INSERT INTO categories VALUES (1, '杯盘', 0)")
        for rel, (_, vec) in specs.items():
            conn.execute(
                "INSERT INTO image_vectors VALUES (?, ?, ?, 1.0, 'succeeded')",
                (shas[rel], rel, vec.tobytes()),
            )
        products = [
            (1, "251649", None, "products/main/red.webp", shas["products/main/red.webp"], 1, 0, 1, 1, "10*14cm", "pcs", None),
            (2, "250442", None, "products/main/shared_blue.webp", shas["products/main/shared_blue.webp"], 1, 0, 1, 2, "大号", "pcs", "共用大号"),
            (3, "250443", None, "products/main/shared_blue.webp", shas["products/main/shared_blue.webp"], 1, 0, 1, 2, "小号", "pcs", "共用小号"),
            (4, "250969", None, "products/main/inactive_green.webp", shas["products/main/inactive_green.webp"], 0, 0, 1, 1, "18*12cm", "pcs", "老款停用"),
        ]
        conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", products)
        packagings = [
            (1, 1, 48, 10, 0, 0),
            (2, 2, 48, 5, 0, 0),
            (3, 3, 24, 8, 0, 0),
            (4, 4, 4, 2, 0, 0),
        ]
        conn.executemany("INSERT INTO product_packagings VALUES (?, ?, ?, ?, ?, ?)", packagings)
        conn.commit()
    finally:
        conn.close()

    return data_center, db_path, img_root


def _make_sample_field_photo() -> bytes:
    img = Image.new("RGB", (1000, 500), (255, 255, 255))
    img.paste(Image.new("RGB", (260, 320), (220, 40, 40)), (40, 40))
    img.paste(Image.new("RGB", (260, 320), (40, 80, 220)), (360, 40))
    img.paste(Image.new("RGB", (260, 320), (40, 190, 60)), (680, 40))
    return _make_jpeg_bytes(img)


def _make_delivery_photo() -> bytes:
    return _make_jpeg_bytes(Image.new("RGB", (800, 600), (245, 248, 252)))


def _color_embed_fn(jpeg_bytes: bytes, _code: str) -> np.ndarray:
    with Image.open(BytesIO(jpeg_bytes)) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    r, g, b = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
    if r > b and r > g:
        return _basis_vector(0)
    if b > r and b > g:
        return _basis_vector(1)
    return _basis_vector(2)


class StandaloneOutboundTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.block_net = patch.object(
            httpx.HTTPTransport,
            "handle_request",
            side_effect=AssertionError("Real network traffic is forbidden in offline tests"),
        )
        self.block_net.start()
        self.addCleanup(self.block_net.stop)

    def test_env_credentials_precedence(self):
        secret_file = self.root / "key.txt"
        secret_file.write_text("sk-from-file-123\n", encoding="utf-8")
        with patch.dict(
            os.environ,
            {"DASHSCOPE_API_KEY": "sk-from-env-456", "DASHSCOPE_API_KEY_FILE": str(secret_file)},
            clear=False,
        ):
            self.assertEqual(read_api_key(), "sk-from-file-123")

        with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "sk-from-env-456"}, clear=False):
            os.environ.pop("DASHSCOPE_API_KEY_FILE", None)
            self.assertEqual(read_api_key(), "sk-from-env-456")

        with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "bad key"}, clear=False):
            os.environ.pop("DASHSCOPE_API_KEY_FILE", None)
            with self.assertRaises(CredentialError):
                read_api_key()

    def test_vision_helpers_and_qty_comparison(self):
        n1, px1 = normalize_bbox([100, 200, 500, 600], 1000, 500)
        self.assertEqual((n1, px1), ([100, 200, 500, 600], (100, 100, 500, 300)))
        self.assertIsNone(normalize_bbox([10, 10, 12, 12], 500, 500))

        raw_img = Image.new("RGB", (200, 400), (0, 0, 255))
        raw_img.paste(Image.new("RGB", (200, 200), (255, 0, 0)), (0, 0))
        exif = Image.Exif()
        exif[0x0112] = 6
        buf = BytesIO()
        raw_img.save(buf, format="JPEG", exif=exif.tobytes(), quality=95)
        orig_path = self.root / "exif_norm.jpg"
        w, h = save_normalized_original(buf.getvalue(), orig_path)
        self.assertEqual((w, h), (400, 200))
        crop_path = self.root / "exif_crop.jpg"
        crop_image_norm(orig_path, [600, 100, 950, 900], crop_path, pad_ratio=0.0)
        with Image.open(crop_path) as cropped:
            self.assertGreater(np.asarray(cropped.convert("RGB"))[:, :, 0].mean(), 200)

        err_transport = httpx.MockTransport(
            lambda _req: httpx.Response(401, json={"error": {"code": "InvalidApiKey", "message": "Bad sk-secret-abc"}})
        )
        with self.assertRaises(VLCallError) as ctx:
            request_vl_json(b"jpeg", "prompt", "sk-secret-abc", transport=err_transport)
        self.assertNotIn("sk-secret-abc", str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

        self.assertEqual(normalize_qty_text("2X 48ps"), "2箱×48pcs")
        self.assertEqual(normalize_customer_code(" m26－14 "), "M26-14")
        comp = compare_quantities("2X 48ps", "2箱×48pcs")
        self.assertEqual((comp.status, comp.primary_label), ("MATCH", "一致"))

        merged_photo = _merge_same_photo_items(
            [
                {"customer_code": "M26-1", "field_qty": "2X 48ps", "remark": "", "bbox": [100, 200, 500, 700]},
                {"customer_code": "UNKNOWN_1", "field_qty": "", "remark": "", "bbox": [520, 220, 900, 710]},
            ]
        )
        self.assertEqual(len(merged_photo), 1)
        self.assertEqual(merged_photo[0]["bbox"], [100, 200, 900, 710])

        merged_rows = merge_field_and_delivery(
            [{"customer_code": "m26-10", "field_qty": "2X 12set", "remark": "", "crop_image": "c.jpg"}],
            [{"customer_code": "M26-10", "delivery_qty": "2箱×12", "remark": "完"}],
        )
        self.assertEqual(merged_rows[0]["customer_code"], "M26-10")
        self.assertEqual(merged_rows[0]["delivery_qty"], "2箱×12set")

    def test_outbound_service_lifecycle_and_vl_settings(self):
        data_center, db_path, img_root = _build_temp_index(self.root)
        work_dir = self.root / "work"

        with self.assertRaises(ValueError):
            OutboundService(db_path=db_path, image_root=img_root, work_dir=data_center / "bad", data_root=data_center)

        embed_calls: list[str] = []

        def fake_embed(jpeg_bytes: bytes, code: str) -> np.ndarray:
            embed_calls.append(code)
            return _color_embed_fn(jpeg_bytes, code)

        def fake_vl(kind: str, _p: Path) -> dict:
            if kind == "field":
                return {
                    "items": [
                        {"customer_code": "66259-65", "field_qty": "1箱×48pcs", "remark": "", "bbox": [40, 80, 300, 720]},
                        {"customer_code": "261-6", "field_qty": "3箱×24pcs", "remark": "混款", "bbox": [360, 80, 620, 720]},
                        {"customer_code": "66259-10", "field_qty": "3箱×4pcs", "remark": "", "bbox": [680, 80, 940, 720]},
                    ]
                }
            return {
                "customer_name": "玉天",
                "delivery_no": "4100005",
                "items": [
                    {"customer_code": "66259-65", "delivery_qty": "1箱×48pcs", "remark": ""},
                    {"customer_code": "261-6", "delivery_qty": "2箱×24pcs+1箱×21pcs(完欠1个)", "remark": "尾箱"},
                ],
            }

        svc = OutboundService(
            db_path=db_path,
            image_root=img_root,
            work_dir=work_dir,
            data_root=data_center,
            ttl_days=7,
            embed_fn=fake_embed,
            vl_fn=fake_vl,
        )

        # Tie-breaking via remark & low-sim suppression
        tied = [
            {"rank": 1, "similarity": 0.928, "products": [{"product_code": "252486", "packagings": [], "remark": "60"}]},
            {"rank": 2, "similarity": 0.921, "products": [{"product_code": "252488", "packagings": [], "remark": "36"}]},
        ]
        self.assertEqual(_pick_suggested_code(_annotate_candidates_packing(tied, "2箱×36pcs", "2箱×36pcs")), "252488")
        low = [{"rank": 1, "similarity": 0.69, "products": [{"product_code": "250608", "packagings": [], "remark": None}]}]
        self.assertEqual(_pick_suggested_code(_annotate_candidates_packing(low, "2箱×18pcs", "2箱×18pcs")), "")

        # VL settings memory-only
        upd = svc.update_vl_settings(model="qwen3.8-max", api_key="sk-custom-mem")
        self.assertTrue(upd["custom_api_key_set"])
        self.assertNotIn("sk-custom-mem", json.dumps(upd))
        svc.update_vl_settings(reset_defaults=True)

        created = svc.create_task(
            customer_name="",
            delivery_no="",
            field_files=[("field1.jpg", _make_sample_field_photo())],
            delivery_files=[("deliv1.jpg", _make_delivery_photo())],
        )
        task_id = created["task_id"]
        ready = svc.run_task_pipeline(task_id)
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(len(embed_calls), 3)

        it1, it2, it3 = ready["items"]
        self.assertEqual(it1["suggested_code"], "251649")
        self.assertEqual(it2["suggested_code"], "250443")
        self.assertTrue(any("250969" in c["product_codes"] for c in it3["inactive_candidates"]))

        svc.update_item(task_id, it1["item_id"], {"formal_code": "251649"})
        svc.update_item(task_id, it2["item_id"], {"formal_code": "250443"})
        svc.update_item(task_id, it3["item_id"], {"formal_code": "250969(停用)"})

        exported = svc.export_task(task_id)
        csv_path = svc.resolve_task_file(task_id, exported["exports"]["confirmed_csv_rel"])
        png_path = svc.resolve_task_file(task_id, exported["exports"]["picking_sheet_png_rel"])
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["customer_code", "formal_code", "field_qty", "delivery_qty"])
        self.assertEqual(rows[3], ["66259-10", "250969(停用)", "3箱×4pcs", ""])
        with Image.open(png_path) as im:
            self.assertEqual(im.format, "PNG")

        removed = svc.cleanup_expired_tasks(now_ts=time.time() + 8 * 86400)
        self.assertIn(task_id, removed)


@unittest.skipUnless(HAS_FASTAPI, "fastapi not installed")
class StandaloneWebTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data_center, self.db_path, self.img_root = _build_temp_index(self.root)
        self.work_dir = self.root / "work"

    def test_web_api_end_to_end(self):
        svc = OutboundService(
            db_path=self.db_path,
            image_root=self.img_root,
            work_dir=self.work_dir,
            data_root=self.data_center,
            embed_fn=_color_embed_fn,
            vl_fn=lambda kind, _p: (
                {"items": [{"customer_code": "66259-65", "field_qty": "1箱×48pcs", "remark": "", "bbox": [40, 80, 300, 720]}]}
                if kind == "field"
                else {"customer_name": "玉天", "delivery_no": "99001", "items": [{"customer_code": "66259-65", "delivery_qty": "1箱×48pcs", "remark": ""}]}
            ),
        )
        client = TestClient(create_app(svc, access_key="top-secret-pass"))

        r_html = client.get("/")
        self.assertEqual(r_html.status_code, 200)
        self.assertIn("出库核对工作台", r_html.text)
        self.assertIn("modelModal", r_html.text)
        self.assertIn("exportView", r_html.text)

        self.assertEqual(client.get("/api/settings/vl").status_code, 401)
        self.assertEqual(client.post("/api/auth/login", json={"access_key": "top-secret-pass"}).status_code, 200)

        r_vl = client.post("/api/settings/vl", json={"model": "qwen3.5-plus", "api_key": "sk-web-secret"})
        self.assertEqual(r_vl.status_code, 200)
        self.assertNotIn("sk-web-secret", r_vl.text)
        self.assertEqual(client.post("/api/settings/vl", json={"reset_defaults": True}).status_code, 200)

        r_create = client.post(
            "/api/tasks",
            data={"customer_name": "", "delivery_no": ""},
            files=[
                ("field_images", ("field.jpg", _make_sample_field_photo(), "image/jpeg")),
                ("delivery_images", ("deliv.jpg", _make_delivery_photo(), "image/jpeg")),
            ],
        )
        self.assertEqual(r_create.status_code, 200)
        task_id = r_create.json()["task_id"]

        session = None
        for _ in range(40):
            session = client.get(f"/api/tasks/{task_id}").json()
            if session["status"] in ("ready", "error"):
                break
            time.sleep(0.05)
        self.assertEqual(session["status"], "ready")
        item_id = session["items"][0]["item_id"]

        client.patch(f"/api/tasks/{task_id}/items/{item_id}", json={"formal_code": "251649"})
        ex = client.post(f"/api/tasks/{task_id}/export", json={}).json()["exports"]
        self.assertIn("251649", client.get(f"/api/tasks/{task_id}/files/{ex['confirmed_csv_rel']}?download=1").text)
        self.assertEqual(client.get(f"/api/tasks/{task_id}/files/{ex['picking_sheet_png_rel']}?download=1").content[:4], b"\x89PNG")
        self.assertEqual(client.get(f"/api/tasks/{task_id}/files/../../etc/passwd").status_code, 404)


if __name__ == "__main__":
    unittest.main()
