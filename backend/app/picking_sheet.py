"""Single-PNG horizontal picking comparison sheet renderer and 2D quantity difference checker."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .config import assert_safe_output_dir
from .vector_index import open_readonly_db

_BOLD_FONT_CANDIDATES = (
    Path(r"C:\Windows\Fonts\msyhbd.ttc"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\Dengb.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
)
_REGULAR_FONT_CANDIDATES = (
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
    Path(r"C:\Windows\Fonts\Deng.ttf"),
    Path(r"C:\Windows\Fonts\simsun.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
)

_QTY_PATTERN = re.compile(
    r"^\s*(\d+)\s*(?:箱|件|ctn|ctns)?\s*[×xX*]\s*(\d+)\s*([a-zA-Z\u4e00-\u9fff]*)\s*$"
)

# Blue-and-white clean theme palette
_BLUE_HEADER = (27, 79, 156)        # #1B4F9C
_BLUE_COL_BG = (235, 243, 252)      # #EBF3FC
_BLUE_ACCENT = (37, 99, 200)        # #2563C8
_BORDER_COLOR = (206, 219, 235)     # #CEDBEB
_ROW_ALT_BG = (250, 252, 255)       # #FAFCFF
_WHITE = (255, 255, 255)
_TEXT_DARK = (24, 34, 48)
_TEXT_MUTED = (96, 110, 128)

_GREEN_BG = (232, 247, 238)
_GREEN_FG = (21, 127, 61)
_RED_BG = (253, 236, 236)
_RED_FG = (198, 40, 40)
_YELLOW_BG = (255, 248, 225)
_YELLOW_FG = (178, 106, 0)


@dataclass(frozen=True)
class ParsedQuantity:
    cartons: int | None
    packing_qty: int | None
    unit: str
    raw: str

    @property
    def is_valid(self) -> bool:
        return (
            self.cartons is not None
            and self.packing_qty is not None
            and self.cartons > 0
            and self.packing_qty > 0
        )

    @property
    def total(self) -> int | None:
        if not self.is_valid:
            return None
        assert self.cartons is not None and self.packing_qty is not None
        return self.cartons * self.packing_qty


@dataclass(frozen=True)
class QuantityComparison:
    status: str  # "MATCH", "DIFF", "CHECK"
    primary_label: str
    detail_lines: list[str]
    has_diff: bool
    field_total: int | None
    delivery_total: int | None
    unit: str


@dataclass(frozen=True)
class PickingSheetRow:
    customer_code: str
    customer_image_path: Path | None
    formal_code: str
    formal_image_path: Path | None
    match_confirmed: bool
    is_shared_image: bool
    shared_codes: list[str]
    field_qty: str
    delivery_qty: str
    comparison: QuantityComparison


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _BOLD_FONT_CANDIDATES if bold else _REGULAR_FONT_CANDIDATES
    for fp in candidates:
        if fp.is_file():
            try:
                return ImageFont.truetype(str(fp), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def parse_quantity_spec(text: object) -> ParsedQuantity:
    """Parse strings like '15箱×24set' or '3×12个' into cartons, packing_qty, and unit."""
    raw = "" if text is None else str(text).strip()
    if not raw:
        return ParsedQuantity(None, None, "", "")
    m = _QTY_PATTERN.match(raw)
    if not m:
        return ParsedQuantity(None, None, "", raw)
    cartons = int(m.group(1))
    packing = int(m.group(2))
    unit = m.group(3).strip()
    return ParsedQuantity(cartons=cartons, packing_qty=packing, unit=unit, raw=raw)


def _norm_unit(u: str) -> str:
    cleaned = u.strip().lower()
    if cleaned in {"p", "pc", "ps", "pes", "pce", "pcs"}:
        return "pcs"
    if cleaned in {"set", "sets"}:
        return "set"
    return cleaned


def compare_quantities(field_qty: object, delivery_qty: object) -> QuantityComparison:
    """Compare cartons, per-carton packing qty, and total pieces with safe unit/missing checks."""
    f = parse_quantity_spec(field_qty)
    d = parse_quantity_spec(delivery_qty)

    if not f.raw and not d.raw:
        return QuantityComparison("CHECK", "待核对", ["缺少数量信息"], True, None, None, "")
    if not f.raw:
        return QuantityComparison("CHECK", "待核对", ["缺少现场定货数量"], True, None, d.total, d.unit)
    if not d.raw:
        return QuantityComparison("CHECK", "待核对", ["缺少出库单实际数量"], True, f.total, None, f.unit)
    if not f.is_valid or not d.is_valid:
        has_split_or_note = any(ch in text for text in (f.raw, d.raw) for ch in ("+", "(", "（"))
        detail = ["含拆箱/备注，需人工核对"] if has_split_or_note else ["数量格式不完整"]
        return QuantityComparison("CHECK", "待核对", detail, True, f.total, d.total, f.unit or d.unit)

    assert f.cartons is not None and f.packing_qty is not None and f.total is not None
    assert d.cartons is not None and d.packing_qty is not None and d.total is not None

    if not f.unit or not d.unit:
        return QuantityComparison("CHECK", "待核对", ["缺少单位，需人工核对"], True, f.total, d.total, f.unit or d.unit)
    if _norm_unit(f.unit) != _norm_unit(d.unit):
        return QuantityComparison(
            "CHECK",
            "待核对",
            [f"单位不一致 ({f.unit} vs {d.unit})"],
            True,
            f.total,
            d.total,
            "",
        )

    unit = d.unit
    total1 = f.total
    total2 = d.total
    dc = d.cartons - f.cartons
    dp = d.packing_qty - f.packing_qty
    dt = total2 - total1

    if dc == 0 and dp == 0:
        return QuantityComparison("MATCH", "一致", [f"共 {total2}{unit}"], False, total1, total2, unit)

    if dc < 0 and dp == 0:
        return QuantityComparison(
            "DIFF",
            f"少发 {abs(dc)} 箱",
            [f"少 {abs(dt)}{unit} (实{total2}/定{total1})"],
            True,
            total1,
            total2,
            unit,
        )

    if dc > 0 and dp == 0:
        return QuantityComparison(
            "DIFF",
            f"多发 {dc} 箱",
            [f"多 {dt}{unit} (实{total2}/定{total1})"],
            True,
            total1,
            total2,
            unit,
        )

    if dc == 0 and dp != 0:
        delta_word = "多" if dt > 0 else "少"
        return QuantityComparison(
            "DIFF",
            "装箱数变化",
            [f"每箱 {f.packing_qty}→{d.packing_qty}{unit}", f"总件数{delta_word} {abs(dt)}{unit}"],
            True,
            total1,
            total2,
            unit,
        )

    # Both cartons and packing_qty changed
    if dt == 0:
        return QuantityComparison(
            "CHECK",
            "装箱数变化",
            [f"箱数 {f.cartons}→{d.cartons}箱", f"总件数一致 ({total2}{unit})"],
            True,
            total1,
            total2,
            unit,
        )

    box_label = f"少{abs(dc)}箱" if dc < 0 else f"多{dc}箱"
    total_word = "少发" if dt < 0 else "多发"
    return QuantityComparison(
        "DIFF",
        f"{box_label} · 装箱数变化",
        [f"每箱 {f.packing_qty}→{d.packing_qty}{unit}", f"总件数{total_word} {abs(dt)}{unit}"],
        True,
        total1,
        total2,
        unit,
    )


def build_picking_sheet_filename(customer_name: str, delivery_no: str) -> str:
    """Build sanitized '<customer>_<delivery_no>_拣货对照.png' filename."""
    clean_cust = re.sub(r'[\\/:*?"<>|\s]+', "_", (customer_name or "客户").strip()).strip("_") or "客户"
    clean_no = re.sub(r'[\\/:*?"<>|\s]+', "_", (delivery_no or "订单").strip()).strip("_") or "订单"
    return f"{clean_cust}_{clean_no}_拣货对照.png"


def _fit_image_box(path: Path, box_w: int, box_h: int) -> Image.Image:
    with Image.open(path) as src:
        img = ImageOps.exif_transpose(src)
        if "A" in img.getbands() or "transparency" in img.info:
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, _WHITE)
            bg.paste(rgba, mask=rgba.getchannel("A"))
            rgb = bg
        else:
            rgb = img if img.mode == "RGB" else img.convert("RGB")
        rgb.thumbnail((box_w, box_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (box_w, box_h), _WHITE)
        canvas.paste(rgb, ((box_w - rgb.width) // 2, (box_h - rgb.height) // 2))
        return canvas


def _fit_font_for_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    *,
    start_size: int = 40,
    min_size: int = 24,
    bold: bool = True,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for size in range(start_size, min_size - 1, -2):
        font = _load_font(size, bold=bold)
        bbox = draw.textbbox((0, 0), text, font=font)
        if bbox[2] - bbox[0] <= max_width:
            return font
    return _load_font(min_size, bold=bold)


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font,
    fill: tuple[int, int, int],
) -> None:
    x0, y0, x1, y1 = box
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = x0 + (x1 - x0 - tw) // 2 - bbox[0]
    ty = y0 + (y1 - y0 - th) // 2 - bbox[1]
    draw.text((tx, ty), text, fill=fill, font=font)


def _draw_match_arrow(draw: ImageDraw.ImageDraw, cx: int, cy: int) -> None:
    shaft_left = cx - 18
    shaft_right = cx + 10
    draw.line([(shaft_left, cy), (shaft_right, cy)], fill=_BLUE_ACCENT, width=5)
    head = [(cx + 20, cy), (cx + 4, cy - 11), (cx + 4, cy + 11)]
    draw.polygon(head, fill=_BLUE_ACCENT)


def render_picking_sheet_png(
    rows: list[PickingSheetRow],
    *,
    customer_name: str,
    delivery_no: str,
    output_dir: Path | str,
) -> Path:
    """Render a clean blue-and-white horizontal table PNG picking sheet."""
    safe_out = assert_safe_output_dir(output_dir)
    safe_out.mkdir(parents=True, exist_ok=True)
    out_path = safe_out / build_picking_sheet_filename(customer_name, delivery_no)

    col_defs = [
        ("临时货号", 230),
        ("临时图片", 360),
        ("匹配", 72),
        ("库存货号", 270),
        ("展示图片", 360),
        ("现场定货", 270),
        ("出库单实际", 270),
        ("对比结果", 320),
    ]
    margin_x = 24
    table_w = sum(w for _, w in col_defs)
    canvas_w = table_w + 2 * margin_x
    header_h = 112
    col_header_h = 58
    row_h = 304
    bottom_pad = 28
    canvas_h = header_h + col_header_h + max(1, len(rows)) * row_h + bottom_pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), _WHITE)
    draw = ImageDraw.Draw(canvas)

    # Top business blue banner: ONLY customer name, delivery no, item count
    draw.rectangle([0, 0, canvas_w, header_h], fill=_BLUE_HEADER)
    f_banner = _load_font(36, bold=True)
    f_banner_sub = _load_font(26, bold=False)
    title_text = f"{customer_name} ｜ 送货单 {delivery_no}"
    count_text = f"共 {len(rows)} 项商品"
    draw.text((margin_x, 34), title_text, fill=_WHITE, font=f_banner)
    cbbox = draw.textbbox((0, 0), count_text, font=f_banner_sub)
    draw.text((canvas_w - margin_x - (cbbox[2] - cbbox[0]), 40), count_text, fill=(224, 236, 255), font=f_banner_sub)

    # Column headers
    y_col = header_h
    draw.rectangle([margin_x, y_col, margin_x + table_w, y_col + col_header_h], fill=_BLUE_COL_BG, outline=_BORDER_COLOR, width=2)
    f_col = _load_font(22, bold=True)
    cx = margin_x
    for title, w in col_defs:
        _draw_centered_text(draw, (cx, y_col, cx + w, y_col + col_header_h), title, f_col, _BLUE_HEADER)
        if cx > margin_x:
            draw.line([(cx, y_col), (cx, y_col + col_header_h)], fill=_BORDER_COLOR, width=1)
        cx += w

    f_qty = _load_font(24, bold=True)
    f_sub = _load_font(18, bold=False)
    f_badge = _load_font(22, bold=True)
    f_pill_sm = _load_font(16, bold=True)

    for idx, row in enumerate(rows):
        y0 = header_h + col_header_h + idx * row_h
        y1 = y0 + row_h
        bg = _WHITE if idx % 2 == 0 else _ROW_ALT_BG
        draw.rectangle([margin_x, y0, margin_x + table_w, y1], fill=bg, outline=_BORDER_COLOR, width=2)

        xs = [margin_x]
        for _, w in col_defs:
            xs.append(xs[-1] + w)
        for xline in xs[1:-1]:
            draw.line([(xline, y0), (xline, y1)], fill=_BORDER_COLOR, width=1)

        # 1. 临时货号 (Large bold)
        f_cust_code = _fit_font_for_width(draw, row.customer_code, col_defs[0][1] - 24, start_size=40, min_size=24)
        _draw_centered_text(draw, (xs[0] + 8, y0, xs[1] - 8, y1), row.customer_code, f_cust_code, _TEXT_DARK)

        # 2. 临时图片
        img_box_w, img_box_h = 336, 272
        if row.customer_image_path and row.customer_image_path.is_file():
            thumb = _fit_image_box(row.customer_image_path, img_box_w, img_box_h)
            canvas.paste(thumb, (xs[1] + (col_defs[1][1] - img_box_w) // 2, y0 + (row_h - img_box_h) // 2))
        else:
            _draw_centered_text(draw, (xs[1], y0, xs[2], y1), "无客户图片", f_sub, _TEXT_MUTED)

        # 3. 匹配箭头
        _draw_match_arrow(draw, (xs[2] + xs[3]) // 2, (y0 + y1) // 2)

        # 4. 库存货号 (Large bold + optional manual-check / shared badge)
        code_text = row.formal_code or "待确认"
        f_inv_code = _fit_font_for_width(draw, code_text, col_defs[3][1] - 24, start_size=40, min_size=24)
        if row.match_confirmed and not row.is_shared_image:
            _draw_centered_text(draw, (xs[3] + 8, y0, xs[4] - 8, y1), code_text, f_inv_code, _BLUE_HEADER)
        else:
            _draw_centered_text(draw, (xs[3] + 8, y0 + 28, xs[4] - 8, y1 - 74), code_text, f_inv_code, _BLUE_HEADER)
            badge_txt = "待人工确认" if not row.match_confirmed else f"共用图({len(row.shared_codes)}款)"
            pill_w = 176
            pill_h = 32
            px0 = (xs[3] + xs[4] - pill_w) // 2
            py0 = y1 - 86
            draw.rounded_rectangle([px0, py0, px0 + pill_w, py0 + pill_h], radius=8, fill=_YELLOW_BG, outline=_YELLOW_FG, width=1)
            _draw_centered_text(draw, (px0, py0, px0 + pill_w, py0 + pill_h), badge_txt, f_pill_sm, _YELLOW_FG)
            if row.is_shared_image and len(row.shared_codes) > 1:
                others = "其他: " + ",".join(c for c in row.shared_codes if c != code_text)[:18]
                _draw_centered_text(draw, (xs[3] + 6, y1 - 46, xs[4] - 6, y1 - 14), others, f_pill_sm, _TEXT_MUTED)

        # 5. 展示图片
        if row.formal_image_path and row.formal_image_path.is_file():
            thumb = _fit_image_box(row.formal_image_path, img_box_w, img_box_h)
            canvas.paste(thumb, (xs[4] + (col_defs[4][1] - img_box_w) // 2, y0 + (row_h - img_box_h) // 2))
        else:
            _draw_centered_text(draw, (xs[4], y0, xs[5], y1), "无展示图片", f_sub, _TEXT_MUTED)

        # 6. 现场定货
        f_parsed = parse_quantity_spec(row.field_qty)
        f_label = row.field_qty or "-"
        f_qty_font = _fit_font_for_width(draw, f_label, col_defs[5][1] - 16, start_size=24, min_size=14, bold=True)
        if f_parsed.total is not None and f_parsed.unit:
            _draw_centered_text(draw, (xs[5] + 8, y0 + 50, xs[6] - 8, y1 - 70), f_label, f_qty_font, _TEXT_DARK)
            _draw_centered_text(draw, (xs[5] + 8, y1 - 92, xs[6] - 8, y1 - 48), f"共 {f_parsed.total}{f_parsed.unit}", f_sub, _TEXT_MUTED)
        else:
            _draw_centered_text(draw, (xs[5] + 8, y0, xs[6] - 8, y1), f_label, f_qty_font, _TEXT_DARK)

        # 7. 出库单实际
        d_parsed = parse_quantity_spec(row.delivery_qty)
        d_label = row.delivery_qty or "-"
        d_qty_font = _fit_font_for_width(draw, d_label, col_defs[6][1] - 16, start_size=24, min_size=14, bold=True)
        if d_parsed.total is not None and d_parsed.unit:
            _draw_centered_text(draw, (xs[6] + 8, y0 + 50, xs[7] - 8, y1 - 70), d_label, d_qty_font, _TEXT_DARK)
            _draw_centered_text(draw, (xs[6] + 8, y1 - 92, xs[7] - 8, y1 - 48), f"共 {d_parsed.total}{d_parsed.unit}", f_sub, _TEXT_MUTED)
        else:
            _draw_centered_text(draw, (xs[6] + 8, y0, xs[7] - 8, y1), d_label, d_qty_font, _TEXT_DARK)

        # 8. 对比结果
        comp = row.comparison
        if comp.status == "MATCH":
            p_bg, p_fg = _GREEN_BG, _GREEN_FG
        elif comp.status == "DIFF":
            p_bg, p_fg = _RED_BG, _RED_FG
        else:
            p_bg, p_fg = _YELLOW_BG, _YELLOW_FG

        pill_w, pill_h = 264, 52
        px0 = (xs[7] + xs[8] - pill_w) // 2
        py0 = y0 + (88 if comp.detail_lines else 126)
        draw.rounded_rectangle([px0, py0, px0 + pill_w, py0 + pill_h], radius=12, fill=p_bg, outline=p_fg, width=2)
        if comp.status == "MATCH":
            # Draw crisp vector checkmark + centered text (avoids missing Unicode glyph in CJK bold fonts)
            f_comp_badge = _fit_font_for_width(draw, comp.primary_label, pill_w - 56, start_size=24, min_size=16)
            tb = draw.textbbox((0, 0), comp.primary_label, font=f_comp_badge)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            icon_w = 24
            gap = 10
            group_w = icon_w + gap + tw
            gx0 = px0 + (pill_w - group_w) // 2
            cy_mid = py0 + pill_h // 2
            draw.line(
                [(gx0 + 2, cy_mid + 1), (gx0 + 9, cy_mid + 8), (gx0 + 22, cy_mid - 7)],
                fill=p_fg,
                width=4,
            )
            tx = gx0 + icon_w + gap - tb[0]
            ty = py0 + (pill_h - th) // 2 - tb[1]
            draw.text((tx, ty), comp.primary_label, fill=p_fg, font=f_comp_badge)
        else:
            f_comp_badge = _fit_font_for_width(draw, comp.primary_label, pill_w - 20, start_size=24, min_size=16)
            _draw_centered_text(draw, (px0 + 6, py0, px0 + pill_w - 6, py0 + pill_h), comp.primary_label, f_comp_badge, p_fg)

        dy = py0 + pill_h + 16
        for dline in comp.detail_lines[:2]:
            _draw_centered_text(draw, (xs[7] + 10, dy, xs[8] - 10, dy + 30), dline, f_sub, _TEXT_DARK if comp.status != "DIFF" else p_fg)
            dy += 32

    canvas.save(out_path, "PNG", compress_level=6)
    return out_path


def _load_confirmed_overrides(path: Path | str | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Confirmed override file not found: {p}")
    raw = p.read_bytes()
    text = None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError(f"Unsupported encoding in {p}")

    overrides: dict[str, dict[str, str]] = {}
    if p.suffix.lower() == ".json":
        rows = json.loads(text)
    else:
        rows = list(csv.DictReader(text.splitlines()))

    def _pick(rec: dict, keys: tuple[str, ...]) -> str | None:
        low = {str(k).strip().lower(): v for k, v in rec.items() if k is not None}
        for k in keys:
            if k.lower() in low and low[k.lower()] not in (None, ""):
                return str(low[k.lower()]).strip()
        return None

    for r in rows:
        cust = _pick(r, ("customer_code", "客户货号", "临时货号", "货号"))
        if not cust:
            continue
        overrides[cust] = {
            k: v
            for k, v in {
                "formal_code": _pick(r, ("formal_code", "confirmed_product_code", "正式货号", "库存货号")),
                "field_qty": _pick(r, ("field_qty", "现场定货", "现场数量", "order_qty", "订购数量")),
                "delivery_qty": _pick(r, ("delivery_qty", "出库单实际", "出库数量", "送货单数量", "actual_qty")),
            }.items()
            if v is not None
        }
    return overrides


def _strip_inactive_suffix(code: str) -> str:
    return re.sub(r"\s*[（(]停用[)）]\s*$", "", code.strip())


def render_picking_sheet_from_search(
    search_results: dict,
    *,
    customer_name: str,
    delivery_no: str,
    output_dir: Path | str,
    db_path: Path | str,
    image_root: Path | str,
    confirmed_file: Path | str | None = None,
) -> dict[str, object]:
    """Build PickingSheetRows from search_results + optional manual overrides and render one HD PNG."""
    overrides = _load_confirmed_overrides(confirmed_file)
    resolved_img_root = Path(image_root).resolve()

    # Collect all confirmed product_codes we need to look up read-only in DB
    lookup_codes: set[str] = set()
    for it in search_results.get("items", []):
        ov = overrides.get(it["customer_code"], {})
        code = ov.get("formal_code") or it.get("confirmed_product_code")
        if code:
            raw_code = str(code).strip()
            lookup_codes.add(raw_code)
            stripped = _strip_inactive_suffix(raw_code)
            if stripped:
                lookup_codes.add(stripped)

    code_to_image_path: dict[str, Path] = {}
    if lookup_codes:
        with open_readonly_db(db_path) as conn:
            placeholders = ",".join("?" for _ in lookup_codes)
            for row in conn.execute(
                f"SELECT product_code, image_path FROM products WHERE is_deleted = 0 AND product_code IN ({placeholders})",
                tuple(sorted(lookup_codes)),
            ).fetchall():
                code_to_image_path[row["product_code"]] = (resolved_img_root / row["image_path"]).resolve()

    sheet_rows: list[PickingSheetRow] = []
    qty_diff_items: list[str] = []
    qty_check_items: list[str] = []
    unconfirmed_items: list[str] = []

    for it in search_results.get("items", []):
        cust = str(it["customer_code"])
        ov = overrides.get(cust, {})
        cands = it.get("candidates", [])
        top1 = cands[0] if cands else None

        explicit_code = ov.get("formal_code") or it.get("confirmed_product_code")
        if explicit_code:
            formal_code = str(explicit_code)
            stripped_code = _strip_inactive_suffix(formal_code)
            match_confirmed = True
            formal_img = code_to_image_path.get(formal_code) or code_to_image_path.get(stripped_code)
            is_shared = False
            shared_codes = [formal_code]
            if formal_img is None and top1 is not None and (
                formal_code in top1.get("product_codes", [])
                or stripped_code in top1.get("product_codes", [])
            ):
                formal_img = (resolved_img_root / top1["image_path"]).resolve()
        elif top1 is not None:
            shared_codes = list(top1.get("product_codes", []))
            formal_code = shared_codes[0] if shared_codes else "无匹配"
            formal_img = (resolved_img_root / top1["image_path"]).resolve()
            is_shared = bool(top1.get("is_shared_image"))
            # Never auto-confirm purely by similarity
            match_confirmed = False
            unconfirmed_items.append(cust)
        else:
            formal_code = "无匹配"
            formal_img = None
            is_shared = False
            shared_codes = []
            match_confirmed = False
            unconfirmed_items.append(cust)

        field_qty = ov.get("field_qty") or it.get("field_qty") or it.get("order_qty") or ""
        delivery_qty = ov.get("delivery_qty") or it.get("delivery_qty") or ""
        comp = compare_quantities(field_qty, delivery_qty)
        if comp.has_diff:
            if comp.status == "DIFF":
                qty_diff_items.append(cust)
            else:
                qty_check_items.append(cust)

        cust_img_raw = it.get("customer_image_path")
        cust_img = Path(cust_img_raw).resolve() if cust_img_raw else None

        sheet_rows.append(
            PickingSheetRow(
                customer_code=cust,
                customer_image_path=cust_img,
                formal_code=formal_code,
                formal_image_path=formal_img,
                match_confirmed=match_confirmed,
                is_shared_image=is_shared,
                shared_codes=shared_codes,
                field_qty=str(field_qty),
                delivery_qty=str(delivery_qty),
                comparison=comp,
            )
        )

    png_path = render_picking_sheet_png(
        sheet_rows,
        customer_name=customer_name,
        delivery_no=delivery_no,
        output_dir=output_dir,
    )
    return {
        "order_name": f"{customer_name}_{delivery_no}",
        "total_items": len(sheet_rows),
        "picking_sheet_png": str(png_path),
        "has_qty_diff": bool(qty_diff_items or qty_check_items),
        "qty_diff_items": qty_diff_items,
        "qty_check_items": qty_check_items,
        "unconfirmed_match_items": unconfirmed_items,
    }
