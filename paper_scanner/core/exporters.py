"""Faithful Document Exporters: Structured Word (.docx), Vector Reconstructed PDF (default) & Searchable PDF, TXT, CSV."""

from __future__ import annotations

import base64
import csv
import io
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import pymupdf
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas as rl_canvas

from paper_scanner.core.layout_model import (
    FigureBlock,
    ParagraphBlock,
    RuleBlock,
    StructuredPage,
    StructuredTableBlock,
)
from paper_scanner.core.ocr_engine import OCRResult, TableBlock


def _hex_to_rgb_tuple(color_hex: str) -> tuple[int, int, int]:
    h = (color_hex or "#000000").lstrip("#")
    if len(h) != 6:
        return (0, 0, 0)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return (0, 0, 0)


def _hex_to_pdf_rgb(color_hex: str) -> tuple[float, float, float]:
    r, g, b = _hex_to_rgb_tuple(color_hex)
    return (r / 255.0, g / 255.0, b / 255.0)


def _pdf_font_name(family: str, bold: bool, italic: bool) -> str:
    fam = (family or "Times New Roman").lower()
    if "courier" in fam or "mono" in fam or "consola" in fam:
        if bold and italic:
            return "cobi"
        if bold:
            return "cobo"
        if italic:
            return "coit"
        return "cour"
    if "arial" in fam or "calibri" in fam or "helv" in fam or "sans" in fam:
        if bold and italic:
            return "hebi"
        if bold:
            return "hebo"
        if italic:
            return "heit"
        return "helv"
    # Serif (Times New Roman / Georgia)
    if bold and italic:
        return "tibi"
    if bold:
        return "tibo"
    if italic:
        return "tiit"
    return "tiro"


def _encode_jpeg_bytes(bgr: np.ndarray, max_dim: int, quality: int) -> tuple[bytes, int, int]:
    h, w = bgr.shape[:2]
    scale = min(1.0, float(max_dim) / max(1, max(h, w)))
    if scale < 1.0:
        img = cv2.resize(bgr, (max(16, int(round(w * scale))), max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    else:
        img = bgr
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(quality, 15, 98))])
    if not ok:
        raise IOError("Failed to JPEG-encode page for PDF export")
    return buf.tobytes(), img.shape[1], img.shape[0]


def _recompress_png_b64_if_needed(b64_str: str, max_dim: int) -> bytes:
    raw = base64.b64decode(b64_str)
    if max_dim >= 2000:
        return raw
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        return raw
    h, w = img.shape[:2]
    scale = min(1.0, float(max_dim) / max(1, max(h, w)))
    if scale < 1.0:
        img = cv2.resize(img, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", img)
        if ok:
            return buf.tobytes()
    return raw


def _draw_vector_structured_page(doc: pymupdf.Document, sp: StructuredPage, max_img_dim: int = 2000) -> None:
    """Render a StructuredPage cleanly as crisp vector PDF (text, lines, tables, transparent figures)."""
    page = doc.new_page(width=sp.width_pt, height=sp.height_pt)

    # 1. Draw Figures first (behind text so transparent logos/stamps never occlude words)
    for blk in sp.blocks:
        if isinstance(blk, FigureBlock) and blk.image_png_b64:
            img_bytes = _recompress_png_b64_if_needed(blk.image_png_b64, max_dim=max_img_dim)
            rect = pymupdf.Rect(blk.x_pt, blk.y_pt, blk.x_pt + blk.w_pt, blk.y_pt + blk.h_pt)
            try:
                page.insert_image(rect, stream=img_bytes)
            except Exception:
                pass

    # 2. Draw Rules (letterhead single/double rules)
    for blk in sp.blocks:
        if isinstance(blk, RuleBlock):
            col = _hex_to_pdf_rgb(blk.color_hex)
            if blk.style == "double":
                page.draw_line(pymupdf.Point(blk.x1_pt, blk.y1_pt - 1.2), pymupdf.Point(blk.x2_pt, blk.y2_pt - 1.2), color=col, width=max(0.8, blk.thickness_pt))
                page.draw_line(pymupdf.Point(blk.x1_pt, blk.y1_pt + 1.4), pymupdf.Point(blk.x2_pt, blk.y2_pt + 1.4), color=col, width=max(0.5, blk.thickness_pt * 0.55))
            else:
                page.draw_line(pymupdf.Point(blk.x1_pt, blk.y1_pt), pymupdf.Point(blk.x2_pt, blk.y2_pt), color=col, width=max(0.6, blk.thickness_pt))

    # 3. Draw Tables (shading, borders, cell text & embedded signature images)
    for blk in sp.blocks:
        if isinstance(blk, StructuredTableBlock):
            for cell in blk.cells:
                rect = pymupdf.Rect(cell.x_pt, cell.y_pt, cell.x_pt + cell.w_pt, cell.y_pt + cell.h_pt)
                if cell.bg_color_hex:
                    page.draw_rect(rect, color=None, fill=_hex_to_pdf_rgb(cell.bg_color_hex))
                if blk.has_visible_borders:
                    bw = float(cell.borders.get("top", {}).get("width_pt", 0.75))
                    bcol = _hex_to_pdf_rgb(cell.borders.get("top", {}).get("color", "#000000"))
                    page.draw_rect(rect, color=bcol, width=max(0.5, bw))

                if cell.is_signature_image and cell.image_png_b64:
                    img_bytes = _recompress_png_b64_if_needed(cell.image_png_b64, max_dim=min(600, max_img_dim))
                    pad = 2.0
                    inner_r = pymupdf.Rect(rect.x0 + pad, rect.y0 + pad, max(rect.x0 + pad + 4, rect.x1 - pad), max(rect.y0 + pad + 4, rect.y1 - pad))
                    try:
                        page.insert_image(inner_r, stream=img_bytes)
                    except Exception:
                        pass
                elif cell.text.strip():
                    run = cell.runs[0] if cell.runs else None
                    fsize = run.font_size_pt if run else 10.0
                    fname = _pdf_font_name(run.font_family if run else "Times New Roman", run.bold if run else False, run.italic if run else False)
                    tcol = _hex_to_pdf_rgb(run.color_hex if run else "#000000")
                    inner_r = pymupdf.Rect(rect.x0 + 3, rect.y0 + 2, max(rect.x0 + 8, rect.x1 - 3), max(rect.y0 + 8, rect.y1 - 2))
                    align_map = {"left": 0, "center": 1, "right": 2, "justify": 3}
                    safe_txt = cell.text.encode("latin-1", "replace").decode("latin-1")
                    page.insert_textbox(inner_r, safe_txt, fontsize=max(6.0, min(fsize, 24.0)), fontname=fname, color=tcol, align=align_map.get(cell.alignment, 0))

    # 4. Draw Paragraphs & TextRuns at exact measured physical coordinates
    for blk in sp.blocks:
        if isinstance(blk, ParagraphBlock):
            for ln in blk.lines:
                for run in ln.runs:
                    if not run.text.strip():
                        continue
                    fname = _pdf_font_name(run.font_family, run.bold, run.italic)
                    fsize = max(6.0, min(48.0, run.font_size_pt))
                    col = _hex_to_pdf_rgb(run.color_hex)
                    baseline_y = run.y_pt + run.h_pt * 0.82
                    safe_txt = run.text.encode("latin-1", "replace").decode("latin-1")
                    try:
                        page.insert_text(pymupdf.Point(run.x_pt, baseline_y), safe_txt, fontsize=fsize, fontname=fname, color=col)
                    except Exception:
                        page.insert_text(pymupdf.Point(run.x_pt, baseline_y), safe_txt, fontsize=fsize, fontname="helv", color=col)
                    if run.underline:
                        uy = baseline_y + 1.5
                        page.draw_line(pymupdf.Point(run.x_pt, uy), pymupdf.Point(run.x_pt + run.w_pt, uy), color=col, width=0.6)
                    if run.strikethrough:
                        sy = run.y_pt + run.h_pt * 0.5
                        page.draw_line(pymupdf.Point(run.x_pt, sy), pymupdf.Point(run.x_pt + run.w_pt, sy), color=col, width=0.6)


def _build_pdf_bytes(
    pages_bgr: list[np.ndarray],
    ocr_results: Optional[list[Optional[OCRResult]]],
    pdf_type: str,  # "vector" | "searchable" | "image" | "text"
    max_dim: int,
    jpeg_quality: int,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    pct_start: int = 10,
    pct_end: int = 85,
) -> bytes:
    """Build a PDF in memory and return exact compressed PDF bytes."""
    def _emit_page(idx: int, total: int, label: str) -> None:
        if progress_cb is not None and total > 0:
            pct = pct_start + int(((idx + 1) / total) * max(1, pct_end - pct_start))
            progress_cb(min(pct_end, pct), f"{label} ({idx + 1}/{total})")

    if pdf_type == "vector":
        doc = pymupdf.open()
        try:
            total = max(len(pages_bgr), len(ocr_results or []))
            for idx in range(total):
                res = ocr_results[idx] if (ocr_results and idx < len(ocr_results)) else None
                if res is not None and res.structured_page is not None:
                    _draw_vector_structured_page(doc, res.structured_page, max_img_dim=max_dim)
                elif idx < len(pages_bgr):
                    # Fallback to image page sized to A4
                    bgr = pages_bgr[idx]
                    orig_h, orig_w = bgr.shape[:2]
                    jpg_bytes, _, _ = _encode_jpeg_bytes(bgr, max_dim=max_dim, quality=jpeg_quality)
                    pw = 841.89 if orig_w >= orig_h else 595.28
                    ph = pw * (orig_h / max(1.0, float(orig_w)))
                    pg = doc.new_page(width=pw, height=ph)
                    pg.insert_image(pymupdf.Rect(0, 0, pw, ph), stream=jpg_bytes)
                _emit_page(idx, total, "Building vector PDF")
            return doc.tobytes(garbage=4, deflate=True)
        finally:
            doc.close()

    if pdf_type == "text":
        buf = io.BytesIO()
        c = rl_canvas.Canvas(buf, pagesize=A4)
        pw, ph = A4
        margin = 48
        total = len(ocr_results or [])
        for idx, res in enumerate(ocr_results or []):
            if idx > 0:
                c.showPage()
            text = res.full_text if res else ""
            c.setFont("Helvetica", 11)
            y = ph - margin
            for raw_line in text.splitlines():
                words = raw_line.split(" ")
                cur = ""
                for w in words:
                    cand = (cur + " " + w).strip() if cur else w
                    if c.stringWidth(cand, "Helvetica", 11) <= (pw - 2 * margin):
                        cur = cand
                    else:
                        if y < margin:
                            c.showPage()
                            c.setFont("Helvetica", 11)
                            y = ph - margin
                        c.drawString(margin, y, cur)
                        y -= 15
                        cur = w
                if y < margin:
                    c.showPage()
                    c.setFont("Helvetica", 11)
                    y = ph - margin
                c.drawString(margin, y, cur)
                y -= 15
            _emit_page(idx, total, "Building text PDF")
        c.save()
        return buf.getvalue()

    # Searchable scan or Image PDF via PyMuPDF
    doc = pymupdf.open()
    try:
        total = len(pages_bgr)
        for idx, bgr in enumerate(pages_bgr):
            orig_h, orig_w = bgr.shape[:2]
            jpg_bytes, _, _ = _encode_jpeg_bytes(bgr, max_dim=max_dim, quality=jpeg_quality)
            res = ocr_results[idx] if (ocr_results and idx < len(ocr_results)) else None

            if res is not None and res.structured_page is not None:
                page_w = res.structured_page.width_pt
                page_h = res.structured_page.height_pt
            elif orig_w >= orig_h:
                page_w = 841.89
                page_h = page_w * (orig_h / max(1.0, float(orig_w)))
            else:
                page_w = 595.28
                page_h = page_w * (orig_h / max(1.0, float(orig_w)))

            page = doc.new_page(width=page_w, height=page_h)
            rect = pymupdf.Rect(0, 0, page_w, page_h)
            page.insert_image(rect, stream=jpg_bytes)

            if pdf_type == "image" or pdf_type == "searchable":
                res_opt = ocr_results[idx] if (ocr_results and idx < len(ocr_results)) else None
            if (
                pdf_type == "searchable"
                and res_opt is not None
            ):
                res = ocr_results[idx]
                assert res is not None
                sx = page_w / max(1.0, float(orig_w))
                sy = page_h / max(1.0, float(orig_h))
                for ln in res.lines:
                    if not ln.text.strip():
                        continue
                    lx, ly, lw, lh = ln.bbox
                    fontsize = max(5.0, min(48.0, lh * sy * 0.85))
                    pt = pymupdf.Point(lx * sx, (ly + lh * 0.85) * sy)
                    try:
                        page.insert_text(pt, ln.text, fontsize=fontsize, fontname="helv", render_mode=3)
                    except Exception:
                        safe = ln.text.encode("latin-1", "ignore").decode("latin-1")
                        if safe.strip():
                            page.insert_text(pt, safe, fontsize=fontsize, fontname="helv", render_mode=3)
            _emit_page(idx, total, "Building PDF page")

        return doc.tobytes(garbage=4, deflate=True)
    finally:
        doc.close()


def export_to_pdf(
    output_path: str | Path,
    pages_bgr: list[np.ndarray],
    ocr_results: Optional[list[Optional[OCRResult]]] = None,
    pdf_type: str = "vector",  # "vector" (default) | "searchable" | "image" | "text"
    quality_preset: str = "maximum",  # "maximum" | "small"
    max_size_bytes: Optional[int] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict[str, Any]:
    """Export pages to PDF (Vector Reconstructed default, Searchable Scan, Image, or Text) with optional target max size cap."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(5, "Preparing PDF export...")

    if quality_preset == "small":
        base_dim, base_q = 1400, 68
    else:
        base_dim, base_q = 2400, 92

    if pdf_type == "text" or (not pages_bgr and not ocr_results):
        pdf_bytes = _build_pdf_bytes(pages_bgr, ocr_results, "text", base_dim, base_q, progress_cb=progress_cb, pct_start=10, pct_end=92)
        out.write_bytes(pdf_bytes)
        if progress_cb:
            progress_cb(100, "PDF exported")
        return {"path": str(out), "bytes": len(pdf_bytes), "preset": quality_preset, "capped": False, "used_dim": 0, "used_quality": 100}

    pdf_bytes = _build_pdf_bytes(
        pages_bgr, ocr_results, pdf_type, base_dim, base_q,
        progress_cb=progress_cb, pct_start=10, pct_end=68 if max_size_bytes else 92,
    )
    used_dim, used_q = base_dim, base_q
    capped = False

    if max_size_bytes is not None and max_size_bytes > 8_192 and len(pdf_bytes) > max_size_bytes:
        capped = True
        if progress_cb:
            progress_cb(72, "Optimizing PDF file size...")
        dim_tiers = [d for d in (base_dim, 1800, 1450, 1150, 900, 720, 560, 420) if d <= base_dim]
        best_bytes: Optional[bytes] = None
        best_cfg = (dim_tiers[-1], 22)

        for t_idx, dim in enumerate(dim_tiers):
            if progress_cb:
                progress_cb(72 + int((t_idx / max(1, len(dim_tiers))) * 20), f"Fitting size limit (tier {dim}px)...")
            low_q, high_q = 25, base_q
            probe_low = _build_pdf_bytes(pages_bgr, ocr_results, pdf_type, dim, low_q)
            if len(probe_low) > max_size_bytes:
                best_bytes = probe_low
                best_cfg = (dim, low_q)
                continue

            best_bytes = probe_low
            best_cfg = (dim, low_q)
            lo, hi = low_q + 1, high_q
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = _build_pdf_bytes(pages_bgr, ocr_results, pdf_type, dim, mid)
                if len(cand) <= max_size_bytes:
                    best_bytes = cand
                    best_cfg = (dim, mid)
                    lo = mid + 1
                else:
                    hi = mid - 1
            break

        if best_bytes is not None:
            pdf_bytes = best_bytes
            used_dim, used_q = best_cfg

    out.write_bytes(pdf_bytes)
    if progress_cb:
        progress_cb(100, "PDF exported")
    return {
        "path": str(out),
        "bytes": len(pdf_bytes),
        "preset": quality_preset,
        "capped": capped,
        "target_bytes": max_size_bytes,
        "within_target": (max_size_bytes is None) or (len(pdf_bytes) <= max_size_bytes),
        "used_dim": used_dim,
        "used_quality": used_q,
    }


def _set_cell_borders_xml(cell, borders: dict[str, dict[str, Any]], visible: bool) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side in ("top", "left", "bottom", "right"):
        b = borders.get(side, {})
        el = OxmlElement(f"w:{side}")
        if not visible or b.get("style") == "none" or float(b.get("width_pt", 0.75)) <= 0:
            el.set(qn("w:val"), "nil")
        else:
            el.set(qn("w:val"), "double" if b.get("style") == "double" else "single")
            # Word w:sz is in eighths of a point
            el.set(qn("w:sz"), str(max(4, int(round(float(b.get("width_pt", 0.75)) * 8)))))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), (b.get("color", "#000000") or "#000000").lstrip("#"))
        tcBorders.append(el)
    tcPr.append(tcBorders)


def _set_cell_shading_xml(cell, bg_hex: str) -> None:
    if not bg_hex:
        return
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), bg_hex.lstrip("#"))
    tcPr.append(shd)


def _add_paragraph_bottom_rule(doc: Document, rule: RuleBlock) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(2)
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "double" if rule.style == "double" else "single")
    bottom.set(qn("w:sz"), str(max(6, int(round(rule.thickness_pt * 8)))))
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), rule.color_hex.lstrip("#"))
    pBdr.append(bottom)
    pPr.append(pBdr)


def _estimate_word_flow_height_pt(
    sp: StructuredPage,
    space_scale: float = 1.0,
    line_cap: float = 2.5,
    fig_scale: float = 1.0,
    font_delta_pt: float = 0.0,
) -> float:
    """Estimate vertical height of a StructuredPage when flowed sequentially into Word."""
    printable_w = max(120.0, sp.width_pt - sp.margin_left_pt - sp.margin_right_pt)
    total_h = 0.0
    for blk in sp.blocks:
        if isinstance(blk, FigureBlock) and blk.image_png_b64:
            fw = max(24.0, min(printable_w, blk.w_pt * fig_scale))
            fh = blk.h_pt * (fw / max(1.0, blk.w_pt))
            total_h += fh + 4.0 * space_scale
        elif isinstance(blk, RuleBlock):
            total_h += 6.0
        elif isinstance(blk, ParagraphBlock):
            if blk.is_header or blk.is_footer:
                continue
            sb = blk.space_before_pt * space_scale
            sa = blk.space_after_pt * space_scale
            ls = min(line_cap, max(1.0, blk.line_spacing_mult))
            line_h_sum = 0.0
            for ln in blk.lines:
                fs = max(7.5, (ln.runs[0].font_size_pt if ln.runs else 11.0) - font_delta_pt)
                # Account for line wrapping if line is wider than printable_w
                wraps = max(1, int(np.ceil(max(1.0, ln.w_pt) / printable_w)))
                line_h_sum += wraps * fs * 1.18 * ls
            total_h += sb + sa + line_h_sum
        elif isinstance(blk, StructuredTableBlock):
            total_h += max(18.0, blk.h_pt) + 4.0 * space_scale
    return total_h


def _write_structured_page_to_word(doc: Document, sp: StructuredPage, is_first_page: bool) -> None:
    """Render a full StructuredPage into python-docx preserving margins, fonts, alignment, spacing, tables, rules & figures.
    Enforces 1 source page -> 1 Word page (max 2 pages if genuinely overflowing) via progressive budget calibration (F3-4)."""
    if is_first_page:
        sec = doc.sections[0]
    else:
        sec = doc.add_section()
    sec.page_width = Pt(sp.width_pt)
    sec.page_height = Pt(sp.height_pt)
    sec.top_margin = Pt(sp.margin_top_pt)
    sec.bottom_margin = Pt(sp.margin_bottom_pt)
    sec.left_margin = Pt(sp.margin_left_pt)
    sec.right_margin = Pt(sp.margin_right_pt)

    printable_h = max(180.0, sp.height_pt - sp.margin_top_pt - sp.margin_bottom_pt - 8.0)

    # Progressive vertical-fit calibration (F3-4):
    # Pass 0: natural | Pass 1: tighten spacing | Pass 2: scale figures | Pass 3: gentle font reduction (<= 1.5 pt)
    space_scale, line_cap, fig_scale, font_delta = 1.0, 2.5, 1.0, 0.0
    if _estimate_word_flow_height_pt(sp, space_scale, line_cap, fig_scale, font_delta) > printable_h:
        space_scale, line_cap = 0.30, 1.12
    if _estimate_word_flow_height_pt(sp, space_scale, line_cap, fig_scale, font_delta) > printable_h:
        fig_scale = 0.68
    if _estimate_word_flow_height_pt(sp, space_scale, line_cap, fig_scale, font_delta) > printable_h:
        font_delta = 1.5

    align_map = {
        "left": WD_ALIGN_PARAGRAPH.LEFT,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
        "right": WD_ALIGN_PARAGRAPH.RIGHT,
        "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
    }

    for blk in sp.blocks:
        if isinstance(blk, FigureBlock) and blk.image_png_b64:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            # Align figure according to horizontal center
            fig_mid = blk.x_pt + blk.w_pt * 0.5
            if abs(fig_mid - sp.width_pt * 0.5) < 40.0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif fig_mid > sp.width_pt * 0.62:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            raw = base64.b64decode(blk.image_png_b64)
            run = p.add_run()
            target_w = max(24.0, min(sp.width_pt - sp.margin_left_pt - sp.margin_right_pt, blk.w_pt * fig_scale))
            run.add_picture(io.BytesIO(raw), width=Pt(target_w))

        elif isinstance(blk, RuleBlock):
            _add_paragraph_bottom_rule(doc, blk)

        elif isinstance(blk, ParagraphBlock):
            if blk.is_header:
                p = sec.header.paragraphs[0] if sec.header.paragraphs else sec.header.add_paragraph()
            elif blk.is_footer:
                p = sec.footer.paragraphs[0] if sec.footer.paragraphs else sec.footer.add_paragraph()
            else:
                p = doc.add_paragraph()

            p.alignment = align_map.get(blk.alignment, WD_ALIGN_PARAGRAPH.LEFT)
            pf = p.paragraph_format
            pf.keep_together = True
            if blk.left_indent_pt > 0:
                pf.left_indent = Pt(blk.left_indent_pt)
            if abs(blk.first_line_indent_pt) >= 4.0:
                pf.first_line_indent = Pt(blk.first_line_indent_pt)
            pf.space_before = Pt(max(0.0, round(blk.space_before_pt * space_scale, 1)))
            pf.space_after = Pt(max(0.0, round(blk.space_after_pt * space_scale, 1)))
            pf.line_spacing = max(1.0, min(line_cap, blk.line_spacing_mult))

            # Add custom tab stops when lines contain tab-separated columns (e.g., "Nomor : 123")
            all_tabs = sorted({ts for ln in blk.lines for ts in ln.tab_stops_pt})
            for ts in all_tabs:
                rel_ts = max(12.0, ts - sp.margin_left_pt)
                pf.tab_stops.add_tab_stop(Pt(rel_ts))

            for l_idx, ln in enumerate(blk.lines):
                if l_idx > 0:
                    p.add_run("\n")
                for r_idx, r in enumerate(ln.runs):
                    if r_idx > 0:
                        p.add_run("\t" if r.tab_before else " ")
                    wrun = p.add_run(r.text)
                    wrun.font.name = r.font_family or "Times New Roman"
                    adj_size = max(7.5, min(48.0, r.font_size_pt - font_delta))
                    wrun.font.size = Pt(adj_size)
                    wrun.bold = bool(r.bold)
                    wrun.italic = bool(r.italic)
                    wrun.underline = bool(r.underline)
                    wrun.font.strike = bool(r.strikethrough)
                    rr, gg, bb = _hex_to_rgb_tuple(r.color_hex)
                    wrun.font.color.rgb = RGBColor(rr, gg, bb)

        elif isinstance(blk, StructuredTableBlock) and blk.num_rows > 0 and blk.num_cols > 0:
            wtbl = doc.add_table(rows=blk.num_rows, cols=blk.num_cols)
            wtbl.autofit = False

            # Set column widths
            for c_i, cw_pt in enumerate(blk.col_widths_pt):
                if c_i < blk.num_cols:
                    for r_i in range(blk.num_rows):
                        wtbl.cell(r_i, c_i).width = Pt(max(18.0, cw_pt))

            # Set row heights
            for r_i, rh_pt in enumerate(blk.row_heights_pt):
                if r_i < blk.num_rows:
                    wtbl.rows[r_i].height = Pt(max(14.0, rh_pt))

            # Populate cells + merge rowspan/colspan + borders + shading + signature images
            for cell in blk.cells:
                if cell.row >= blk.num_rows or cell.col >= blk.num_cols:
                    continue
                end_r = min(blk.num_rows - 1, cell.row + max(1, cell.rowspan) - 1)
                end_c = min(blk.num_cols - 1, cell.col + max(1, cell.colspan) - 1)
                wcell = wtbl.cell(cell.row, cell.col)
                if end_r > cell.row or end_c > cell.col:
                    wcell = wcell.merge(wtbl.cell(end_r, end_c))

                _set_cell_borders_xml(wcell, cell.borders, blk.has_visible_borders)
                _set_cell_shading_xml(wcell, cell.bg_color_hex)

                cp = wcell.paragraphs[0]
                cp.alignment = align_map.get(cell.alignment, WD_ALIGN_PARAGRAPH.LEFT)
                cp.paragraph_format.space_before = Pt(1)
                cp.paragraph_format.space_after = Pt(1)

                if cell.is_signature_image and cell.image_png_b64:
                    raw = base64.b64decode(cell.image_png_b64)
                    cp.add_run().add_picture(io.BytesIO(raw), width=Pt(max(20.0, cell.w_pt - 8.0)))
                elif cell.runs:
                    for r in cell.runs:
                        wrun = cp.add_run(r.text)
                        wrun.font.name = r.font_family or "Times New Roman"
                        wrun.font.size = Pt(max(6.0, min(36.0, r.font_size_pt)))
                        wrun.bold = bool(r.bold)
                        wrun.italic = bool(r.italic)
                        wrun.underline = bool(r.underline)
                        rr, gg, bb = _hex_to_rgb_tuple(r.color_hex)
                        wrun.font.color.rgb = RGBColor(rr, gg, bb)
                else:
                    cp.text = cell.text


def export_to_word(
    output_path: str | Path,
    pages_bgr: list[np.ndarray],
    ocr_results: Optional[list[Optional[OCRResult]]] = None,
    mode: str = "text",  # "text" (faithful structured Word!) | "images" | "combined"
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict[str, Any]:
    """Export document to Word (.docx): faithfully reconstructs margins, fonts, alignment, spacing, tables, rules & figures."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(5, "Preparing Word document...")
    doc = Document()

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(11)

    total_pages = max(len(pages_bgr), len(ocr_results or []))
    for idx in range(total_pages):
        if progress_cb and total_pages > 0:
            pct = 10 + int((idx / total_pages) * 80)
            progress_cb(pct, f"Writing Word page {idx + 1}/{total_pages}...")
        bgr = pages_bgr[idx] if idx < len(pages_bgr) else None
        res = ocr_results[idx] if (ocr_results and idx < len(ocr_results)) else None

        if mode == "text" and res is not None and res.structured_page is not None:
            _write_structured_page_to_word(doc, res.structured_page, is_first_page=(idx == 0))
            continue

        if idx > 0:
            doc.add_page_break()
        if idx == 0:
            for sec in doc.sections:
                sec.top_margin = Inches(0.75)
                sec.bottom_margin = Inches(0.75)
                sec.left_margin = Inches(0.75)
                sec.right_margin = Inches(0.75)

        if mode in ("images", "combined") and bgr is not None:
            jpg_bytes, img_w_px, img_h_px = _encode_jpeg_bytes(bgr, max_dim=2000, quality=90)
            sec = doc.sections[-1]
            # Fit inside printable area so 1 image page NEVER overflows onto a 2nd Word page
            avail_w_in = max(2.0, (sec.page_width.inches if sec.page_width else 8.27) - 1.5)
            avail_h_in = max(2.0, (sec.page_height.inches if sec.page_height else 11.69) - 1.65)
            aspect = img_h_px / max(1.0, float(img_w_px))
            pic_w = avail_w_in
            if pic_w * aspect > avail_h_in:
                pic_w = avail_h_in / max(0.05, aspect)
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(0)
            p_img.paragraph_format.space_after = Pt(0)
            p_img.add_run().add_picture(io.BytesIO(jpg_bytes), width=Inches(pic_w))

        if mode in ("text", "combined") and res is not None:
            if res.structured_page is not None:
                _write_structured_page_to_word(doc, res.structured_page, is_first_page=False)
            else:
                if res.full_text.strip():
                    for para in res.full_text.split("\n\n"):
                        p = doc.add_paragraph(para.strip())
                        p.paragraph_format.space_after = Pt(6)
                for tbl_block in res.tables:
                    if not tbl_block.rows:
                        continue
                    n_cols = max(len(r) for r in tbl_block.rows)
                    if n_cols < 2:
                        continue
                    w_tbl = doc.add_table(rows=len(tbl_block.rows), cols=n_cols)
                    w_tbl.style = "Table Grid"
                    for r_i, row in enumerate(tbl_block.rows):
                        for c_i, val in enumerate(row):
                            w_tbl.cell(r_i, c_i).text = val
                    doc.add_paragraph("")

    if progress_cb:
        progress_cb(94, "Saving .docx file...")
    doc.save(str(out))
    if progress_cb:
        progress_cb(100, "Word exported")
    return {"path": str(out), "bytes": out.stat().st_size, "mode": mode}


def export_to_txt(output_path: str | Path, text: str) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def export_to_image(output_path: str | Path, img_bgr: np.ndarray, quality: int = 95) -> dict[str, Any]:
    """Export a single Scan Picture page directly as PNG or JPG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(quality, 30, 100))])
    else:
        ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise IOError(f"Failed to encode image: {out}")
    data = buf.tobytes()
    out.write_bytes(data)
    return {"path": str(out), "bytes": len(data)}


def export_tables_csv(output_path: str | Path, tables: list[TableBlock]) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        for idx, tbl in enumerate(tables):
            if idx > 0:
                writer.writerow([])
            for row in tbl.rows:
                writer.writerow(row)
    return out
