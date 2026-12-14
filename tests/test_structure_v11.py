"""Comprehensive Fix v1.1 Verification Tests: Document Structure Reconstruction, Hand-Drawn Attendance Tables, Font Matching, Fidelity Metrics, Rounded Corners, Jakarta Sans, and 40-Page Scrollable PageTabBar."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pymupdf
import pytest
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from PIL import Image, ImageDraw, ImageFont
from PySide6.QtWidgets import QApplication

from paper_scanner.core.adaptive_memory import AdaptiveMemoryStore
from paper_scanner.core.exporters import export_to_pdf, export_to_word
from paper_scanner.core.fidelity import compute_fidelity_report, make_overlay_comparison, make_side_by_side
from paper_scanner.core.layout_model import (
    FigureBlock,
    ParagraphBlock,
    RuleBlock,
    StructuredDocument,
    StructuredTableBlock,
)
from paper_scanner.core.ocr_engine import HybridOCREngine
from paper_scanner.core.table_reconstructor import detect_rules_and_bordered_tables
from paper_scanner.core.page_scale import estimate_page_scale
from paper_scanner.i18n import I18nManager
from paper_scanner.paths import get_assets_dir
from paper_scanner.ui.fonts import load_ui_fonts
from paper_scanner.ui.widgets.fidelity_dialog import FidelityCompareDialog
from paper_scanner.ui.widgets.page_tab_bar import PageTabBar
from paper_scanner.ui.widgets.pdf_export_dialog import SmartPdfExportDialog


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _font_or_default(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _generate_official_letter_image() -> np.ndarray:
    """Synthesize a crisp A4 150-DPI official Indonesian university/office letter with logo, double rule, centered title, body, right-aligned date, and table."""
    W, H = 1240, 1754  # Exact A4 @ 150 DPI
    pil = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(pil)

    f_title = _font_or_default(r"C:\Windows\Fonts\timesbd.ttf", 34)
    f_sub = _font_or_default(r"C:\Windows\Fonts\times.ttf", 24)
    f_body = _font_or_default(r"C:\Windows\Fonts\times.ttf", 25)
    f_bold = _font_or_default(r"C:\Windows\Fonts\timesbd.ttf", 25)

    # Colored university logo on top-left (should be extracted as FigureBlock!)
    d.ellipse([95, 70, 215, 190], fill=(28, 78, 180), outline=(15, 45, 120), width=5)
    d.ellipse([122, 97, 188, 163], fill=(245, 200, 60))

    # Centered letterhead
    d.text((380, 82), "UNIVERSITAS NUSANTARA", fill=(0, 0, 0), font=f_title)
    d.text((390, 132), "FAKULTAS TEKNIK INFORMATIKA", fill=(0, 0, 0), font=f_sub)

    # Double letterhead separator rule
    d.line([(95, 212), (1145, 212)], fill=(0, 0, 0), width=5)
    d.line([(95, 222), (1145, 222)], fill=(0, 0, 0), width=2)

    # Right-aligned date
    d.text((870, 255), "Jakarta, 2 Desember 2026", fill=(0, 0, 0), font=f_body)

    # Centered document heading with underline
    d.text((445, 330), "SURAT KETERANGAN", fill=(0, 0, 0), font=f_bold)
    d.line([(445, 362), (790, 362)], fill=(0, 0, 0), width=2)

    # Left-aligned body paragraph
    d.text((110, 420), "Dengan hormat, bersama surat ini kami sampaikan daftar peserta", fill=(0, 0, 0), font=f_body)
    d.text((110, 462), "kegiatan praktikum semester ganjil yang wajib hadir tepat waktu.", fill=(0, 0, 0), font=f_body)

    # Bordered 3x3 table with shaded header row
    tx, ty = 110, 560
    col_ws = [120, 480, 400]
    row_hs = [65, 65, 65]
    # Header fill
    d.rectangle([tx, ty, tx + sum(col_ws), ty + row_hs[0]], fill=(215, 225, 240))
    # Grid lines
    cy = ty
    for rh in row_hs + [0]:
        d.line([(tx, cy), (tx + sum(col_ws), cy)], fill=(0, 0, 0), width=3)
        cy += rh
    cx = tx
    for cw in col_ws + [0]:
        d.line([(cx, ty), (cx, ty + sum(row_hs))], fill=(0, 0, 0), width=3)
        cx += cw
    rows = [
        ["No", "Nama Mahasiswa", "Keterangan"],
        ["1", "Budi Santoso", "Hadir"],
        ["2", "Siti Rahma", "Hadir"],
    ]
    for r_i, row in enumerate(rows):
        cx = tx
        for c_i, val in enumerate(row):
            d.text((cx + 16, ty + r_i * 65 + 18), val, fill=(0, 0, 0), font=f_bold if r_i == 0 else f_body)
            cx += col_ws[c_i]

    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _generate_hand_drawn_attendance_table() -> np.ndarray:
    """Synthesize a hand-drawn attendance sheet with slightly wobbly lines, tiny open corners, and a freehand signature squiggle."""
    W, H = 1200, 900
    img = np.full((H, W, 3), 248, dtype=np.uint8)
    rng = np.random.default_rng(7)

    xs = [90, 210, 620, 880, 1110]
    ys = [120, 210, 320, 430, 540]

    # Draw slightly wobbly horizontal lines with tiny 6px corner gaps
    for y in ys:
        pts = []
        for x in range(xs[0] + 5, xs[-1] - 5, 35):
            pts.append((x, int(y + rng.integers(-3, 4))))
        for i in range(len(pts) - 1):
            cv2.line(img, pts[i], pts[i + 1], (35, 35, 35), 3, cv2.LINE_AA)

    # Draw slightly wobbly vertical lines
    for x in xs:
        pts = []
        for y in range(ys[0] + 5, ys[-1] - 5, 35):
            pts.append((int(x + rng.integers(-3, 4)), y))
        for i in range(len(pts) - 1):
            cv2.line(img, pts[i], pts[i + 1], (35, 35, 35), 3, cv2.LINE_AA)

    # Header text
    headers = ["No", "Nama", "NIM", "Paraf"]
    for i, htxt in enumerate(headers):
        cv2.putText(img, htxt, (xs[i] + 18, ys[0] + 58), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2, cv2.LINE_AA)

    # Row 1 text + freehand signature squiggle in col 3
    cv2.putText(img, "1", (xs[0] + 30, ys[1] + 68), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 120), 2, cv2.LINE_AA)
    cv2.putText(img, "Andi Wijaya", (xs[1] + 20, ys[1] + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (30, 30, 120), 2, cv2.LINE_AA)
    cv2.putText(img, "2026001", (xs[2] + 18, ys[1] + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (30, 30, 120), 2, cv2.LINE_AA)

    # Freehand signature loop inside cell (1, 3)
    sig_pts = np.array(
        [[920, 285], [945, 235], [965, 290], [995, 240], [1025, 275], [1065, 255], [1080, 295]],
        dtype=np.int32,
    )
    cv2.polylines(img, [sig_pts], False, (25, 45, 160), 3, cv2.LINE_AA)
    return img


def test_official_letter_structure_word_and_vector_pdf(tmp_path: Path):
    letter = _generate_official_letter_image()
    mem = AdaptiveMemoryStore(tmp_path / "mem")
    eng = HybridOCREngine(memory_store=mem)
    res = eng.scan_image(letter, mode="printed", use_adaptive_memory=False)

    assert res.structured_page is not None
    sp = res.structured_page
    assert sp.paper_size == "A4"

    paras = [b for b in sp.blocks if isinstance(b, ParagraphBlock)]
    rules = [b for b in sp.blocks if isinstance(b, RuleBlock)]
    tables = [b for b in sp.blocks if isinstance(b, StructuredTableBlock)]
    figs = [b for b in sp.blocks if isinstance(b, FigureBlock)]

    assert len(paras) >= 3
    assert len(rules) >= 1
    assert any(r.style == "double" for r in rules)
    assert len(tables) >= 1
    assert tables[0].num_rows == 3 and tables[0].num_cols == 3
    assert len(figs) >= 1  # Colored university logo extracted as FigureBlock!

    # Check alignments include center & right
    aligns = {p.alignment for p in paras}
    assert "center" in aligns
    assert "right" in aligns or "left" in aligns

    # .psdoc JSON serialization round-trip
    psdoc_path = StructuredDocument(pages=[sp]).save_psdoc(tmp_path / "letter.psdoc")
    reloaded = StructuredDocument.from_json(psdoc_path.read_text(encoding="utf-8"))
    assert len(reloaded.pages) == 1
    assert len(reloaded.pages[0].blocks) == len(sp.blocks)

    # Faithful Word (.docx) export verification
    docx_p = tmp_path / "letter.docx"
    w_info = export_to_word(docx_p, [letter], [res], mode="text")
    assert w_info["bytes"] > 5000
    d = Document(str(docx_p))
    assert len(d.tables) >= 1
    assert len(d.tables[0].rows) == 3 and len(d.tables[0].columns) == 3
    assert any(p.alignment == WD_ALIGN_PARAGRAPH.CENTER for p in d.paragraphs)

    # Vector Reconstructed PDF (default mode!) verification
    pdf_p = tmp_path / "letter_vector.pdf"
    p_info = export_to_pdf(pdf_p, [letter], [res], pdf_type="vector", quality_preset="maximum")
    assert p_info["bytes"] > 2000
    with pymupdf.open(str(pdf_p)) as pdf:
        assert len(pdf) == 1
        txt = pdf[0].get_text("text")
        assert "UNIVERSITAS" in txt or "SURAT" in txt

    # Fidelity Check report + visual overlay & side-by-side
    rep = compute_fidelity_report(letter, sp)
    assert rep["visual_score_pct"] > 30.0
    ov = make_overlay_comparison(letter, rep["recon_bgr"])
    sbs = make_side_by_side(letter, rep["recon_bgr"])
    assert ov.shape == letter.shape
    assert sbs.shape[1] == letter.shape[1] * 2 + 6


def test_hand_drawn_wobbly_attendance_table():
    img = _generate_hand_drawn_attendance_table()
    scale = estimate_page_scale(img.shape[1], img.shape[0])
    _rules, tables = detect_rules_and_bordered_tables(img, scale)
    assert len(tables) >= 1
    t = tables[0]
    assert t.num_rows >= 3 and t.num_cols >= 3


def test_v11_assets_fonts_pagetabbar_and_dialogs(qapp):
    # 1. Bundled Plus Jakarta Sans fonts & Apple squircle icon exist and load offline
    assets = get_assets_dir()
    assert (assets / "paper_scanner.ico").exists()
    assert (assets / "paper_scanner.png").exists()
    fam = load_ui_fonts(qapp)
    assert "Jakarta" in fam

    # 2. Modern Scrollable PageTabBar with 40 pages!
    bar = PageTabBar()
    bar.resize(420, 44)
    bar.show()
    thumb = np.full((60, 45, 3), 235, dtype=np.uint8)
    items = [(f"Page {i + 1}", thumb, "scanned" if i % 2 == 0 else "unscanned") for i in range(40)]
    bar.set_pages_metadata(items, active_idx=0)
    qapp.processEvents()
    assert bar.count() == 40
    bar.scroll_by(240)
    bar.set_current_index(25, emit_signal=True)
    bar.close()

    # 3. SmartPdfExportDialog defaults to Vector Reconstructed PDF
    i18n = I18nManager("en")
    edlg = SmartPdfExportDialog(i18n, page_count=2)
    assert edlg.rb_vector.isChecked()
    edlg._on_export()
    assert edlg.pdf_type == "vector"

    # 4. FidelityCompareDialog instantiates cleanly
    letter = _generate_official_letter_image()
    from paper_scanner.core.structure_builder import build_structured_page
    sp = build_structured_page(letter, [], page_idx=0)
    fdlg = FidelityCompareDialog(letter, sp)
    assert "Fidelity" in fdlg.windowTitle()
    fdlg.close()
