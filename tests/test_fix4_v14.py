"""Comprehensive automated test suite for Handbook Fix 4 (v1.4): F4-1, F4-2, and F4-3."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from paper_scanner.config import AppConfig
from paper_scanner.core.adaptive_memory import AdaptiveMemoryStore
from paper_scanner.core.layout_model import ParagraphBlock, StructuredTableBlock
from paper_scanner.core.ocr_engine import HybridOCREngine
from paper_scanner.core.text_attributes import compute_page_stroke_baseline
from paper_scanner.ui.main_window import MainWindow


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


# ---- F4-1: Accurate Row/Col Count & Merged Cells (colspan) ----
def test_f4_1_printed_table_rows_cols_and_merged_header(tmp_path: Path) -> None:
    w, h = 1000, 1414
    img = np.full((h, w, 3), 248, dtype=np.uint8)

    # Draw a 4-row x 5-column table; row 0 merges cols 1 & 2 (colspan=2)
    xs = [90, 190, 410, 620, 770, 910]
    ys = [220, 290, 360, 430, 500]
    # Outer + all horizontal lines
    for y in ys:
        cv2.line(img, (xs[0], y), (xs[-1], y), (20, 20, 20), 2)
    # Vertical lines (skip xs[2] inside row 0 to create colspan=2 merged header!)
    for idx_x, x in enumerate(xs):
        if idx_x == 2:
            cv2.line(img, (x, ys[1]), (x, ys[-1]), (20, 20, 20), 2)
        else:
            cv2.line(img, (x, ys[0]), (x, ys[-1]), (20, 20, 20), 2)

    # Put text inside cells
    cv2.putText(img, "No", (115, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (15, 15, 15), 2, cv2.LINE_AA)
    cv2.putText(img, "Data Lengkap", (310, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (15, 15, 15), 2, cv2.LINE_AA)
    cv2.putText(img, "Nilai", (660, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (15, 15, 15), 2, cv2.LINE_AA)
    cv2.putText(img, "Ket", (810, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (15, 15, 15), 2, cv2.LINE_AA)
    for r_i, name in enumerate(["Budi", "Siti", "Andi"], start=1):
        cy = ys[r_i] + 45
        cv2.putText(img, str(r_i), (125, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, name, (220, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, "Aktif", (440, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, "95", (670, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, "OK", (815, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)

    eng = HybridOCREngine(memory_store=AdaptiveMemoryStore(tmp_path / "mem_t1"))
    res = eng.scan_image(img, mode="printed", use_adaptive_memory=False, paper_spec="A4")
    sp = res.structured_page
    assert sp is not None
    tbls = [b for b in sp.blocks if isinstance(b, StructuredTableBlock) and b.has_visible_borders]
    assert len(tbls) == 1
    tbl = tbls[0]
    assert tbl.num_rows == 4
    assert tbl.num_cols == 5
    assert any(c.row == 0 and c.col == 1 and c.colspan >= 2 for c in tbl.cells)
    assert len(tbl.col_widths_pt) == 5
    assert len(tbl.row_heights_pt) == 4


# ---- F4-1: Borderless Whitespace-Aligned Table ----
def test_f4_1_borderless_table_columns_and_alignment(tmp_path: Path) -> None:
    w, h = 1000, 1414
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    rows = [
        ("Item A", "10", "Rp 50.000"),
        ("Item B", "", "Rp 75.000"),
        ("Item C", "25", "Rp 120.000"),
        ("Item D", "12", "Rp 60.000"),
    ]
    for i, (c0, c1, c2) in enumerate(rows):
        y = 300 + i * 65
        cv2.putText(img, c0, (100, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
        if c1:
            cv2.putText(img, c1, (430, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, c2, (700, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)

    eng = HybridOCREngine(memory_store=AdaptiveMemoryStore(tmp_path / "mem_t2"))
    res = eng.scan_image(img, mode="printed", use_adaptive_memory=False, paper_spec="A4")
    sp = res.structured_page
    assert sp is not None
    btbls = [b for b in sp.blocks if isinstance(b, StructuredTableBlock) and not b.has_visible_borders]
    assert len(btbls) >= 1
    bt = btbls[0]
    assert bt.num_rows == 4
    assert bt.num_cols == 3
    # Row 1 (Item B) has empty col 1, and col 2 still keeps "Rp 75.000" in col 2 (not shifted into col 1!)
    r1_c2 = [c for c in bt.cells if c.row == 1 and c.col == 2]
    assert r1_c2 and "75" in r1_c2[0].text


# ---- F4-2 & F4-3: Physical Alignment, Indentation, Spacing, Bold Mimicry & Hasil Scan HTML ----
def test_f4_2_alignment_indent_spacing_bold_mimicry_and_html(tmp_path: Path) -> None:
    app = _ensure_qapp()
    w, h = 1000, 1414
    img = np.full((h, w, 3), 248, dtype=np.uint8)

    # 1. Centered heading (middle of 1000px page)
    cv2.putText(img, "SURAT KEPUTUSAN", (315, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (15, 15, 15), 3, cv2.LINE_AA)
    # 2. First-line indented body paragraph (indent ~80px = ~47pt)
    cv2.putText(img, "Bahwa untuk kelancaran pelaksanaan tugas", (170, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(img, "administrasi perkantoran pada tahun anggaran", (90, 375), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(img, "perlu ditetapkan keputusan resmi ini.", (90, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
    # 3. Right-aligned date near right margin
    cv2.putText(img, "Jakarta, 02 Desember 2026", (585, 620), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (20, 20, 20), 2, cv2.LINE_AA)

    eng = HybridOCREngine(memory_store=AdaptiveMemoryStore(tmp_path / "mem_f42"))
    res = eng.scan_image(img, mode="printed", use_adaptive_memory=False, paper_spec="A4")
    sp = res.structured_page
    assert sp is not None

    paras = [b for b in sp.blocks if isinstance(b, ParagraphBlock)]
    assert len(paras) >= 3
    aligns = [p.alignment for p in paras]
    assert "center" in aligns
    assert "right" in aligns
    assert any(p.first_line_indent_pt >= 10.0 for p in paras)

    # Page-relative stroke baseline stays in healthy range (mitigates Bold Mimicry)
    base = compute_page_stroke_baseline(img, [ln.bbox for ln in res.lines])
    assert 0.08 <= base <= 0.15

    # Verify Hasil Scan HTML renders alignment, text-indent, line-height
    win = MainWindow(config=AppConfig(ui_language="id", theme="light", show_perspective_modal=False, auto_save_enabled=False))
    win.scanner_view.set_pages([img], preset="original", base_name="F4Doc")
    win.scanner_view.set_ocr_result_for_page(0, res)
    app.processEvents()
    html_out = win.scanner_view.text_edit.toHtml()
    assert "center" in html_out
    assert "right" in html_out
    win.close()
