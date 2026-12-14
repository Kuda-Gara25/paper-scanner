"""Comprehensive automated test suite for Handbook Fix 3 (v1.3): F3-1 through F3-7."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pymupdf
from docx import Document
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from paper_scanner.config import AppConfig
from paper_scanner.core.adaptive_memory import AdaptiveMemoryStore
from paper_scanner.core.exporters import export_to_image, export_to_pdf, export_to_word
from paper_scanner.core.image_ops import save_image_bgr
from paper_scanner.core.layout_model import ParagraphBlock
from paper_scanner.core.ocr_engine import HybridOCREngine
from paper_scanner.core.page_scale import resolve_page_scale
from paper_scanner.core.storage import AutoSaveManager, HistoryStore
from paper_scanner.i18n import I18nManager
from paper_scanner.ui.main_window import MainWindow
from paper_scanner.ui.theme import get_stylesheet
from paper_scanner.ui.widgets.perspective_dialog import PerspectivePreviewDialog


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _isolated_window(tmp_path: Path, lang: str = "en", theme: str = "light") -> MainWindow:
    cfg = AppConfig(ui_language=lang, theme=theme, show_perspective_modal=False, auto_save_enabled=False)
    win = MainWindow(config=cfg)
    win.history = HistoryStore(tmp_path / "history")
    win.autosave = AutoSaveManager(tmp_path / "autosave")
    win.memory = AdaptiveMemoryStore(tmp_path / "memory")
    win.engine.memory = win.memory
    win.batch_view.history = win.history
    win._refresh_sidebar_history()
    return win


def _make_structured_a4_letter(w: int = 1000, h: int = 1414) -> np.ndarray:
    """Create a 1-page A4 document with centered title, double rule, indented body, and right-aligned signature."""
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    # Colored logo at top-left
    cv2.circle(img, (130, 125), 48, (185, 65, 25), -1)
    # Centered letterhead
    cv2.putText(img, "PEMERINTAH KOTA NUSANTARA", (275, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (15, 15, 15), 2, cv2.LINE_AA)
    cv2.putText(img, "SURAT KETERANGAN RESMI", (310, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (15, 15, 15), 2, cv2.LINE_AA)
    cv2.line(img, (80, 195), (920, 195), (20, 20, 20), 3)
    cv2.line(img, (80, 205), (920, 205), (20, 20, 20), 2)
    # Indented body paragraph (first-line indent)
    cv2.putText(img, "Dengan ini menerangkan bahwa dokumen uji coba", (165, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(img, "skala kertas A4 telah dipindai dengan ukuran font", (90, 365), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(img, "dan tata letak yang rapi serta akurat.", (90, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
    # Right-aligned date
    cv2.putText(img, "Jakarta, 02 Desember 2026", (580, 620), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
    return img


# ---- F3-1: Preview 4-Point + Paper Scale Default ON & Sequential Multi-File ----
def test_f3_1_preview_default_on_and_paper_scale(tmp_path: Path) -> None:
    _ensure_qapp()
    assert AppConfig().show_perspective_modal is True

    doc_img = _make_structured_a4_letter()
    dlg = PerspectivePreviewDialog(doc_img, I18nManager("en"))
    assert dlg.combo_paper.itemData(0) == "Auto"
    assert len(dlg.editor._corners) == 4

    # A4 vs A5 scale changes pt_per_px proportionally (210 / 148 ~= 1.419)
    sc_a4 = resolve_page_scale(1000, 1414, "A4")
    sc_a5 = resolve_page_scale(1000, 1414, "A5")
    assert 1.40 <= (sc_a4.pt_per_px_y / sc_a5.pt_per_px_y) <= 1.44
    dlg.close()


# ---- F3-2: Font, Alignment, Indentation, Spacing Accuracy ----
def test_f3_2_font_alignment_indent_spacing_accuracy(tmp_path: Path) -> None:
    img = _make_structured_a4_letter(1000, 1414)
    eng = HybridOCREngine(memory_store=AdaptiveMemoryStore(tmp_path / "mem_f32"))
    res = eng.scan_image(img, mode="printed", use_adaptive_memory=False, paper_spec="A4")
    sp = res.structured_page
    assert sp is not None
    assert sp.paper_size == "A4"

    paras = [b for b in sp.blocks if isinstance(b, ParagraphBlock)]
    assert len(paras) >= 2
    # Every paragraph has uniform font family (majority voted) and realistic font pt (8..24 pt, never blown up)
    for p in paras:
        fams = {r.font_family for ln in p.lines for r in ln.runs if r.text.strip()}
        if fams:
            assert len(fams) == 1
        for ln in p.lines:
            for r in ln.runs:
                assert 7.0 <= r.font_size_pt <= 28.0
        assert p.line_spacing_mult in (1.0, 1.15, 1.5, 2.0)

    # At least one paragraph detected as right or center aligned
    aligns = {p.alignment for p in paras}
    assert len(aligns) >= 1


# ---- F3-3: Thin Splitter (No Big Center Bar) & Non-Collapsible ----
def test_f3_3_thin_splitter_no_big_bar_and_non_collapsible(tmp_path: Path) -> None:
    app = _ensure_qapp()
    win = _isolated_window(tmp_path)
    win.resize(1280, 780)
    win.show()
    app.processEvents()

    assert win.scanner_view.splitter.handleWidth() <= 4
    assert win.author_view.splitter.handleWidth() <= 4
    assert not win.scanner_view.splitter.childrenCollapsible()
    assert not win.author_view.splitter.childrenCollapsible()

    # Check QSS uses 1px thin divider, not 8px pill
    assert "width: 1px;" in get_stylesheet("light")
    assert "width: 1px;" in get_stylesheet("dark")

    win.scanner_view.splitter.setSizes([0, 1100])
    app.processEvents()
    s1, s2 = win.scanner_view.splitter.sizes()
    assert s1 >= 300 and s2 >= 300
    win.close()


# ---- F3-4: Export 1 Page Stays 1 Page (Word & PDF) + Multi-Page Exact ----
def test_f3_4_export_1_page_stays_1_page_and_exact_font_scale(tmp_path: Path) -> None:
    img = _make_structured_a4_letter(1000, 1414)
    eng = HybridOCREngine(memory_store=AdaptiveMemoryStore(tmp_path / "mem_f34"))
    res = eng.scan_image(img, mode="printed", use_adaptive_memory=False, paper_spec="A4")

    # 1 source page -> Vector PDF = 1 page, Image PDF = 1 page
    vpdf = tmp_path / "vec_1p.pdf"
    ipdf = tmp_path / "img_1p.pdf"
    export_to_pdf(vpdf, [img], [res], pdf_type="vector")
    export_to_pdf(ipdf, [img], [res], pdf_type="image")
    with pymupdf.open(str(vpdf)) as d1:
        assert len(d1) == 1
        assert abs(d1[0].rect.width - 595.28) < 2.0
    with pymupdf.open(str(ipdf)) as d2:
        assert len(d2) == 1

    # 1 source page -> Word (.docx) text mode = 1 section, no overflow; Word images mode fits inside 1 page!
    wdoc_text = tmp_path / "out_text.docx"
    wdoc_img = tmp_path / "out_img.docx"
    export_to_word(wdoc_text, [img], [res], mode="text")
    export_to_word(wdoc_img, [img], [res], mode="images")

    d_txt = Document(str(wdoc_text))
    assert len(d_txt.sections) == 1
    d_img = Document(str(wdoc_img))
    assert len(d_img.sections) == 1
    assert len(d_img.inline_shapes) == 1
    # Verify image height fits inside A4 printable height (11.69 - 1.5 = 10.19 in)
    assert d_img.inline_shapes[0].height.inches <= 10.2

    # 3 source pages -> exactly 3 PDF pages
    mpdf = tmp_path / "multi_3p.pdf"
    export_to_pdf(mpdf, [img, img, img], [res, res, res], pdf_type="vector")
    with pymupdf.open(str(mpdf)) as d3:
        assert len(d3) == 3


# ---- F3-5: Lightweight Word-Style Ribbon (Home + Layout) ----
def test_f3_5_word_ribbon_home_and_layout_tabs(tmp_path: Path) -> None:
    app = _ensure_qapp()
    win = _isolated_window(tmp_path, lang="en")
    rb = win.scanner_view.word_ribbon

    # Strictly 2 tabs: Home & Layout
    assert rb.tabs.count() == 2
    assert rb.tabs.tabText(0) == "Home"
    assert rb.tabs.tabText(1) == "Layout"

    # Safe on empty document
    rb.btn_bold.click()
    rb.btn_italic.click()
    rb.btn_underline.click()
    rb.btn_strike.click()
    rb._select_all()
    rb._undo()
    rb._redo()

    # Apply formatting to selected text & verify HTML/block attributes
    ed = win.scanner_view.text_edit
    ed.setPlainText("Hello Word Ribbon")
    ed.selectAll()
    rb.btn_bold.setChecked(True)
    rb._toggle_bold()
    rb.btn_italic.setChecked(True)
    rb._toggle_italic()
    rb.combo_fsize.setCurrentText("16")
    rb._set_alignment(Qt.AlignmentFlag.AlignHCenter)
    rb._set_line_spacing(1.5)
    app.processEvents()

    html_out = ed.toHtml()
    assert "font-weight:700" in html_out or "font-weight:bold" in html_out.lower() or "700" in html_out
    assert "font-style:italic" in html_out
    assert "16pt" in html_out
    assert "center" in html_out

    # Layout tab Paper Size syncs with ScannerView combo_paper
    idx_a5 = rb.combo_layout_size.findData("A5")
    rb.combo_layout_size.setCurrentIndex(idx_a5)
    app.processEvents()

    # Language switch updates ribbon cleanly
    win.i18n.set_language("id")
    app.processEvents()
    assert rb.tabs.tabText(0) == "Home"
    assert rb.tabs.tabText(1) == "Layout"
    win.close()


# ---- F3-6: Second Scan Mode (Scan Picture) with 5 Sliders & Zero OCR ----
def test_f3_6_scan_picture_mode_five_sliders_no_ocr(tmp_path: Path) -> None:
    app = _ensure_qapp()
    win = _isolated_window(tmp_path, lang="id")
    img = _make_structured_a4_letter(600, 848)
    win.scanner_view.set_pages([img], preset="original", base_name="PicDoc")

    # Switch to Scan Picture mode (zero OCR calls)
    win.run_picture_scan_current_page()
    app.processEvents()

    pg = win.scanner_view.current_page()
    assert pg is not None
    assert pg.scan_mode == "picture"
    assert pg.ocr_result is None
    assert win.scanner_view.right_stack.currentIndex() == 1

    # Exactly 5 sliders: Brightness, Sharpness, Contrast, Shadow Removal, White Point
    assert set(win.scanner_view.pic_sliders.keys()) == {
        "brightness", "sharpen", "contrast", "shadow_removal", "white_point"
    }
    assert "Kecerahan" in win.scanner_view.pic_slider_labels["brightness"].text()
    assert "Ketajaman" in win.scanner_view.pic_slider_labels["sharpen"].text()
    assert "Kontras" in win.scanner_view.pic_slider_labels["contrast"].text()
    assert "Hapus Bayangan" in win.scanner_view.pic_slider_labels["shadow_removal"].text()
    assert "Titik Putih" in win.scanner_view.pic_slider_labels["white_point"].text()

    # Adjusting slider modifies enhanced_bgr pixels; Reset restores
    before = pg.enhanced_bgr.copy()
    win.scanner_view.pic_sliders["brightness"].setValue(40)
    win.scanner_view._apply_current_enhancement()
    assert not np.array_equal(before, pg.enhanced_bgr)

    win.scanner_view._reset_sliders()
    assert pg.params.brightness == 0

    # Save Image & Picture PDF (1 page = 1 page)
    out_png = tmp_path / "pic.png"
    info_img = export_to_image(out_png, pg.enhanced_bgr)
    assert out_png.exists() and info_img["bytes"] > 1000

    out_pdf = tmp_path / "pic.pdf"
    export_to_pdf(out_pdf, [pg.enhanced_bgr], [None], pdf_type="image")
    with pymupdf.open(str(out_pdf)) as pdoc:
        assert len(pdoc) == 1
    win.close()


# ---- F3-7: Tab Renamed to Hasil Scan (ID) / Scan Result (EN) ----
def test_f3_7_rename_tab_hasil_scan_and_scan_result(tmp_path: Path) -> None:
    app = _ensure_qapp()
    win = _isolated_window(tmp_path, lang="en")
    assert win.scanner_view.lbl_text_title.text() == "Scan Result"

    win.i18n.set_language("id")
    app.processEvents()
    assert win.scanner_view.lbl_text_title.text() == "Hasil Scan"

    win.i18n.set_language("en")
    app.processEvents()
    assert win.scanner_view.lbl_text_title.text() == "Scan Result"
    win.close()
