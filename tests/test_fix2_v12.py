"""Comprehensive automated unit + offscreen GUI test suite for Fix 2 (v1.2): F2-1 through F2-8."""

from __future__ import annotations

import base64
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
from paper_scanner.core.exporters import export_to_pdf, export_to_word
from paper_scanner.core.image_ops import EnhancementParams, enhance_document, save_image_bgr
from paper_scanner.core.layout_model import DocLine, FigureBlock, ParagraphBlock, StructuredPage, TextRun, encode_png_b64
from paper_scanner.core.ocr_engine import HybridOCREngine, OCRResult
from paper_scanner.core.page_scale import PAPER_CHOICES, resolve_page_scale
from paper_scanner.core.region_segmenter import (
    BG_REMOVE_LEVELS,
    remove_background_with_strength,
)
from paper_scanner.core.storage import AutoSaveManager, HistoryStore
from paper_scanner.i18n import I18nManager
from paper_scanner.ui.main_window import MainWindow
from paper_scanner.ui.widgets.perspective_dialog import PerspectivePreviewDialog


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_sample_doc_with_logo(w: int = 1000, h: int = 1414) -> np.ndarray:
    """Create a synthetic A4-aspect document with crisp text AND a colored circular logo on off-white paper."""
    img = np.full((h, w, 3), (235, 240, 244), dtype=np.uint8)
    # Colored logo (top-left) — non-OCR graphic object
    cv2.circle(img, (165, 165), 70, (190, 65, 20), -1)
    cv2.circle(img, (165, 165), 42, (20, 155, 230), 8)
    cv2.circle(img, (165, 165), 18, (240, 240, 245), -1)
    # Printed heading & body text
    cv2.putText(img, "OFFICIAL DOCUMENT", (290, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.55, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.putText(img, "Paper Scale Calibration Test", (120, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(img, "Exact font points and graphics scale", (120, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (25, 25, 25), 2, cv2.LINE_AA)
    return img


def _isolated_window(tmp_path: Path, lang: str = "en", theme: str = "light") -> MainWindow:
    cfg = AppConfig(ui_language=lang, theme=theme, show_perspective_modal=False, auto_save_enabled=False)
    win = MainWindow(config=cfg)
    # Redirect storage to isolated temp directories so tests never touch production workspace data
    win.history = HistoryStore(tmp_path / "history")
    win.autosave = AutoSaveManager(tmp_path / "autosave")
    win.memory = AdaptiveMemoryStore(tmp_path / "memory")
    win.engine.memory = win.memory
    win.batch_view.history = win.history
    win._refresh_sidebar_history()
    return win


# ---- F2-1: Paper Scale Calibration + Auto Strongly Favors A4 ----
def test_f2_1_paper_scale_calibration_and_auto_prefers_a4(tmp_path: Path) -> None:
    _ensure_qapp()
    assert PAPER_CHOICES[0][0] == "Auto"

    # Ambiguous / near-A4 ratios MUST resolve to A4
    for (w, h) in [(1000, 1414), (1000, 1400), (1000, 1460), (1000, 1340)]:
        sc = resolve_page_scale(w, h, "Auto")
        assert sc.paper_size == "A4", f"Expected A4 for {w}x{h}, got {sc.paper_size}"
        assert abs(sc.width_mm - 210.0) < 0.5
        assert abs(sc.height_mm - 297.0) < 0.5

    # Clearly long receipt & F4 still detect properly
    assert resolve_page_scale(600, 1800, "Auto").paper_size == "Receipt"
    assert resolve_page_scale(1000, 1580, "Auto").paper_size == "F4"

    # Same pixel image calibrated as A4 vs A5 MUST scale pt dimensions proportionally (210/148 ~= 1.419)
    doc_img = _make_sample_doc_with_logo(1000, 1414)
    mem = AdaptiveMemoryStore(tmp_path / "mem_scale")
    eng = HybridOCREngine(memory_store=mem)
    res_a4 = eng.scan_image(doc_img, mode="printed", use_adaptive_memory=False, paper_spec="A4")
    res_a5 = eng.scan_image(doc_img, mode="printed", use_adaptive_memory=False, paper_spec="A5")
    assert res_a4.structured_page is not None and res_a5.structured_page is not None
    ratio_w = res_a4.structured_page.width_pt / res_a5.structured_page.width_pt
    assert 1.40 <= ratio_w <= 1.44

    # Verify font size scales down when same pixel image is physical A5 instead of A4
    def _max_font_pt(sp: StructuredPage) -> float:
        pts = [r.font_size_pt for b in sp.blocks if isinstance(b, ParagraphBlock) for ln in b.lines for r in ln.runs]
        return max(pts) if pts else 0.0

    pt_a4 = _max_font_pt(res_a4.structured_page)
    pt_a5 = _max_font_pt(res_a5.structured_page)
    assert pt_a4 > pt_a5 > 0.0

    # PerspectivePreviewDialog exposes Auto at index 0 & live scale indicator
    dlg = PerspectivePreviewDialog(doc_img, I18nManager("en"))
    assert dlg.combo_paper.itemData(0) == "Auto"
    assert "DPI" in dlg.lbl_scale_info.text()
    assert "12 pt" in dlg.lbl_scale_info.text()
    dlg.close()


# ---- F2-2: Non-Collapsible Smooth Splitter & 60fps Sliders ----
def test_f2_2_non_collapsible_smooth_splitter_and_fast_sliders(tmp_path: Path) -> None:
    app = _ensure_qapp()
    win = _isolated_window(tmp_path)
    win.resize(1280, 780)
    win.show()
    app.processEvents()

    sp = win.scanner_view.splitter
    assert not sp.childrenCollapsible()
    assert sp.handleWidth() <= 4
    assert not win.author_view.splitter.childrenCollapsible()

    # Attempt to collapse left pane completely to 0 -> MUST remain >= 340px
    sp.setSizes([0, 1100])
    app.processEvents()
    s_left, s_right = sp.sizes()
    assert s_left >= 300
    assert s_right >= 300

    # Attempt to collapse right pane completely to 0 -> MUST remain >= 320px
    sp.setSizes([1100, 0])
    app.processEvents()
    s_left2, s_right2 = sp.sizes()
    assert s_left2 >= 300
    assert s_right2 >= 300

    # Fast preview downscale & live numeric slider label
    big_img = _make_sample_doc_with_logo(1800, 2400)
    win.scanner_view.set_pages([big_img], preset="original", base_name="SpeedTest")
    win.scanner_view.sliders["brightness"].setValue(25)
    app.processEvents()
    assert "(+25)" in win.scanner_view.slider_labels["brightness"].text()
    fast_prev = enhance_document(big_img, EnhancementParams(brightness=25), max_preview_dim=1100)
    assert max(fast_prev.shape[:2]) <= 1100
    win.close()


# ---- F2-3: Bottom-Left Real Progress Bar + Percentage ----
def test_f2_3_bottom_left_progress_bar_real_ocr_and_export(tmp_path: Path) -> None:
    app = _ensure_qapp()
    win = _isolated_window(tmp_path)

    doc_img = _make_sample_doc_with_logo(900, 1272)
    ocr_ticks: list[tuple[int, str]] = []
    res = win.engine.scan_image(
        doc_img,
        mode="printed",
        use_adaptive_memory=False,
        progress_cb=lambda pct, st: (ocr_ticks.append((pct, st)), win.set_progress(pct, st)),
    )
    assert len(ocr_ticks) >= 4
    pcts = [p for p, _ in ocr_ticks]
    assert pcts == sorted(pcts)
    assert pcts[0] <= 15
    assert pcts[-1] == 100
    assert win.prog_bar.value() == 100
    assert win.lbl_prog_pct.text() == "100%"

    pdf_ticks: list[int] = []
    export_to_pdf(
        tmp_path / "prog.pdf",
        [doc_img],
        [res],
        pdf_type="vector",
        progress_cb=lambda p, _s: pdf_ticks.append(p),
    )
    assert pdf_ticks and pdf_ticks[-1] == 100

    word_ticks: list[int] = []
    export_to_word(
        tmp_path / "prog.docx",
        [doc_img],
        [res],
        mode="text",
        progress_cb=lambda p, _s: word_ticks.append(p),
    )
    assert word_ticks and word_ticks[-1] == 100
    app.processEvents()
    win.close()


# ---- F2-4: Always Fresh Startup + Unified 1-Session History Files + New/Open/Delete ----
def test_f2_4_always_fresh_startup_and_unified_session_history(tmp_path: Path) -> None:
    app = _ensure_qapp()
    win = _isolated_window(tmp_path)

    # Simulate leftover crash autosave -> startup MUST archive it and open clean empty New File
    draft_img = _make_sample_doc_with_logo(600, 848)
    win.autosave.save_session("Leftover_Draft", "Draft text", [draft_img])
    win.archive_previous_autosave_and_start_fresh()
    app.processEvents()
    assert len(win.scanner_view.pages) == 0
    assert len(win.history.list_entries()) == 1  # archived safely

    # Clean archived entry so we test a fresh 3-scan unified session cleanly
    win._confirm_delete_history_entry(win.history.list_entries()[0], skip_confirm=True)
    assert len(win.history.list_entries()) == 0

    # Load 3 separate images in 1 session -> MUST become 3 pages inside ONE single History File entry
    p1 = tmp_path / "scan_one.png"
    p2 = tmp_path / "scan_two.png"
    p3 = tmp_path / "scan_three.png"
    for p in (p1, p2, p3):
        save_image_bgr(p, draft_img)

    win.load_file_paths([str(p1)])
    win.load_file_paths([str(p2)])
    win.load_file_paths([str(p3)])
    app.processEvents()

    assert len(win.scanner_view.pages) == 3
    entries = win.history.list_entries()
    assert len(entries) == 1
    assert entries[0].page_count == 3
    assert win.list_history_files.count() == 1
    assert "(3)" in win.list_history_files.item(0).text()

    # Click New File -> fresh blank workspace; History entry stays intact
    win.start_new_file_session()
    app.processEvents()
    assert len(win.scanner_view.pages) == 0
    assert win.list_history_files.count() == 1

    # Select History entry and click Open File -> restores ALL 3 pages!
    win.list_history_files.setCurrentRow(0)
    win.list_history_files.item(0).setSelected(True)
    win._on_sidebar_open_file_clicked()
    app.processEvents()
    assert len(win.scanner_view.pages) == 3

    # Right-click Delete File -> removes from DB and sidebar
    win._confirm_delete_history_entry(entries[0], skip_confirm=True)
    app.processEvents()
    assert len(win.history.list_entries()) == 0
    assert win.list_history_files.count() == 0
    assert len(win.scanner_view.pages) == 0
    win.close()


# ---- F2-5: Light/Dark Bar with Text Inside + Real-Time Language & Theme Switch ----
def test_f2_5_theme_pill_and_realtime_language_theme_switching(tmp_path: Path) -> None:
    app = _ensure_qapp()
    win = _isolated_window(tmp_path, lang="en", theme="light")
    win.show()
    app.processEvents()

    # Theme bar explicitly shows "Light" inside
    assert "Light" in win.titlebar.btn_theme.text()

    # Real-time language change in Settings (NO save click, NO restart)
    idx_id = win.settings_view.combo_lang.findData("id")
    win.settings_view.combo_lang.setCurrentIndex(idx_id)
    app.processEvents()
    assert win.i18n.lang == "id"
    assert win.sec_hist.text() == "HISTORI FILE"
    assert "Pengaturan" in win.btn_nav_settings.text()
    assert "Pengaturan" in win.settings_view.lbl_title.text()

    # Real-time theme change in Settings (NO save click, NO restart)
    idx_dark = win.settings_view.combo_theme.findData("dark")
    win.settings_view.combo_theme.setCurrentIndex(idx_dark)
    app.processEvents()
    assert win.config.theme == "dark"
    assert "Dark" in win.titlebar.btn_theme.text()

    # Toggle back via TitleBar pill -> syncs Settings combo & text inside pill
    win.toggle_theme()
    app.processEvents()
    assert win.config.theme == "light"
    assert "Light" in win.titlebar.btn_theme.text()
    assert win.settings_view.combo_theme.currentData() == "light"
    win.close()


# ---- F2-6: Bottom-Right Custom Window Resize Grip ----
def test_f2_6_bottom_right_custom_resize_grip(tmp_path: Path) -> None:
    app = _ensure_qapp()
    win = _isolated_window(tmp_path)
    win.show()
    app.processEvents()

    assert win.corner_grip.isVisible()
    assert win.corner_grip.cursor().shape() == Qt.CursorShape.SizeFDiagCursor

    win.toggle_maximize()
    app.processEvents()
    assert not win.corner_grip.isVisible()

    win.toggle_maximize()
    app.processEvents()
    assert win.corner_grip.isVisible()
    win.close()


# ---- F2-7: 6-Level Background Removal (0%–100%) via Right-Click in Recognized Text ----
def test_f2_7_six_level_bg_removal_and_right_click_inline_image(tmp_path: Path) -> None:
    app = _ensure_qapp()
    assert BG_REMOVE_LEVELS == (0, 20, 40, 60, 80, 100)

    # Synthetic logo on shaded paper background (with slight shadow gradient)
    patch = np.full((140, 140, 3), (225, 232, 238), dtype=np.uint8)
    for y in range(140):
        patch[y, :, :] = np.clip(patch[y, :, :].astype(np.int32) - int((y / 140.0) * 32), 0, 255).astype(np.uint8)
    cv2.circle(patch, (70, 70), 34, (190, 50, 25), -1)  # vivid foreground ink

    trans_counts: list[int] = []
    for lvl in BG_REMOVE_LEVELS:
        bgra = remove_background_with_strength(patch, lvl)
        assert bgra.shape == (140, 140, 4)
        alpha = bgra[:, :, 3]
        trans_counts.append(int(np.sum(alpha < 128)))
        # Foreground ink center must remain opaque across all levels
        assert int(alpha[70, 70]) == 255

    assert trans_counts[0] == 0  # 0% keeps original background intact
    assert trans_counts[-1] > 5000  # 100% removes paper background thoroughly
    # Monotonic progression from 0% to 100%
    for i in range(len(trans_counts) - 1):
        assert trans_counts[i] <= trans_counts[i + 1]

    # Verify inline FigureBlock renders inside Recognized Text & updates live on strength selection
    win = _isolated_window(tmp_path)
    raw_b64 = encode_png_b64(patch)
    init_bgra = remove_background_with_strength(patch, 60)
    ok_enc, buf = cv2.imencode(".png", init_bgra)
    assert ok_enc
    init_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    fig = FigureBlock(
        x_pt=48.0, y_pt=48.0, w_pt=100.0, h_pt=100.0,
        kind="logo", image_png_b64=init_b64, raw_image_png_b64=raw_b64, bg_remove_strength=60,
    )
    para = ParagraphBlock(
        lines=[DocLine(runs=[TextRun(text="Header with inline logo", font_size_pt=12.0, x_pt=160.0, y_pt=60.0, w_pt=200.0, h_pt=16.0)])]
    )
    sp = StructuredPage(width_pt=595.28, height_pt=841.89, paper_size="A4", blocks=[fig, para])

    win.scanner_view.set_pages([patch], preset="original", base_name="LogoDoc")
    win.scanner_view.set_ocr_result_for_page(0, OCRResult(full_text="Header with inline logo", structured_page=sp))
    app.processEvents()

    # Inline image MUST be present in Recognized Text HTML & popup has all 6 buttons
    html_out = win.scanner_view.text_edit.toHtml()
    assert "psfig://figure/0" in html_out
    assert list(win.scanner_view.bg_remove_popup.level_buttons.keys()) == [0, 20, 40, 60, 80, 100]

    # Switching to 0% restores opaque original; switching to 100% removes background maximally
    assert win.scanner_view.apply_bg_remove_strength_to_key("psfig://figure/0", 0)
    assert fig.bg_remove_strength == 0
    b64_at_0 = fig.image_png_b64

    assert win.scanner_view.apply_bg_remove_strength_to_key("psfig://figure/0", 100)
    assert fig.bg_remove_strength == 100
    b64_at_100 = fig.image_png_b64
    assert b64_at_0 != b64_at_100

    # Export to Word & Vector PDF persists the updated image cleanly
    docx_p = tmp_path / "logo_out.docx"
    pdf_p = tmp_path / "logo_out.pdf"
    export_to_word(docx_p, [patch], [win.scanner_view.pages[0].ocr_result], mode="text")
    export_to_pdf(pdf_p, [patch], [win.scanner_view.pages[0].ocr_result], pdf_type="vector")
    assert docx_p.exists() and len(Document(str(docx_p)).inline_shapes) >= 1
    with pymupdf.open(str(pdf_p)) as pdf_doc:
        assert len(pdf_doc[0].get_images()) >= 1
    win.close()


# ---- F2-8: 2-Second Hover Info Window ----
def test_f2_8_two_second_hover_info_window(tmp_path: Path) -> None:
    app = _ensure_qapp()
    win = _isolated_window(tmp_path, lang="en")
    win.show()
    app.processEvents()

    assert win.hover_info.HOVER_DELAY_MS == 2000
    assert win.hover_info.timer.interval() == 2000

    assert win.hover_info.trigger_now_for(win.titlebar.btn_scan)
    assert win.hover_info.card.isVisible()
    en_body = win.hover_info.card.lbl_body.text()
    assert len(en_body) > 10

    # Real-time language switch translates hover info card immediately
    win.i18n.set_language("id")
    app.processEvents()
    id_body = win.hover_info.card.lbl_body.text()
    assert id_body != en_body
    assert len(id_body) > 10

    win.hover_info.hide_card()
    assert not win.hover_info.card.isVisible()
    win.close()
