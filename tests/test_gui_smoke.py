"""Offscreen PySide6 GUI Verification Tests for Paper Scanner."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from paper_scanner.config import AppConfig
from paper_scanner.core.adaptive_memory import AdaptiveMemoryStore
from paper_scanner.i18n import I18nManager
from paper_scanner.ui.main_window import MainWindow
from paper_scanner.ui.widgets.pdf_export_dialog import SmartPdfExportDialog
from paper_scanner.ui.widgets.perspective_dialog import PerspectivePreviewDialog
from paper_scanner.ui.widgets.quick_look_dialog import QuickLookDialog


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _sample_img() -> np.ndarray:
    img = np.full((360, 760, 3), 245, dtype=np.uint8)
    cv2.putText(img, "Paper Scanner UI", (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.putText(img, "Test 0CR Assist", (40, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3, cv2.LINE_AA)
    return img


def test_mainwindow_windows_controls_finder_tabs_i18n_theme(qapp, tmp_path: Path, monkeypatch):
    monkeypatch.setattr("paper_scanner.paths.get_data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr("paper_scanner.paths.get_memory_dir", lambda: tmp_path / "memory")
    cfg = AppConfig(ui_language="en", theme="light", show_perspective_modal=False)
    win = MainWindow(config=cfg)
    win.show()
    qapp.processEvents()

    # 1. Verify Windows Minimize, Maximize, Close buttons exist on the top-right of TitleBar
    tb = win.titlebar
    assert tb.btn_min.isVisible()
    assert tb.btn_max.isVisible()
    assert tb.btn_close.isVisible()
    assert tb.btn_min.x() < tb.btn_max.x() < tb.btn_close.x()
    assert tb.btn_close.x() > tb.width() * 0.8

    # 2. Switch across all 5 macOS Finder sidebar tabs
    for idx in range(5):
        win.switch_nav(idx)
        qapp.processEvents()
        assert win.stack.currentIndex() == idx

    # 3. Toggle Light/Dark Theme & Bilingual EN <-> ID
    win.toggle_theme()
    assert win.config.theme == "dark"
    win.toggle_theme()
    assert win.config.theme == "light"

    win.i18n.set_language("id")
    qapp.processEvents()
    assert "Copy All" in win.scanner_view.btn_copy_all.text()
    assert "Pengaturan" in win.btn_nav_settings.text()
    win.i18n.set_language("en")
    qapp.processEvents()
    assert "Settings" in win.btn_nav_settings.text()

    win.close()


def test_scanner_presets_copy_all_and_author_right_click_assist(qapp, tmp_path: Path, monkeypatch):
    monkeypatch.setattr("paper_scanner.paths.get_data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr("paper_scanner.paths.get_memory_dir", lambda: tmp_path / "memory")
    cfg = AppConfig(ui_language="en", theme="light", ocr_mode="printed")
    win = MainWindow(config=cfg)
    win.memory = AdaptiveMemoryStore(tmp_path / "mem")
    win.engine.memory = win.memory
    win.author_view.memory = win.memory
    win.memory_view.memory = win.memory
    win.show()

    img = _sample_img()
    win.scanner_view.set_pages([img], preset="white_paper", base_name="TestPaper")

    # Exercise all post-load white-paper presets + sliders
    for preset in ("original", "white_paper", "magic_color", "grayscale", "bw"):
        win.scanner_view._select_preset(preset)
        qapp.processEvents()
    win.scanner_view.sliders["brightness"].setValue(10)
    win.scanner_view.sliders["sharpen"].setValue(35)
    win.scanner_view._apply_current_enhancement()

    # Run synchronous OCR and inject result
    res = win.engine.scan_image(win.scanner_view.current_page().enhanced_bgr, mode="printed", doc_name="TestPaper")
    win._on_ocr_done(0, res)
    qapp.processEvents()

    # Verify Bottom Action Tab "Copy All" copies recognized text to clipboard!
    win.scanner_view.copy_all_text()
    assert "Paper" in QGuiApplication.clipboard().text()

    # Switch to Author Mode & test Right-Click Inline AI Assist on a scanned character!
    win.switch_nav(2)
    qapp.processEvents()
    assert len(res.chars) > 0
    first_char = res.chars[0]
    payload = {
        "level": "char",
        "index": 0,
        "text": first_char.char,
        "raw_text": first_char.raw_char,
        "confidence": 0.96,
        "bbox": first_char.bbox,
    }
    win._open_inline_assist(payload, QPoint(200, 200))
    qapp.processEvents()
    assert win.assist_popup.isVisible()

    # Type corrected character directly in the right-click bar & submit Teach AI
    win.assist_popup.edit_correct.setText("P")
    win.assist_popup._submit_single()
    qapp.processEvents()
    assert win.memory.get_stats()["glyph_count"] >= 1

    # Test Manual Capture enqueueing into Author Review Queue
    win._on_manual_capture([40, 80, 50, 60])
    assert win.memory.get_stats()["pending_review"] >= 1

    # Switch to Memory Bank and verify entry appears
    win.switch_nav(3)
    qapp.processEvents()
    assert win.memory_view.table.rowCount() >= 1

    win.close()


def test_perspective_pdf_and_quick_look_dialogs(qapp):
    i18n = I18nManager("en")
    img = _sample_img()

    # 1. CamScanner Pre-Import 4-Point Perspective Modal
    pdlg = PerspectivePreviewDialog(img, i18n)
    pdlg.editor.auto_detect()
    pdlg._rotate_90()
    pdlg._set_preset("magic_color")
    pdlg._on_apply()
    assert pdlg.result_bgr is not None
    assert pdlg.selected_preset == "magic_color"

    # 2. Smart PDF Export Dialog (Maximum Quality / Small Quality + Optional Max Size 1 MB)
    edlg = SmartPdfExportDialog(i18n, page_count=3)
    assert edlg.quality_preset == "maximum"
    edlg._select_quality("small")
    assert edlg.quality_preset == "small"
    edlg._set_quick_limit(1.0, "MB")
    edlg._on_export()
    assert edlg.max_size_bytes == 1024 * 1024
    assert edlg.pdf_type == "vector"

    # 3. macOS Finder Quick Look Dialog
    qdlg = QuickLookDialog("Sample", img, "Sample text", "1 page")
    assert qdlg.windowTitle().startswith("Quick Look")
    qdlg.close()
