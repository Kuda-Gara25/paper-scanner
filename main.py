"""Paper Scanner — Windows 11 x64 Portable Document Scanner & Adaptive OCR Studio."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Ensure 100% offline environment for HuggingFace/tokenizers at runtime
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from paper_scanner import __app_name__, __version__
from paper_scanner.paths import get_assets_dir
from paper_scanner.ui.fonts import load_ui_fonts
from paper_scanner.ui.main_window import MainWindow
from paper_scanner.ui.win_effects import set_app_user_model_id


def _run_frozen_self_test() -> int:
    """Headless self-test invoked via --self-test to verify the frozen .exe end-to-end."""
    import cv2
    import numpy as np

    from paper_scanner.config import AppConfig
    from paper_scanner.core.adaptive_memory import AdaptiveMemoryStore
    from paper_scanner.core.exporters import export_to_pdf, export_to_word
    from paper_scanner.core.image_ops import EnhancementParams, detect_document_corners, enhance_document, warp_perspective_4pt
    from paper_scanner.core.ocr_engine import HybridOCREngine

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication(sys.argv)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        img = np.full((360, 760, 3), 245, dtype=np.uint8)
        cv2.putText(img, "Paper Scanner EXE", (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(img, "Offline Verified 2026", (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (20, 20, 20), 3, cv2.LINE_AA)

        corners = detect_document_corners(img)
        warped = warp_perspective_4pt(img, corners)
        enh = enhance_document(warped, EnhancementParams(preset="white_paper"))

        mem = AdaptiveMemoryStore(tdir / "mem")
        eng = HybridOCREngine(memory_store=mem)
        res_p = eng.scan_image(enh, mode="printed", use_adaptive_memory=True)
        res_h = eng.scan_image(enh, mode="handwriting", use_adaptive_memory=True)

        pdf_info = export_to_pdf(tdir / "test.pdf", [enh], [res_p], pdf_type="searchable", quality_preset="small", max_size_bytes=512_000)
        word_info = export_to_word(tdir / "test.docx", [enh], [res_p], mode="combined")

        win = MainWindow(config=AppConfig(ui_language="en", theme="light", show_perspective_modal=False))
        win.archive_previous_autosave_and_start_fresh()
        win.show()
        app.processEvents()
        assert win.titlebar.btn_min.isVisible()
        assert win.titlebar.btn_max.isVisible()
        assert win.titlebar.btn_close.isVisible()
        assert "Light" in win.titlebar.btn_theme.text()
        assert len(win.scanner_view.pages) == 0
        assert not win.scanner_view.splitter.childrenCollapsible()
        assert win.corner_grip.isVisible()
        assert win.hover_info.HOVER_DELAY_MS == 2000
        win.close()

        result_msg = (
            f"FROZEN SELF-TEST OK | "
            f"Printed='{res_p.full_text.replace(chr(10), ' / ')}' | "
            f"Handwriting='{res_h.full_text.replace(chr(10), ' / ')}' | "
            f"PDF={pdf_info['bytes']}B (within={pdf_info['within_target']}) | "
            f"Word={word_info['bytes']}B"
        )
        print(result_msg, flush=True)
        # Also write verification log for windowed subsystem where stdout is detached
        (Path(sys.executable).resolve().parent / "_selftest_result.txt").write_text(result_msg, encoding="utf-8")
    return 0


def main() -> int:
    if "--self-test" in sys.argv:
        return _run_frozen_self_test()

    set_app_user_model_id("PaperScanner.App.1")
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    load_ui_fonts(app)
    ico_path = get_assets_dir() / "paper_scanner.ico"
    if ico_path.exists():
        app.setWindowIcon(QIcon(str(ico_path)))

    win = MainWindow()
    win.archive_previous_autosave_and_start_fresh()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
