"""Author Mode View: Pipeline Stage Viewer, Right-Click on ALL Chars/Words, Manual Capture, Review Queue, Debug Console, Regression Benchmark, and Dataset Exporter."""

from __future__ import annotations

import json
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from paper_scanner.core.adaptive_memory import AdaptiveMemoryStore, ReviewItem
from paper_scanner.core.image_ops import EnhancementParams, bgr_to_qimage, build_debug_stages, load_image_bgr
from paper_scanner.core.ocr_engine import OCRResult
from paper_scanner.i18n import I18nManager
from paper_scanner.ui.fonts import get_mono_font
from paper_scanner.ui.widgets.document_canvas import DocumentCanvas


class AuthorModeView(QWidget):
    """Developer & Human-in-the-Loop OCR Debugging, Right-Click Assist, and Learning Workspace."""

    box_right_clicked = Signal(dict, QPoint)
    manual_capture_created = Signal(list)
    memory_updated = Signal()

    def __init__(
        self,
        i18n: I18nManager,
        memory: AdaptiveMemoryStore,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.i18n = i18n
        self.memory = memory
        self._raw_bgr: Optional[np.ndarray] = None
        self._enhanced_bgr: Optional[np.ndarray] = None
        self._stages: dict[str, np.ndarray] = {}
        self._ocr_result: Optional[OCRResult] = None
        self._review_items: list[ReviewItem] = []
        self._active_review: Optional[ReviewItem] = None
        self._active_profile: str = "Default"

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # ---- Top Author Controls ----
        top = QHBoxLayout()
        top.setSpacing(8)

        self.lbl_stage = QLabel()
        self.combo_stage = QComboBox()
        self.combo_stage.addItems(["Final OCR Input", "Original", "Grayscale", "Deskew", "Denoise", "Binarized"])
        self.combo_stage.currentTextChanged.connect(self._on_stage_changed)

        self.lbl_overlay = QLabel()
        self.combo_overlay = QComboBox()
        self.combo_overlay.addItem("Characters (Click / Right-Click)", "chars")
        self.combo_overlay.addItem("Structure (Paragraphs, Tables, Rules, Figures)", "structure")
        self.combo_overlay.addItem("Words", "words")
        self.combo_overlay.addItem("Lines", "lines")
        self.combo_overlay.addItem("None", "none")
        self.combo_overlay.currentIndexChanged.connect(self._on_overlay_changed)

        self.btn_manual_cap = QPushButton()
        self.btn_manual_cap.setCheckable(True)
        self.btn_manual_cap.toggled.connect(self._toggle_manual_capture)

        self.btn_benchmark = QPushButton()
        self.btn_benchmark.clicked.connect(self._run_benchmark)

        self.btn_export_ds = QPushButton()
        self.btn_export_ds.clicked.connect(self._export_dataset)

        top.addWidget(self.lbl_stage)
        top.addWidget(self.combo_stage)
        top.addSpacing(8)
        top.addWidget(self.lbl_overlay)
        top.addWidget(self.combo_overlay)
        top.addWidget(self.btn_manual_cap)
        top.addStretch(1)
        top.addWidget(self.btn_benchmark)
        top.addWidget(self.btn_export_ds)
        root.addLayout(top)

        # Right-click tip banner
        self.lbl_tip = QLabel()
        self.lbl_tip.setStyleSheet(
            "background: #EEF5FF; color: #1E40AF; border: 1px solid #BFDBFE; border-radius: 6px; padding: 5px 10px; font-size: 12px;"
        )
        root.addWidget(self.lbl_tip)

        # ---- Split Workspace: Left Interactive Canvas | Right Review Queue + Debug Console ----
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setOpaqueResize(True)
        self.splitter.setHandleWidth(2)

        self.canvas = DocumentCanvas()
        self.canvas.setMinimumWidth(340)
        self.canvas.set_overlay_level("chars")
        self.canvas.box_clicked.connect(self._on_box_inspected)
        self.canvas.box_right_clicked.connect(self.box_right_clicked.emit)
        self.canvas.manual_box_drawn.connect(self._on_manual_box_drawn)
        self.splitter.addWidget(self.canvas)

        # Right Tabbed Panel
        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(300)

        # Tab 1: Review Queue & Inspector
        tab_review = QWidget()
        rv_lay = QVBoxLayout(tab_review)
        rv_lay.setContentsMargins(8, 8, 8, 8)
        rv_lay.setSpacing(8)

        filter_row = QHBoxLayout()
        self.combo_rev_status = QComboBox()
        self.combo_rev_status.addItem("Pending", "pending")
        self.combo_rev_status.addItem("Labeled", "labeled")
        self.combo_rev_status.addItem("All", "all")
        self.combo_rev_status.currentIndexChanged.connect(self.refresh_review_queue)
        btn_refresh = QPushButton("↻ Refresh")
        btn_refresh.clicked.connect(self.refresh_review_queue)
        filter_row.addWidget(QLabel("Filter:"))
        filter_row.addWidget(self.combo_rev_status)
        filter_row.addStretch(1)
        filter_row.addWidget(btn_refresh)
        rv_lay.addLayout(filter_row)

        self.list_queue = QListWidget()
        self.list_queue.currentRowChanged.connect(self._on_queue_selected)
        rv_lay.addWidget(self.list_queue, 1)

        # Detail Inspector Box
        insp_box = QVBoxLayout()
        insp_box.setSpacing(6)
        preview_row = QHBoxLayout()
        self.lbl_patch = QLabel("Patch")
        self.lbl_patch.setFixedSize(90, 72)
        self.lbl_patch.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_patch.setStyleSheet("border: 1px solid #D5D9E0; border-radius: 6px; background: #FFFFFF;")
        self.lbl_ctx = QLabel("Context Strip")
        self.lbl_ctx.setFixedHeight(72)
        self.lbl_ctx.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_ctx.setStyleSheet("border: 1px solid #D5D9E0; border-radius: 6px; background: #FFFFFF;")
        preview_row.addWidget(self.lbl_patch)
        preview_row.addWidget(self.lbl_ctx, 1)
        insp_box.addLayout(preview_row)

        self.lbl_rev_meta = QLabel("Select an item from the queue or right-click any character on the canvas.")
        self.lbl_rev_meta.setWordWrap(True)
        self.lbl_rev_meta.setStyleSheet("font-size: 11px; color: #6B7280;")
        insp_box.addWidget(self.lbl_rev_meta)

        form_row1 = QHBoxLayout()
        self.edit_label = QLineEdit()
        self.edit_label.setPlaceholderText("Correct character or word...")
        self.edit_label.returnPressed.connect(self._save_review_label)
        self.combo_cat = QComboBox()
        self.combo_cat.addItems([
            "Tulisan Tangan",
            "Font Unik / Dekoratif",
            "Salah Yakin (High-Confidence Misread)",
            "Buram / Low-Res",
            "Cahaya / Kontras Buruk",
            "Segmentation Error",
            "Bukan Teks / Noise",
        ])
        form_row1.addWidget(self.edit_label, 1)
        form_row1.addWidget(self.combo_cat, 1)
        insp_box.addLayout(form_row1)

        self.edit_notes = QLineEdit()
        self.edit_notes.setPlaceholderText("Author analysis notes (optional)...")
        insp_box.addWidget(self.edit_notes)

        act_row = QHBoxLayout()
        self.btn_save_teach = QPushButton("✓ Save & Teach AI")
        self.btn_save_teach.setObjectName("PrimaryBtn")
        self.btn_save_teach.clicked.connect(self._save_review_label)
        self.btn_mark_noise = QPushButton("Ignore (Noise)")
        self.btn_mark_noise.setObjectName("DangerBtn")
        self.btn_mark_noise.clicked.connect(self._ignore_review_item)
        act_row.addWidget(self.btn_save_teach, 2)
        act_row.addWidget(self.btn_mark_noise, 1)
        insp_box.addLayout(act_row)
        rv_lay.addLayout(insp_box)

        # Tab 2: Debug Console & Box JSON Inspector
        tab_console = QWidget()
        cs_lay = QVBoxLayout(tab_console)
        cs_lay.setContentsMargins(8, 8, 8, 8)
        cs_lay.setSpacing(6)
        self.lbl_metrics = QLabel("Metrics: —")
        self.lbl_metrics.setStyleSheet("font-weight: 600; font-size: 12px;")
        self.console_text = QPlainTextEdit()
        self.console_text.setReadOnly(True)
        self.console_text.setFont(get_mono_font(9))
        self.box_inspector_text = QPlainTextEdit()
        self.box_inspector_text.setReadOnly(True)
        self.box_inspector_text.setFont(get_mono_font(9))
        self.box_inspector_text.setMaximumHeight(180)
        self.box_inspector_text.setPlaceholderText("Click any bounding box on canvas to inspect raw coordinates, confidence, and memory status...")
        cs_lay.addWidget(self.lbl_metrics)
        cs_lay.addWidget(self.console_text, 2)
        cs_lay.addWidget(QLabel("Selected Box Raw Inspector:"))
        cs_lay.addWidget(self.box_inspector_text, 1)

        self.tabs.addTab(tab_review, "Review Queue")
        self.tabs.addTab(tab_console, "Debug Console")
        self.splitter.addWidget(self.tabs)
        self.splitter.setSizes([620, 420])
        root.addWidget(self.splitter, 1)

        self.i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()
        self.refresh_review_queue()

    def retranslate(self) -> None:
        t = self.i18n.t
        self.lbl_stage.setText(f"{t('author_stage')}:")
        self.lbl_overlay.setText(f"{t('author_overlay')}:")
        self.btn_manual_cap.setText(f"⬚ {t('author_manual_capture')}")
        self.btn_benchmark.setText(f"📊 {t('author_benchmark')}")
        self.btn_export_ds.setText(f"📦 {t('author_export_dataset')}")
        self.lbl_tip.setText(f"💡 {t('author_right_click_tip')}")
        self.tabs.setTabText(0, t("author_review_queue"))
        self.tabs.setTabText(1, t("author_console"))

    def set_active_profile(self, profile: str) -> None:
        self._active_profile = profile

    def load_page_state(
        self,
        raw_bgr: Optional[np.ndarray],
        enhanced_bgr: Optional[np.ndarray],
        params: Optional[EnhancementParams],
        ocr_result: Optional[OCRResult],
    ) -> None:
        self._raw_bgr = raw_bgr
        self._enhanced_bgr = enhanced_bgr
        self._ocr_result = ocr_result
        self._stages = build_debug_stages(raw_bgr, params) if raw_bgr is not None else {}

        stage_name = self.combo_stage.currentText()
        display_img = self._stages.get(stage_name, enhanced_bgr)
        lvl = str(self.combo_overlay.currentData() or "chars")
        self.canvas.set_ocr_result(ocr_result, overlay_level=lvl)
        self.canvas.set_image(display_img, reset_zoom=True)

        if ocr_result is not None:
            self.lbl_metrics.setText(
                f"Engine: {ocr_result.engine_summary}  •  {ocr_result.elapsed_ms:.1f} ms  •  "
                f"Chars: {len(ocr_result.chars)}  •  Low-Conf: {ocr_result.low_conf_count}  •  "
                f"Memory Adapted: {len(ocr_result.memory_diffs)}"
            )
            stats = self.memory.get_stats()
            log_lines = list(ocr_result.logs)
            if stats["confusion_top"]:
                log_lines.append("\n[Top Confusion Matrix Pairs]")
                for g, c, n in stats["confusion_top"]:
                    log_lines.append(f"  '{g}' -> '{c}' ({n}x)")
            self.console_text.setPlainText("\n".join(log_lines))
        else:
            self.lbl_metrics.setText("Metrics: No OCR scan on current page yet.")
            self.console_text.setPlainText("Run Scan OCR to inspect pipeline logs and metrics.")

        self.refresh_review_queue()

    def _on_stage_changed(self, stage_name: str) -> None:
        if stage_name in self._stages:
            self.canvas.set_image(self._stages[stage_name], reset_zoom=False)

    def _on_overlay_changed(self, _idx: int) -> None:
        lvl = str(self.combo_overlay.currentData() or "chars")
        self.canvas.set_overlay_level(lvl)

    def _toggle_manual_capture(self, checked: bool) -> None:
        self.canvas.set_tool_mode("manual_capture" if checked else "pan")

    def _on_manual_box_drawn(self, bbox: list[int]) -> None:
        self.btn_manual_cap.setChecked(False)
        self.manual_capture_created.emit(bbox)

    def _on_box_inspected(self, payload: dict[str, Any]) -> None:
        self.inspect_payload(payload)

    def inspect_payload(self, payload: dict[str, Any]) -> None:
        self.box_inspector_text.setPlainText(json.dumps(payload, indent=2, ensure_ascii=False))
        self.tabs.setCurrentIndex(1)

    def refresh_review_queue(self) -> None:
        status = str(self.combo_rev_status.currentData() or "pending")
        self._review_items = self.memory.list_review_queue(status=status)
        self.list_queue.clear()
        for item in self._review_items:
            tag = "[Manual]" if item.is_manual else f"[{item.ocr_confidence * 100:.0f}%]"
            self.list_queue.addItem(QListWidgetItem(f"{tag}  \"{item.ocr_guess}\"  —  {item.doc_name} ({item.status})"))
        if self._review_items:
            self.list_queue.setCurrentRow(0)
        else:
            self._active_review = None
            self.lbl_patch.setPixmap(QPixmap())
            self.lbl_patch.setText("Empty")
            self.lbl_ctx.setPixmap(QPixmap())
            self.lbl_ctx.setText("No pending items")

    def _on_queue_selected(self, row: int) -> None:
        if not (0 <= row < len(self._review_items)):
            self._active_review = None
            return
        item = self._review_items[row]
        self._active_review = item
        self.edit_label.setText(item.ocr_guess)
        self.lbl_rev_meta.setText(
            f"OCR Guess: \"{item.ocr_guess}\" ({item.ocr_confidence * 100:.1f}%)  •  Doc: {item.doc_name}  •  Context: {item.context_text}"
        )
        p_path = self.memory.resolve_patch_path(item.patch_path)
        if p_path:
            pix = QPixmap.fromImage(bgr_to_qimage(load_image_bgr(p_path))).scaled(
                84, 66, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self.lbl_patch.setPixmap(pix)
        c_path = self.memory.resolve_patch_path(item.context_path)
        if c_path:
            pix2 = QPixmap.fromImage(bgr_to_qimage(load_image_bgr(c_path))).scaled(
                280, 66, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self.lbl_ctx.setPixmap(pix2)
        if item.bbox:
            self.canvas.highlight_bbox(item.bbox)

    def _save_review_label(self) -> None:
        if self._active_review is None:
            return
        label = self.edit_label.text().strip()
        if not label:
            return
        self.memory.resolve_review_item(
            review_id=self._active_review.id,
            correct_text=label,
            profile=self._active_profile,
            is_noise=False,
            category=self.combo_cat.currentText(),
            notes=self.edit_notes.text().strip(),
        )
        self.edit_notes.clear()
        self.refresh_review_queue()
        self.memory_updated.emit()

    def _ignore_review_item(self) -> None:
        if self._active_review is None:
            return
        self.memory.resolve_review_item(
            review_id=self._active_review.id,
            correct_text="",
            profile=self._active_profile,
            is_noise=True,
            category="Bukan Teks / Noise",
            notes=self.edit_notes.text().strip(),
        )
        self.refresh_review_queue()
        self.memory_updated.emit()

    def _run_benchmark(self) -> None:
        report = self.memory.run_regression_benchmark(profile="All")
        msg = (
            f"Regression Benchmark Complete\n\n"
            f"Total Labeled Samples: {report['total']}\n"
            f"Before (Raw OCR): {report['before_correct']}/{report['total']} ({report['before_acc']}%)\n"
            f"After (With Adaptive Memory): {report['after_correct']}/{report['total']} ({report['after_acc']}%)"
        )
        self.console_text.appendPlainText("\n" + msg)
        QMessageBox.information(self, "Regression Benchmark", msg)

    def _export_dataset(self) -> None:
        out_dir = QFileDialog.getExistingDirectory(self, "Select Export Folder for Fine-Tuning Dataset")
        if not out_dir:
            return
        path, count = self.memory.export_finetune_dataset(out_dir)
        QMessageBox.information(
            self,
            "Dataset Exported",
            f"Exported {count} labeled samples (PNG + .gt.txt + train_list.txt + manifest.json) to:\n{path}",
        )
