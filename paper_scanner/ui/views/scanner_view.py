"""Primary Scanner Split-View: Post-Load White-Paper Enhancement, Multi-Page Strip, Sync Highlight, Memory Diff Undo, and Bottom Copy All / Word / PDF Action Tab."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import html
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import QMimeData, QPoint, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QGuiApplication,
    QImage,
    QMouseEvent,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
)
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSplitter,
    QSplitterHandle,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from paper_scanner.core.image_ops import EnhancementParams, bgr_to_qimage, enhance_document
from paper_scanner.core.layout_model import (
    FigureBlock,
    ParagraphBlock,
    RuleBlock,
    StructuredPage,
    StructuredTableBlock,
)
from paper_scanner.core.ocr_engine import MemoryDiffItem, OCRResult, clean_ocr_text
from paper_scanner.core.page_scale import PAPER_CHOICES
from paper_scanner.core.region_segmenter import reprocess_figure_background
from paper_scanner.i18n import I18nManager
from paper_scanner.ui.widgets.bg_remove_popup import BgRemoveBarPopup
from paper_scanner.ui.widgets.document_canvas import DocumentCanvas
from paper_scanner.ui.widgets.page_tab_bar import PageTabBar
from paper_scanner.ui.widgets.word_ribbon import WordRibbonWidget


class _ThinSplitterHandle(QSplitterHandle):
    """Thin non-obtrusive divider; double-click resets split ratio to 55:45."""

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        sp = self.splitter()
        if sp is not None and sp.count() >= 2:
            total = max(680, sp.width() if sp.orientation() == Qt.Orientation.Horizontal else sp.height())
            sp.setSizes([int(total * 0.55), int(total * 0.45)])
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class _SmoothSplitter(QSplitter):
    """Non-collapsible splitter with a thin divider that preserves minimum pane widths on both sides."""

    def __init__(self, orientation: Qt.Orientation, parent: Optional[QWidget] = None) -> None:
        super().__init__(orientation, parent)
        self.setChildrenCollapsible(False)
        self.setOpaqueResize(True)
        self.setHandleWidth(2)

    def createHandle(self) -> QSplitterHandle:
        return _ThinSplitterHandle(self.orientation(), self)


class _StructuredTextEdit(QTextEdit):
    """QTextEdit that renders inline non-OCR images and detects right-click on them for 6-level BG removal."""

    inline_image_right_clicked = Signal(str, QPoint)

    def image_key_at(self, local_pos: QPoint) -> str:
        # 1. Anchor hit-test (covers the entire bounding box of every wrapped <img>)
        anchor = self.anchorAt(local_pos)
        if anchor and anchor.startswith("psfig://"):
            return anchor

        # 2. Fallback: QTextImageFormat inspection at cursor and adjacent character
        cur = self.cursorForPosition(local_pos)
        for check_cur in (cur,):
            fmt = check_cur.charFormat()
            if fmt.isImageFormat():
                name = fmt.toImageFormat().name()
                if name.startswith("psfig://"):
                    return name
        for move_op in (QTextCursor.MoveOperation.Right, QTextCursor.MoveOperation.Left):
            c2 = QTextCursor(cur)
            if c2.movePosition(move_op, QTextCursor.MoveMode.KeepAnchor):
                fmt2 = c2.charFormat()
                if fmt2.isImageFormat():
                    name = fmt2.toImageFormat().name()
                    if name.startswith("psfig://"):
                        return name
        return ""

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        key = self.image_key_at(event.pos())
        if key:
            self.inline_image_right_clicked.emit(key, event.globalPos())
            event.accept()
            return
        super().contextMenuEvent(event)


@dataclass
class DocumentPage:
    raw_bgr: np.ndarray
    enhanced_bgr: np.ndarray
    params: EnhancementParams = field(default_factory=EnhancementParams)
    ocr_result: Optional[OCRResult] = None
    edited_text: str = ""
    name: str = "Page 1"
    paper_spec: str = "Auto"
    orientation: str = "auto"
    custom_mm: Optional[tuple[float, float]] = None
    scan_mode: str = "ocr"  # "ocr" | "picture"


class ScannerView(QWidget):
    """Main workspace view for document scanning, white-paper clarification, OCR editing, and exporting."""

    add_page_requested = Signal()
    perspective_reopen_requested = Signal(int)
    export_word_requested = Signal()
    export_pdf_requested = Signal()
    export_txt_requested = Signal()
    export_image_requested = Signal()
    compare_fidelity_requested = Signal()
    roi_scan_requested = Signal(list)
    box_right_clicked = Signal(dict, QPoint)
    text_changed_by_user = Signal()
    page_changed = Signal(int)
    paper_spec_changed = Signal(str)
    document_modified = Signal()

    def __init__(self, i18n: I18nManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.i18n = i18n
        self.pages: list[DocumentPage] = []
        self.current_page_idx: int = -1
        self._syncing_text = False
        self._active_bg_img_key: str = ""

        # Fast 60fps preview timer for smooth slider dragging (commits full-res on release)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(24)
        self._preview_timer.timeout.connect(self._apply_fast_preview_enhancement)

        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(120)
        self._debounce_timer.timeout.connect(self._apply_current_enhancement)

        self.bg_remove_popup = BgRemoveBarPopup(self.i18n, self)
        self.bg_remove_popup.strength_selected.connect(self._on_bg_strength_selected)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # ---- Top Post-Load White-Paper Clarification & Tools Bar ----
        enhance_bar = QFrame()
        enhance_bar.setStyleSheet("QFrame { border: 1px solid #E2E5EB; border-radius: 8px; }")
        eb_lay = QVBoxLayout(enhance_bar)
        eb_lay.setContentsMargins(10, 6, 10, 6)
        eb_lay.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(5)
        self._preset_btns: dict[str, QPushButton] = {}
        for key in ("original", "white_paper", "magic_color", "grayscale", "bw"):
            b = QPushButton()
            b.setObjectName("PresetChip")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda checked=False, k=key: self._select_preset(k))
            self._preset_btns[key] = b
            row1.addWidget(b)

        self.btn_toggle_sliders = QPushButton("⚙ Sliders")
        self.btn_toggle_sliders.setCheckable(True)
        self.btn_toggle_sliders.toggled.connect(self._toggle_sliders)
        row1.addWidget(self.btn_toggle_sliders)

        # Quick Paper Scale Selector (Auto prefers A4)
        self.lbl_paper = QLabel("Paper:")
        self.lbl_paper.setStyleSheet("font-size: 11.5px; font-weight: 600; border: none; padding-left: 6px;")
        self.combo_paper = QComboBox()
        self.combo_paper.setFixedHeight(26)
        self.combo_paper.setMinimumWidth(148)
        for key, label in PAPER_CHOICES:
            short = "Auto (Prefer A4)" if key == "Auto" else label
            self.combo_paper.addItem(short, key)
        self.combo_paper.currentIndexChanged.connect(self._on_paper_combo_changed)
        row1.addWidget(self.lbl_paper)
        row1.addWidget(self.combo_paper)

        row1.addStretch(1)

        self.btn_persp = QPushButton()
        self.btn_rot_l = QPushButton()
        self.btn_rot_r = QPushButton()
        self.btn_deskew = QPushButton()
        self.btn_roi = QPushButton()
        self.btn_zoom_in = QPushButton("＋")
        self.btn_zoom_out = QPushButton("－")
        self.btn_fit = QPushButton("Fit")
        for b in (self.btn_zoom_in, self.btn_zoom_out):
            b.setFixedWidth(30)

        self.btn_persp.clicked.connect(self._on_reopen_persp)
        self.btn_rot_l.clicked.connect(lambda: self._rotate_page(-90))
        self.btn_rot_r.clicked.connect(lambda: self._rotate_page(90))
        self.btn_deskew.clicked.connect(self._toggle_deskew)
        self.btn_roi.clicked.connect(lambda: self.canvas.set_tool_mode("roi"))
        self.btn_zoom_in.clicked.connect(lambda: self.canvas.zoom_by(1.2))
        self.btn_zoom_out.clicked.connect(lambda: self.canvas.zoom_by(1 / 1.2))
        self.btn_fit.clicked.connect(lambda: self.canvas.fit_to_view())

        for b in (self.btn_persp, self.btn_rot_l, self.btn_rot_r, self.btn_deskew, self.btn_roi, self.btn_zoom_out, self.btn_fit, self.btn_zoom_in):
            b.setFixedHeight(26)
            row1.addWidget(b)
        eb_lay.addLayout(row1)

        # Collapsible Fine-Tune White-Paper Sliders
        self.slider_panel = QWidget()
        sp_lay = QHBoxLayout(self.slider_panel)
        sp_lay.setContentsMargins(0, 2, 0, 2)
        sp_lay.setSpacing(12)

        self.sliders: dict[str, QSlider] = {}
        self.slider_labels: dict[str, QLabel] = {}
        for key, lo, hi, val in [
            ("brightness", -60, 60, 0),
            ("contrast", -50, 80, 0),
            ("sharpen", 0, 100, 0),
            ("shadow_removal", 0, 100, 0),
            ("white_point", 0, 100, 0),
        ]:
            col = QVBoxLayout()
            col.setSpacing(2)
            lbl = QLabel()
            lbl.setStyleSheet("font-size: 11px; border: none;")
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(lo, hi)
            sl.setValue(val)
            sl.valueChanged.connect(lambda _v, k=key: self._on_slider_changed(k))
            sl.sliderReleased.connect(self._apply_current_enhancement)
            self.sliders[key] = sl
            self.slider_labels[key] = lbl
            col.addWidget(lbl)
            col.addWidget(sl)
            sp_lay.addLayout(col, 1)

        btn_reset_sl = QPushButton("Reset")
        btn_reset_sl.setFixedHeight(26)
        btn_reset_sl.clicked.connect(self._reset_sliders)
        sp_lay.addWidget(btn_reset_sl)
        self.slider_panel.hide()
        eb_lay.addWidget(self.slider_panel)

        root.addWidget(enhance_bar)

        # ---- Center Split-View: Non-Collapsible Smooth Splitter ----
        self.splitter = _SmoothSplitter(Qt.Orientation.Horizontal)

        # Left Pane
        left_pane = QWidget()
        left_pane.setMinimumWidth(340)
        left_lay = QVBoxLayout(left_pane)
        left_lay.setContentsMargins(0, 0, 4, 0)
        left_lay.setSpacing(6)

        self.canvas = DocumentCanvas()
        self.canvas.box_clicked.connect(self._on_canvas_box_clicked)
        self.canvas.box_right_clicked.connect(self.box_right_clicked.emit)
        self.canvas.roi_selected.connect(self.roi_scan_requested.emit)
        left_lay.addWidget(self.canvas, 1)

        # Modern Scrollable Pill PageTabBar (drag-reorder, thumbnails, status dots, ‹ › arrows)
        page_bar = QHBoxLayout()
        page_bar.setSpacing(6)
        self.page_tab_bar = PageTabBar(self)
        self.page_tab_bar.page_selected.connect(self._on_page_selected)
        self.page_tab_bar.page_close_requested.connect(self.remove_page_at)
        self.page_tab_bar.page_reordered.connect(self.reorder_pages)
        self.page_tab_bar.page_context_action.connect(self._on_page_tab_action)

        self.btn_add_page = QPushButton()
        self.btn_add_page.setFixedHeight(32)
        self.btn_add_page.clicked.connect(self.add_page_requested.emit)

        self.btn_rem_page = QPushButton()
        self.btn_rem_page.setObjectName("DangerBtn")
        self.btn_rem_page.setFixedHeight(32)
        self.btn_rem_page.clicked.connect(self.remove_current_page)

        page_bar.addWidget(self.page_tab_bar, 1)
        page_bar.addWidget(self.btn_add_page)
        page_bar.addWidget(self.btn_rem_page)
        left_lay.addLayout(page_bar)

        # Right Pane (Header + Stacked OCR/Ribbon vs Scan Picture Panel)
        right_pane = QWidget()
        right_pane.setMinimumWidth(340)
        right_lay = QVBoxLayout(right_pane)
        right_lay.setContentsMargins(4, 0, 0, 0)
        right_lay.setSpacing(6)

        # Text / Scan Result Header + Clean Text + Find & Replace Toggle
        txt_head = QHBoxLayout()
        txt_head.setSpacing(6)
        self.lbl_text_title = QLabel()
        self.lbl_text_title.setStyleSheet("font-weight: 700; font-size: 13px;")
        self.btn_compare = QPushButton("🔍 Compare")
        self.btn_compare.setFixedHeight(26)
        self.btn_compare.setToolTip("Compare reconstructed layout against original photo (Fidelity Check)")
        self.btn_compare.clicked.connect(self.compare_fidelity_requested.emit)

        self.btn_clean = QPushButton()
        self.btn_clean.setFixedHeight(26)
        self.btn_clean.clicked.connect(self._clean_text)
        self.btn_find_toggle = QPushButton()
        self.btn_find_toggle.setCheckable(True)
        self.btn_find_toggle.setFixedHeight(26)
        self.btn_find_toggle.toggled.connect(self._toggle_find_bar)

        txt_head.addWidget(self.lbl_text_title)
        txt_head.addStretch(1)
        txt_head.addWidget(self.btn_compare)
        txt_head.addWidget(self.btn_clean)
        txt_head.addWidget(self.btn_find_toggle)
        right_lay.addLayout(txt_head)

        self.right_stack = QStackedWidget()

        # ---- Right Stack Page 0: OCR Mode (Word Ribbon + Scan Result Editor + Bottom Actions) ----
        ocr_page_w = QWidget()
        ocr_lay = QVBoxLayout(ocr_page_w)
        ocr_lay.setContentsMargins(0, 0, 0, 0)
        ocr_lay.setSpacing(6)

        # Collapsible Find & Replace Bar
        self.find_bar = QWidget()
        fb_lay = QHBoxLayout(self.find_bar)
        fb_lay.setContentsMargins(0, 0, 0, 0)
        fb_lay.setSpacing(5)
        self.edit_find = QLineEdit()
        self.edit_find.setPlaceholderText("Find...")
        self.edit_replace = QLineEdit()
        self.edit_replace.setPlaceholderText("Replace with...")
        btn_rep_all = QPushButton("Replace All")
        btn_rep_all.clicked.connect(self._replace_all)
        fb_lay.addWidget(self.edit_find, 1)
        fb_lay.addWidget(self.edit_replace, 1)
        fb_lay.addWidget(btn_rep_all)
        self.find_bar.hide()
        ocr_lay.addWidget(self.find_bar)

        # Memory Diff Undo Bar (shown when Adaptive Memory auto-corrected words!)
        self.diff_bar = QFrame()
        self.diff_bar.setStyleSheet("QFrame { background: #EEF5FF; border: 1px solid #BFDBFE; border-radius: 6px; }")
        self.diff_lay = QHBoxLayout(self.diff_bar)
        self.diff_lay.setContentsMargins(8, 4, 8, 4)
        self.diff_lay.setSpacing(6)
        self.diff_bar.hide()
        ocr_lay.addWidget(self.diff_bar)

        # Main Editable Formatted OCR Text Area (supports inline non-OCR images & right-click BG removal)
        self.text_edit = _StructuredTextEdit()
        self.text_edit.setAcceptRichText(True)
        self.text_edit.cursorPositionChanged.connect(self._on_text_cursor_moved)
        self.text_edit.textChanged.connect(self._on_text_edited)
        self.text_edit.inline_image_right_clicked.connect(self._on_inline_image_right_clicked)

        # Lightweight Word-style Ribbon (Home + Layout) placed directly at top of Scan Result
        self.word_ribbon = WordRibbonWidget(self.i18n, self.text_edit, self)
        self.word_ribbon.find_requested.connect(lambda: self.btn_find_toggle.setChecked(True))
        self.word_ribbon.replace_requested.connect(lambda: self.btn_find_toggle.setChecked(True))
        self.word_ribbon.page_size_changed.connect(self._on_ribbon_page_size_changed)
        self.word_ribbon.orientation_changed.connect(self._on_ribbon_orientation_changed)
        self.word_ribbon.margins_changed.connect(self._on_ribbon_margins_changed)
        ocr_lay.addWidget(self.word_ribbon)
        ocr_lay.addWidget(self.text_edit, 1)

        # ---- Dedicated Bottom Action Tab below Scan Result (Copy All + Copy Rich + Word + PDF + TXT) ----
        self.bottom_tab = QWidget()
        self.bottom_tab.setObjectName("TextBottomActionBar")
        bt_lay = QHBoxLayout(self.bottom_tab)
        bt_lay.setContentsMargins(8, 6, 8, 6)
        bt_lay.setSpacing(6)

        self.btn_copy_all = QPushButton()
        self.btn_copy_all.setObjectName("PrimaryBtn")
        self.btn_copy_all.setFixedHeight(32)
        self.btn_copy_all.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy_all.clicked.connect(self.copy_all_text)

        self.btn_copy_rich = QPushButton("✨ Copy Rich")
        self.btn_copy_rich.setFixedHeight(32)
        self.btn_copy_rich.setToolTip("Copy with Word/HTML formatting (alignment, bold, font size, tables)")
        self.btn_copy_rich.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy_rich.clicked.connect(self.copy_with_formatting)

        self.btn_exp_word = QPushButton()
        self.btn_exp_word.setFixedHeight(32)
        self.btn_exp_word.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_exp_word.clicked.connect(self.export_word_requested.emit)

        self.btn_exp_pdf = QPushButton()
        self.btn_exp_pdf.setFixedHeight(32)
        self.btn_exp_pdf.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_exp_pdf.clicked.connect(self.export_pdf_requested.emit)

        self.btn_exp_txt = QPushButton()
        self.btn_exp_txt.setFixedHeight(32)
        self.btn_exp_txt.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_exp_txt.clicked.connect(self.export_txt_requested.emit)

        bt_lay.addWidget(self.btn_copy_all, 2)
        bt_lay.addWidget(self.btn_copy_rich, 1)
        bt_lay.addWidget(self.btn_exp_word, 1)
        bt_lay.addWidget(self.btn_exp_pdf, 1)
        bt_lay.addWidget(self.btn_exp_txt)
        ocr_lay.addWidget(self.bottom_tab)

        # ---- Right Stack Page 1: Scan Picture Mode (Pure Image + 5 Real-Time Sliders, Zero OCR) ----
        pic_page_w = QWidget()
        pic_lay = QVBoxLayout(pic_page_w)
        pic_lay.setContentsMargins(0, 0, 0, 0)
        pic_lay.setSpacing(8)

        self.lbl_pic_hint = QLabel()
        self.lbl_pic_hint.setWordWrap(True)
        self.lbl_pic_hint.setStyleSheet("font-size: 11.5px; color: #6B7280; padding: 2px 4px;")
        pic_lay.addWidget(self.lbl_pic_hint)

        self.pic_preview_label = QLabel()
        self.pic_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pic_preview_label.setMinimumHeight(220)
        self.pic_preview_label.setStyleSheet("border: 1px solid #DFE3EC; border-radius: 10px; background: #F9FAFC;")
        pic_lay.addWidget(self.pic_preview_label, 1)

        # 5 Scan Picture Sliders (Brightness, Sharpness, Contrast, Shadow Removal, White Point)
        pic_sl_box = QFrame()
        pic_sl_box.setStyleSheet("QFrame { border: 1px solid #E2E5EB; border-radius: 10px; }")
        psl_lay = QVBoxLayout(pic_sl_box)
        psl_lay.setContentsMargins(10, 8, 10, 8)
        psl_lay.setSpacing(6)

        psl_head = QHBoxLayout()
        self.lbl_pic_sl_title = QLabel()
        self.lbl_pic_sl_title.setStyleSheet("font-weight: 700; font-size: 12px; border: none;")
        self.btn_pic_reset = QPushButton("Reset")
        self.btn_pic_reset.setFixedHeight(24)
        self.btn_pic_reset.clicked.connect(self._reset_sliders)
        psl_head.addWidget(self.lbl_pic_sl_title)
        psl_head.addStretch(1)
        psl_head.addWidget(self.btn_pic_reset)
        psl_lay.addLayout(psl_head)

        self.pic_sliders: dict[str, QSlider] = {}
        self.pic_slider_labels: dict[str, QLabel] = {}
        for key, lo, hi, val in [
            ("brightness", -60, 60, 0),
            ("sharpen", 0, 100, 0),
            ("contrast", -50, 80, 0),
            ("shadow_removal", 0, 100, 0),
            ("white_point", 0, 100, 0),
        ]:
            row_s = QHBoxLayout()
            row_s.setSpacing(8)
            lbl = QLabel()
            lbl.setFixedWidth(150)
            lbl.setStyleSheet("font-size: 11.5px; border: none;")
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(lo, hi)
            sl.setValue(val)
            sl.valueChanged.connect(lambda _v, k=key: self._on_pic_slider_changed(k))
            sl.sliderReleased.connect(self._apply_current_enhancement)
            self.pic_sliders[key] = sl
            self.pic_slider_labels[key] = lbl
            row_s.addWidget(lbl)
            row_s.addWidget(sl, 1)
            psl_lay.addLayout(row_s)
        pic_lay.addWidget(pic_sl_box)

        pic_act = QHBoxLayout()
        pic_act.setSpacing(6)
        self.btn_pic_save_img = QPushButton()
        self.btn_pic_save_img.setObjectName("PrimaryBtn")
        self.btn_pic_save_img.setFixedHeight(32)
        self.btn_pic_save_img.clicked.connect(self.export_image_requested.emit)
        self.btn_pic_word = QPushButton()
        self.btn_pic_word.setFixedHeight(32)
        self.btn_pic_word.clicked.connect(self.export_word_requested.emit)
        self.btn_pic_pdf = QPushButton()
        self.btn_pic_pdf.setFixedHeight(32)
        self.btn_pic_pdf.clicked.connect(self.export_pdf_requested.emit)
        pic_act.addWidget(self.btn_pic_save_img, 2)
        pic_act.addWidget(self.btn_pic_word, 1)
        pic_act.addWidget(self.btn_pic_pdf, 1)
        pic_lay.addLayout(pic_act)

        self.right_stack.addWidget(ocr_page_w)  # 0
        self.right_stack.addWidget(pic_page_w)  # 1
        right_lay.addWidget(self.right_stack, 1)

        self.splitter.addWidget(left_pane)
        self.splitter.addWidget(right_pane)
        self.splitter.setSizes([580, 440])
        root.addWidget(self.splitter, 1)

        self.i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()

    def retranslate(self) -> None:
        t = self.i18n.t
        self._preset_btns["original"].setText(t("preset_original"))
        self._preset_btns["white_paper"].setText(f"✨ {t('preset_white_paper')}")
        self._preset_btns["magic_color"].setText(f"🎨 {t('preset_magic')}")
        self._preset_btns["grayscale"].setText(t("preset_grayscale"))
        self._preset_btns["bw"].setText(t("preset_bw"))
        self.btn_persp.setText(f"📐 {t('btn_crop_perspective')}")
        self.btn_rot_l.setText(f"↺ {t('btn_rotate_l')}")
        self.btn_rot_r.setText(f"↻ {t('btn_rotate_r')}")
        self.btn_deskew.setText(t("btn_deskew"))
        self.btn_roi.setText(f"⬚ {t('btn_roi')}")
        self.lbl_paper.setText(t("lbl_paper_size"))
        self._refresh_slider_labels()
        self.btn_add_page.setText(t("btn_add_page"))
        self.btn_rem_page.setText(t("btn_remove_page"))
        self.lbl_text_title.setText(t("lbl_recognized_text"))
        self.btn_clean.setText(f"🧹 {t('btn_clean_text')}")
        self.btn_find_toggle.setText(f"🔍 {t('btn_find')}")
        self.btn_copy_all.setText(f"📋 {t('btn_copy_all')}")
        self.btn_exp_word.setText(f"📝 {t('btn_export_word')}")
        self.btn_exp_pdf.setText(f"📄 {t('btn_export_pdf')}")
        self.btn_exp_txt.setText(t("btn_export_txt"))
        self.lbl_pic_hint.setText(t("pic_mode_hint"))
        self.lbl_pic_sl_title.setText(f"🎚 {t('pic_mode_title')}")
        self.btn_pic_save_img.setText(f"🖼 {t('btn_export_image')}")
        self.btn_pic_word.setText(f"📝 {t('btn_export_word')}")
        self.btn_pic_pdf.setText(f"📄 {t('btn_export_pdf')}")

    def _refresh_slider_labels(self) -> None:
        t = self.i18n.t
        names = {
            "brightness": t("lbl_brightness"),
            "contrast": t("lbl_contrast"),
            "sharpen": t("lbl_sharpen"),
            "shadow_removal": t("lbl_shadow"),
            "white_point": t("lbl_whitepoint"),
        }
        for k, base_lbl in names.items():
            val = int(self.sliders[k].value())
            sign = "+" if val > 0 and k in ("brightness", "contrast") else ""
            txt = f"{base_lbl} ({sign}{val})"
            self.slider_labels[k].setText(txt)
            if k in self.pic_slider_labels:
                self.pic_slider_labels[k].setText(txt)

    # ---- Page Management ----
    def clear_pages(self) -> None:
        self.pages.clear()
        self._rebuild_page_list(select_idx=-1)

    def set_loaded_pages(self, pages: list[DocumentPage]) -> None:
        self.pages = list(pages)
        self._rebuild_page_list(select_idx=0 if self.pages else -1)

    def set_pages(
        self,
        raw_images: list[np.ndarray],
        preset: str = "original",
        base_name: str = "Document",
        paper_spec: str = "Auto",
        orientation: str = "auto",
        custom_mm: Optional[tuple[float, float]] = None,
    ) -> None:
        self.pages.clear()
        for idx, bgr in enumerate(raw_images):
            params = EnhancementParams(preset=preset)
            enh = enhance_document(bgr, params)
            self.pages.append(
                DocumentPage(
                    raw_bgr=bgr.copy(),
                    enhanced_bgr=enh,
                    params=params,
                    name=f"{base_name} #{idx + 1}",
                    paper_spec=paper_spec,
                    orientation=orientation,
                    custom_mm=custom_mm,
                )
            )
        self._rebuild_page_list(select_idx=0 if self.pages else -1)

    def append_pages(
        self,
        raw_images: list[np.ndarray],
        preset: str = "original",
        base_name: str = "Page",
        paper_spec: str = "Auto",
        orientation: str = "auto",
        custom_mm: Optional[tuple[float, float]] = None,
    ) -> None:
        start_idx = len(self.pages)
        for offset, bgr in enumerate(raw_images):
            params = EnhancementParams(preset=preset)
            enh = enhance_document(bgr, params)
            self.pages.append(
                DocumentPage(
                    raw_bgr=bgr.copy(),
                    enhanced_bgr=enh,
                    params=params,
                    name=f"{base_name} #{start_idx + offset + 1}",
                    paper_spec=paper_spec,
                    orientation=orientation,
                    custom_mm=custom_mm,
                )
            )
        self._rebuild_page_list(select_idx=start_idx if raw_images else self.current_page_idx)

    def remove_current_page(self) -> None:
        self.remove_page_at(self.current_page_idx)

    def remove_page_at(self, idx: int) -> None:
        if 0 <= idx < len(self.pages):
            self.pages.pop(idx)
            new_idx = min(self.current_page_idx, len(self.pages) - 1)
            self._rebuild_page_list(select_idx=new_idx)

    def reorder_pages(self, from_idx: int, to_idx: int) -> None:
        if not (0 <= from_idx < len(self.pages) and 0 <= to_idx < len(self.pages)):
            return
        pg = self.pages.pop(from_idx)
        self.pages.insert(to_idx, pg)
        self._rebuild_page_list(select_idx=to_idx)

    def select_next_page(self, delta: int = 1) -> None:
        if not self.pages:
            return
        nxt = (self.current_page_idx + delta) % len(self.pages)
        self._on_page_selected(nxt)
        self.page_tab_bar.set_current_index(nxt, emit_signal=False)

    def _on_page_tab_action(self, action: str, idx: int) -> None:
        if not (0 <= idx < len(self.pages)):
            return
        if action == "duplicate":
            src = self.pages[idx]
            dup = DocumentPage(
                raw_bgr=src.raw_bgr.copy(),
                enhanced_bgr=src.enhanced_bgr.copy(),
                params=EnhancementParams(**src.params.__dict__),
                name=f"{src.name} (Copy)",
            )
            self.pages.insert(idx + 1, dup)
            self._rebuild_page_list(select_idx=idx + 1)
        elif action == "rotate":
            self._on_page_selected(idx)
            self._rotate_page(90)
            self._rebuild_page_list(select_idx=idx)
        elif action == "recrop":
            self.perspective_reopen_requested.emit(idx)
        elif action == "remove":
            self.remove_page_at(idx)

    def current_page(self) -> Optional[DocumentPage]:
        if 0 <= self.current_page_idx < len(self.pages):
            return self.pages[self.current_page_idx]
        return None

    def replace_current_raw_image(
        self,
        new_raw: np.ndarray,
        preset: Optional[str] = None,
        paper_spec: Optional[str] = None,
        orientation: Optional[str] = None,
        custom_mm: Optional[tuple[float, float]] = None,
    ) -> None:
        pg = self.current_page()
        if pg is None:
            return
        pg.raw_bgr = new_raw.copy()
        if preset is not None:
            pg.params.preset = preset
        if paper_spec is not None:
            pg.paper_spec = paper_spec
        if orientation is not None:
            pg.orientation = orientation
        if custom_mm is not None:
            pg.custom_mm = custom_mm
        pg.enhanced_bgr = enhance_document(pg.raw_bgr, pg.params)
        pg.ocr_result = None
        self._refresh_current_page_ui(reset_zoom=True)

    def set_ocr_result_for_page(self, page_idx: int, result: OCRResult) -> None:
        if 0 <= page_idx < len(self.pages):
            pg = self.pages[page_idx]
            pg.ocr_result = result
            pg.edited_text = result.full_text
            if page_idx == self.current_page_idx:
                self._refresh_current_page_ui(reset_zoom=False)

    def get_all_text(self) -> str:
        """Return combined text across all loaded pages (or active editor text for single page)."""
        if not self.pages:
            return self.text_edit.toPlainText()
        if len(self.pages) == 1:
            return self.text_edit.toPlainText()
        chunks = [pg.edited_text for pg in self.pages if pg.edited_text.strip()]
        return "\n\n--- Page Break ---\n\n".join(chunks)

    def _rebuild_page_list(self, select_idx: int) -> None:
        meta_items: list[tuple[str, Optional[np.ndarray], str]] = []
        for idx, pg in enumerate(self.pages):
            if pg.ocr_result is None:
                st = "unscanned"
            elif pg.ocr_result.low_conf_count > 0:
                st = "review"
            else:
                st = "scanned"
            meta_items.append((f"Page {idx + 1}", pg.enhanced_bgr, st))

        self.page_tab_bar.set_pages_metadata(meta_items, active_idx=select_idx)
        if 0 <= select_idx < len(self.pages):
            self.current_page_idx = select_idx
            self._refresh_current_page_ui(reset_zoom=True)
            self.page_changed.emit(select_idx)
        else:
            self.current_page_idx = -1
            self.canvas.set_image(None)
            self._set_editor_text("")
            self._rebuild_diff_bar([])

    def _on_page_selected(self, row: int) -> None:
        if 0 <= row < len(self.pages) and row != self.current_page_idx:
            self.current_page_idx = row
            self._refresh_current_page_ui(reset_zoom=True)
            self.page_changed.emit(row)

    def _refresh_current_page_ui(self, reset_zoom: bool) -> None:
        pg = self.current_page()
        if pg is None:
            return
        self._update_preset_chips(pg.params.preset)
        self._sync_sliders_from_params(pg.params)
        self._sync_paper_combo(pg.paper_spec)
        self.word_ribbon.sync_paper_size(pg.paper_spec)
        self.canvas.set_ocr_result(pg.ocr_result, overlay_level="words" if (pg.ocr_result and pg.scan_mode == "ocr") else "none")
        self.canvas.set_image(pg.enhanced_bgr, reset_zoom=reset_zoom)

        is_pic = pg.scan_mode == "picture"
        self.right_stack.setCurrentIndex(1 if is_pic else 0)
        self.btn_compare.setVisible(not is_pic)
        self.btn_clean.setVisible(not is_pic)
        self.btn_find_toggle.setVisible(not is_pic)
        if is_pic:
            self._update_picture_preview(pg.enhanced_bgr)
        else:
            if pg.ocr_result is not None and pg.ocr_result.structured_page is not None:
                self._set_editor_structured_html(pg.ocr_result.structured_page)
            else:
                self._set_editor_text(pg.edited_text)
            self._apply_text_highlights(pg.ocr_result)
            self._rebuild_diff_bar(pg.ocr_result.memory_diffs if pg.ocr_result else [])

    def set_scan_mode_for_current_page(self, mode: str) -> None:
        pg = self.current_page()
        if pg is None:
            return
        pg.scan_mode = "picture" if mode == "picture" else "ocr"
        self._refresh_current_page_ui(reset_zoom=False)

    def _update_picture_preview(self, bgr: np.ndarray) -> None:
        from PySide6.QtGui import QPixmap
        qimg = bgr_to_qimage(bgr)
        pix = QPixmap.fromImage(qimg)
        target_w = max(280, self.pic_preview_label.width() - 12)
        target_h = max(200, self.pic_preview_label.height() - 12)
        self.pic_preview_label.setPixmap(
            pix.scaled(target_w, target_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        )

    def _on_ribbon_page_size_changed(self, spec: str) -> None:
        self._sync_paper_combo(spec)
        pg = self.current_page()
        if pg is not None:
            pg.paper_spec = spec
            self.paper_spec_changed.emit(spec)

    def _on_ribbon_orientation_changed(self, orient: str) -> None:
        pg = self.current_page()
        if pg is not None:
            pg.orientation = orient
            self.document_modified.emit()

    def _on_ribbon_margins_changed(self, top_cm: float, bot_cm: float, left_cm: float, right_cm: float) -> None:
        pg = self.current_page()
        if pg is not None and pg.ocr_result is not None and pg.ocr_result.structured_page is not None:
            sp = pg.ocr_result.structured_page
            pt_per_cm = 28.3465
            sp.margin_top_pt = round(top_cm * pt_per_cm, 1)
            sp.margin_bottom_pt = round(bot_cm * pt_per_cm, 1)
            sp.margin_left_pt = round(left_cm * pt_per_cm, 1)
            sp.margin_right_pt = round(right_cm * pt_per_cm, 1)
            self.document_modified.emit()

    def _sync_paper_combo(self, paper_spec: str) -> None:
        idx = self.combo_paper.findData(paper_spec)
        if idx < 0:
            idx = 0
        self.combo_paper.blockSignals(True)
        self.combo_paper.setCurrentIndex(idx)
        self.combo_paper.blockSignals(False)

    def _on_paper_combo_changed(self, idx: int) -> None:
        spec = str(self.combo_paper.itemData(idx) or "Auto")
        pg = self.current_page()
        if pg is not None:
            pg.paper_spec = spec
            self.paper_spec_changed.emit(spec)

    # ---- White-Paper Clarification Controls ----
    def _update_preset_chips(self, preset: str) -> None:
        for k, b in self._preset_btns.items():
            b.setProperty("active", k == preset)
            b.style().unpolish(b)
            b.style().polish(b)

    def _sync_sliders_from_params(self, p: EnhancementParams) -> None:
        mapping = {
            "brightness": p.brightness,
            "contrast": p.contrast,
            "sharpen": p.sharpen,
            "shadow_removal": p.shadow_removal,
            "white_point": p.white_point,
        }
        for k, val in mapping.items():
            sl = self.sliders[k]
            sl.blockSignals(True)
            sl.setValue(int(val))
            sl.blockSignals(False)
            if k in self.pic_sliders:
                psl = self.pic_sliders[k]
                psl.blockSignals(True)
                psl.setValue(int(val))
                psl.blockSignals(False)
        self._refresh_slider_labels()

    def _select_preset(self, preset: str) -> None:
        pg = self.current_page()
        if pg is None:
            return
        pg.params.preset = preset
        self._update_preset_chips(preset)
        self._apply_current_enhancement()

    def _toggle_sliders(self, checked: bool) -> None:
        self.slider_panel.setVisible(checked)

    def _on_slider_changed(self, key: str) -> None:
        pg = self.current_page()
        if pg is None:
            return
        val = int(self.sliders[key].value())
        setattr(pg.params, key, val)
        if key in self.pic_sliders:
            self.pic_sliders[key].blockSignals(True)
            self.pic_sliders[key].setValue(val)
            self.pic_sliders[key].blockSignals(False)
        self._refresh_slider_labels()
        self._preview_timer.start()
        self._debounce_timer.start()

    def _on_pic_slider_changed(self, key: str) -> None:
        pg = self.current_page()
        if pg is None:
            return
        val = int(self.pic_sliders[key].value())
        setattr(pg.params, key, val)
        self.sliders[key].blockSignals(True)
        self.sliders[key].setValue(val)
        self.sliders[key].blockSignals(False)
        self._refresh_slider_labels()
        self._preview_timer.start()
        self._debounce_timer.start()

    def _apply_fast_preview_enhancement(self) -> None:
        pg = self.current_page()
        if pg is None:
            return
        preview = enhance_document(pg.raw_bgr, pg.params, max_preview_dim=1100)
        self.canvas.set_image(preview, reset_zoom=False)
        if pg.scan_mode == "picture":
            self._update_picture_preview(preview)

    def _reset_sliders(self) -> None:
        pg = self.current_page()
        if pg is None:
            return
        pg.params.brightness = 0
        pg.params.contrast = 0
        pg.params.sharpen = 0
        pg.params.shadow_removal = 0
        pg.params.white_point = 0
        self._sync_sliders_from_params(pg.params)
        self._apply_current_enhancement()

    def _rotate_page(self, delta_deg: int) -> None:
        pg = self.current_page()
        if pg is None:
            return
        pg.params.rotation = (pg.params.rotation + delta_deg) % 360
        self._apply_current_enhancement(reset_zoom=True)

    def _toggle_deskew(self) -> None:
        pg = self.current_page()
        if pg is None:
            return
        pg.params.deskew = not pg.params.deskew
        self._apply_current_enhancement(reset_zoom=False)

    def _on_reopen_persp(self) -> None:
        if self.current_page_idx >= 0:
            self.perspective_reopen_requested.emit(self.current_page_idx)

    def _apply_current_enhancement(self, reset_zoom: bool = False) -> None:
        pg = self.current_page()
        if pg is None:
            return
        pg.enhanced_bgr = enhance_document(pg.raw_bgr, pg.params)
        self.canvas.set_image(pg.enhanced_bgr, reset_zoom=reset_zoom)
        if pg.scan_mode == "picture":
            self._update_picture_preview(pg.enhanced_bgr)

    # ---- Text Editor, Sync Highlight, Memory Diff Undo, Copy All ----
    def _set_editor_text(self, text: str) -> None:
        self._syncing_text = True
        self.text_edit.setPlainText(text)
        self._syncing_text = False

    def _register_inline_qimage(self, resource_key: str, png_b64: str) -> tuple[int, int]:
        """Decode base64 PNG (preserving alpha) and register it on text_edit's QTextDocument."""
        raw = base64.b64decode(png_b64)
        qimg = QImage.fromData(raw, "PNG")
        if qimg.isNull():
            return (0, 0)
        self.text_edit.document().addResource(
            QTextDocument.ResourceType.ImageResource,
            QUrl(resource_key),
            qimg,
        )
        return (qimg.width(), qimg.height())

    def _structured_page_to_html(self, sp: StructuredPage, register_resources: bool = True) -> str:
        parts: list[str] = ["<html><body>"]
        for blk_idx, blk in enumerate(sp.blocks):
            if isinstance(blk, FigureBlock) and blk.image_png_b64:
                fig_mid = blk.x_pt + blk.w_pt * 0.5
                if abs(fig_mid - sp.width_pt * 0.5) < 40.0:
                    align = "center"
                elif fig_mid > sp.width_pt * 0.62:
                    align = "right"
                else:
                    align = "left"
                res_key = f"psfig://figure/{blk_idx}"
                disp_w = max(56, min(280, int(round(blk.w_pt * 1.15))))
                if register_resources:
                    self._register_inline_qimage(res_key, blk.image_png_b64)
                    img_src = res_key
                else:
                    img_src = f"data:image/png;base64,{blk.image_png_b64}"
                parts.append(
                    f"<p style='text-align:{align}; margin:6px 0;'>"
                    f"<a href='{res_key}'><img src='{img_src}' width='{disp_w}'/></a>"
                    f"</p>"
                )
            elif isinstance(blk, RuleBlock):
                bstyle = "double" if blk.style == "double" else "solid"
                parts.append(f"<hr style='border:0; border-top:{max(1, int(round(blk.thickness_pt)))}px {bstyle} {blk.color_hex}; margin:6px 0;'/>")
            elif isinstance(blk, ParagraphBlock):
                align = blk.alignment if blk.alignment in ("left", "center", "right", "justify") else "left"
                spans: list[str] = []
                for l_idx, ln in enumerate(blk.lines):
                    if l_idx > 0:
                        spans.append("<br/>")
                    for r_idx, r in enumerate(ln.runs):
                        if r_idx > 0:
                            spans.append("&nbsp;&nbsp;&nbsp;&nbsp;" if r.tab_before else " ")
                        style = f"font-family:'{r.font_family}',serif; font-size:{max(7, int(round(r.font_size_pt)))}pt; color:{r.color_hex};"
                        if r.bold:
                            style += " font-weight:700;"
                        if r.italic:
                            style += " font-style:italic;"
                        if r.underline and r.strikethrough:
                            style += " text-decoration:underline line-through;"
                        elif r.underline:
                            style += " text-decoration:underline;"
                        elif r.strikethrough:
                            style += " text-decoration:line-through;"
                        spans.append(f"<span style=\"{style}\">{html.escape(r.text)}</span>")
                t_ind = f" text-indent:{int(round(blk.first_line_indent_pt))}pt;" if abs(blk.first_line_indent_pt) >= 4.0 else ""
                lh_pct = int(round(max(1.0, min(2.5, blk.line_spacing_mult)) * 100))
                parts.append(
                    f"<p style='text-align:{align}; margin-top:{int(round(blk.space_before_pt))}pt; "
                    f"margin-bottom:{int(round(blk.space_after_pt))}pt; margin-left:{int(round(blk.left_indent_pt))}pt;"
                    f"{t_ind} line-height:{lh_pct}%;'>{''.join(spans)}</p>"
                )
            elif isinstance(blk, StructuredTableBlock) and blk.num_rows > 0 and blk.num_cols > 0:
                bdr = "1px solid #374151" if blk.has_visible_borders else "none"
                parts.append(f"<table cellspacing='0' cellpadding='4' style='border-collapse:collapse; width:100%; margin:6px 0; border:{bdr};'>")
                grid: dict[tuple[int, int], Any] = {(c.row, c.col): c for c in blk.cells}
                total_cw = max(1.0, sum(blk.col_widths_pt) if blk.col_widths_pt else float(blk.num_cols))
                for r in range(blk.num_rows):
                    parts.append("<tr>")
                    for c in range(blk.num_cols):
                        cell = grid.get((r, c))
                        if cell is None:
                            continue
                        bg = f"background:{cell.bg_color_hex};" if cell.bg_color_hex else ""
                        w_pct = ""
                        if blk.col_widths_pt and c < len(blk.col_widths_pt):
                            span_w = sum(blk.col_widths_pt[c : min(len(blk.col_widths_pt), c + max(1, cell.colspan))])
                            w_pct = f" width:{max(5, int(round((span_w / total_cw) * 100)))}%;"
                        if cell.is_signature_image and cell.image_png_b64:
                            res_key = f"psfig://cell/{blk_idx}/{cell.row}/{cell.col}"
                            disp_w = max(44, min(140, int(round(cell.w_pt))))
                            if register_resources:
                                self._register_inline_qimage(res_key, cell.image_png_b64)
                                img_src = res_key
                            else:
                                img_src = f"data:image/png;base64,{cell.image_png_b64}"
                            inner = f"<a href='{res_key}'><img src='{img_src}' width='{disp_w}'/></a>"
                        else:
                            c_run = cell.runs[0] if cell.runs else None
                            c_style = ""
                            if c_run is not None:
                                c_style = f"font-family:'{c_run.font_family}',serif; font-size:{max(7, int(round(c_run.font_size_pt)))}pt; color:{c_run.color_hex};"
                                if c_run.bold:
                                    c_style += " font-weight:700;"
                                if c_run.italic:
                                    c_style += " font-style:italic;"
                            inner = f"<span style=\"{c_style}\">{html.escape(cell.text or '')}</span>" if c_style else html.escape(cell.text or "")
                        parts.append(
                            f"<td rowspan='{cell.rowspan}' colspan='{cell.colspan}' style='border:{bdr}; text-align:{cell.alignment}; {w_pct} {bg}'>"
                            f"{inner}</td>"
                        )
                    parts.append("</tr>")
                parts.append("</table>")
        parts.append("</body></html>")
        return "".join(parts)

    def _set_editor_structured_html(self, sp: StructuredPage) -> None:
        self._syncing_text = True
        self.text_edit.setHtml(self._structured_page_to_html(sp, register_resources=True))
        self._syncing_text = False

    # ---- Right-Click 6-Level Background Removal (0%–100%) on Inline Non-OCR Images ----
    def _find_image_owner(self, resource_key: str) -> Any:
        pg = self.current_page()
        if pg is None or pg.ocr_result is None or pg.ocr_result.structured_page is None:
            return None
        sp = pg.ocr_result.structured_page
        parts = resource_key.replace("psfig://", "").split("/")
        if len(parts) == 2 and parts[0] == "figure":
            bidx = int(parts[1])
            if 0 <= bidx < len(sp.blocks) and isinstance(sp.blocks[bidx], FigureBlock):
                return sp.blocks[bidx]
        elif len(parts) == 4 and parts[0] == "cell":
            bidx, rr, cc = int(parts[1]), int(parts[2]), int(parts[3])
            if 0 <= bidx < len(sp.blocks) and isinstance(sp.blocks[bidx], StructuredTableBlock):
                for cell in sp.blocks[bidx].cells:
                    if cell.row == rr and cell.col == cc:
                        return cell
        return None

    def _on_inline_image_right_clicked(self, resource_key: str, global_pos: QPoint) -> None:
        owner = self._find_image_owner(resource_key)
        if owner is None:
            return
        self._active_bg_img_key = resource_key
        cur_strength = int(getattr(owner, "bg_remove_strength", 60))
        self.bg_remove_popup.popup_at(global_pos, current_strength=cur_strength)

    def _on_bg_strength_selected(self, strength: int) -> None:
        if self._active_bg_img_key:
            self.apply_bg_remove_strength_to_key(self._active_bg_img_key, strength)

    def apply_bg_remove_strength_to_key(self, resource_key: str, strength: int) -> bool:
        """Reprocess a FigureBlock or signature cell with chosen 0%–100% strength and refresh editor live."""
        owner = self._find_image_owner(resource_key)
        pg = self.current_page()
        if owner is None or pg is None or pg.ocr_result is None or pg.ocr_result.structured_page is None:
            return False
        raw_b64 = getattr(owner, "raw_image_png_b64", "") or getattr(owner, "image_png_b64", "")
        if not raw_b64:
            return False
        if not getattr(owner, "raw_image_png_b64", ""):
            owner.raw_image_png_b64 = raw_b64
        owner.image_png_b64 = reprocess_figure_background(raw_b64, int(strength))
        owner.bg_remove_strength = int(strength)
        self._set_editor_structured_html(pg.ocr_result.structured_page)
        self.document_modified.emit()
        return True

    def copy_with_formatting(self) -> None:
        """Copy rich formatted HTML + plain text to clipboard so pasting into MS Word keeps styling & tables."""
        mime = QMimeData()
        pg = self.current_page()
        if pg is not None and pg.ocr_result is not None and pg.ocr_result.structured_page is not None:
            mime.setHtml(self._structured_page_to_html(pg.ocr_result.structured_page, register_resources=False))
        else:
            mime.setHtml(self.text_edit.toHtml())
        mime.setText(self.get_all_text())
        QGuiApplication.clipboard().setMimeData(mime)
        self.btn_copy_rich.setText("✓ Rich Copied!")
        QTimer.singleShot(1600, lambda: self.btn_copy_rich.setText("✨ Copy Rich"))

    def _on_text_edited(self) -> None:
        if self._syncing_text:
            return
        pg = self.current_page()
        if pg is not None:
            pg.edited_text = self.text_edit.toPlainText()
        self.text_changed_by_user.emit()

    def _on_text_cursor_moved(self) -> None:
        if self._syncing_text:
            return
        pos = self.text_edit.textCursor().position()
        self.canvas.highlight_word_by_offset(pos)

    def _on_canvas_box_clicked(self, payload: dict[str, Any]) -> None:
        if "text_start" in payload and "text_end" in payload:
            s, e = int(payload["text_start"]), int(payload["text_end"])
            cur = self.text_edit.textCursor()
            doc_len = len(self.text_edit.toPlainText())
            if 0 <= s <= e <= doc_len:
                self._syncing_text = True
                cur.setPosition(s)
                cur.setPosition(e, QTextCursor.MoveMode.KeepAnchor)
                self.text_edit.setTextCursor(cur)
                self.text_edit.ensureCursorVisible()
                self._syncing_text = False

    def _apply_text_highlights(self, result: Optional[OCRResult]) -> None:
        if result is None:
            return
        selections: list[QTextEdit.ExtraSelection] = []
        doc_len = len(self.text_edit.toPlainText())
        for wb in result.words:
            if wb.text_end > doc_len or wb.text_start >= wb.text_end:
                continue
            if wb.adapted_by_memory:
                sel = QTextEdit.ExtraSelection()
                fmt = QTextCharFormat()
                fmt.setUnderlineColor(QColor("#0A66FF"))
                fmt.setUnderlineStyle(QTextCharFormat.UnderlineStyle.DotLine)
                fmt.setBackground(QColor(10, 102, 255, 22))
                sel.format = fmt
                c = self.text_edit.textCursor()
                c.setPosition(wb.text_start)
                c.setPosition(wb.text_end, QTextCursor.MoveMode.KeepAnchor)
                sel.cursor = c
                selections.append(sel)
            elif wb.confidence < 0.72:
                sel = QTextEdit.ExtraSelection()
                fmt = QTextCharFormat()
                fmt.setBackground(QColor(251, 191, 36, 55))
                sel.format = fmt
                c = self.text_edit.textCursor()
                c.setPosition(wb.text_start)
                c.setPosition(wb.text_end, QTextCursor.MoveMode.KeepAnchor)
                sel.cursor = c
                selections.append(sel)
        self.text_edit.setExtraSelections(selections)

    def _rebuild_diff_bar(self, diffs: list[MemoryDiffItem]) -> None:
        while self.diff_lay.count():
            item = self.diff_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        active_diffs = [d for d in diffs if not d.undone]
        if not active_diffs:
            self.diff_bar.hide()
            return
        lbl = QLabel(f"🧠 Memory adapted ({len(active_diffs)}):")
        lbl.setStyleSheet("font-size: 11px; font-weight: 600; color: #1D4ED8; border: none; background: transparent;")
        self.diff_lay.addWidget(lbl)
        for d in active_diffs[:5]:
            chip = QPushButton(f"{d.original_text} → {d.adapted_text}  ✕Undo")
            chip.setObjectName("PresetChip")
            chip.setStyleSheet("font-size: 11px; padding: 2px 8px;")
            chip.clicked.connect(lambda checked=False, diff=d: self._undo_memory_diff(diff))
            self.diff_lay.addWidget(chip)
        self.diff_lay.addStretch(1)
        self.diff_bar.show()

    def _undo_memory_diff(self, diff: MemoryDiffItem) -> None:
        pg = self.current_page()
        if pg is None or pg.ocr_result is None:
            return
        diff.undone = True
        cur_txt = self.text_edit.toPlainText()
        if diff.adapted_text and diff.adapted_text in cur_txt:
            new_txt = cur_txt.replace(diff.adapted_text, diff.original_text, 1)
            pg.edited_text = new_txt
            self._set_editor_text(new_txt)
        if 0 <= diff.word_idx_global < len(pg.ocr_result.words):
            wb = pg.ocr_result.words[diff.word_idx_global]
            wb.text = diff.original_text
            wb.adapted_by_memory = False
        self._rebuild_diff_bar(pg.ocr_result.memory_diffs)
        self.canvas.set_ocr_result(pg.ocr_result, overlay_level="words")

    def _clean_text(self) -> None:
        cleaned = clean_ocr_text(self.text_edit.toPlainText())
        pg = self.current_page()
        if pg is not None:
            pg.edited_text = cleaned
        self._set_editor_text(cleaned)
        self.text_changed_by_user.emit()

    def _toggle_find_bar(self, checked: bool) -> None:
        self.find_bar.setVisible(checked)
        if checked:
            self.edit_find.setFocus()

    def _replace_all(self) -> None:
        needle = self.edit_find.text()
        if not needle:
            return
        repl = self.edit_replace.text()
        updated = self.text_edit.toPlainText().replace(needle, repl)
        pg = self.current_page()
        if pg is not None:
            pg.edited_text = updated
        self._set_editor_text(updated)
        self.text_changed_by_user.emit()

    def copy_all_text(self) -> None:
        txt = self.get_all_text()
        QGuiApplication.clipboard().setText(txt)
        self.btn_copy_all.setText(f"✓ {self.i18n.t('btn_copied')}")
        QTimer.singleShot(1600, lambda: self.btn_copy_all.setText(f"📋 {self.i18n.t('btn_copy_all')}"))

    def highlight_search(self, query: str) -> None:
        if not query.strip():
            pg = self.current_page()
            self._apply_text_highlights(pg.ocr_result if pg else None)
            return
        self.text_edit.find(query)
