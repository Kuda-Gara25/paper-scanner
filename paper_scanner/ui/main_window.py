"""Paper Scanner Main Window: Frameless Windows 11 Snappable Window, macOS Finder Sidebar & Toolbar, Background OCR Workers, Global Hotkey, Tray, and Full Author Mode Integration."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import sys
import uuid
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PySide6.QtCore import QByteArray, QPoint, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QGuiApplication,
    QIcon,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPen,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from paper_scanner import __app_name__
from paper_scanner.config import AppConfig
from paper_scanner.core.adaptive_memory import AdaptiveMemoryStore
from paper_scanner.core.exporters import export_to_image, export_to_pdf, export_to_txt, export_to_word
from paper_scanner.core.image_ops import (
    EnhancementParams,
    enhance_document,
    load_image_bgr,
    load_pdf_pages_bgr,
    qimage_to_bgr,
)
from paper_scanner.core.ocr_engine import HybridOCREngine, OCRResult
from paper_scanner.core.storage import AutoSaveManager, HistoryEntry, HistoryStore
from paper_scanner.core.watch_folder import WatchFolderService
from paper_scanner.i18n import I18nManager
from paper_scanner.paths import get_assets_dir
from paper_scanner.ui.theme import get_stylesheet
from paper_scanner.ui.titlebar import FinderTitleBar
from paper_scanner.ui.views.author_mode_view import AuthorModeView
from paper_scanner.ui.views.batch_history_view import BatchHistoryView
from paper_scanner.ui.views.memory_bank_view import MemoryBankView
from paper_scanner.ui.views.scanner_view import DocumentPage, ScannerView
from paper_scanner.ui.views.settings_view import SettingsView
from paper_scanner.ui.widgets.fidelity_dialog import FidelityCompareDialog
from paper_scanner.ui.widgets.hover_info import HoverInfoManager
from paper_scanner.ui.widgets.inline_assist_popup import InlineAIAssistPopup
from paper_scanner.ui.widgets.pdf_export_dialog import SmartPdfExportDialog
from paper_scanner.ui.widgets.perspective_dialog import PerspectivePreviewDialog
from paper_scanner.ui.widgets.snipping_overlay import ScreenSnippingOverlay
from paper_scanner.ui.win_effects import apply_windows_rounded_corners

WM_NCHITTEST = 0x0084
WM_HOTKEY = 0x0312
HOTKEY_ID_SNIP = 9001


class _CornerResizeGrip(QWidget):
    """Dedicated bottom-right custom window resize handle (auto-hidden when maximized)."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("CornerResizeGrip")
        self.setFixedSize(18, 18)
        self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        self._dark = False
        self._dragging = False
        self._drag_origin_global = QPoint()
        self._start_w = 0
        self._start_h = 0

    def set_dark(self, dark: bool) -> None:
        self._dark = dark
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        col = QColor("#6B7280") if self._dark else QColor("#94A3B8")
        pen = QPen(col, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        # 3 crisp diagonal grip lines in bottom-right corner
        p.drawLine(14, 6, 6, 14)
        p.drawLine(14, 10, 10, 14)
        p.drawLine(14, 14, 14, 14)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            win = self.window()
            if win is not None and not win.isMaximized():
                wh = win.windowHandle()
                if wh is not None and hasattr(wh, "startSystemResize"):
                    if wh.startSystemResize(Qt.Edge.BottomEdge | Qt.Edge.RightEdge):
                        event.accept()
                        return
                self._dragging = True
                self._drag_origin_global = event.globalPosition().toPoint()
                self._start_w = win.width()
                self._start_h = win.height()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and (event.buttons() & Qt.MouseButton.LeftButton):
            win = self.window()
            if win is not None and not win.isMaximized():
                delta = event.globalPosition().toPoint() - self._drag_origin_global
                new_w = max(win.minimumWidth(), self._start_w + delta.x())
                new_h = max(win.minimumHeight(), self._start_h + delta.y())
                win.resize(new_w, new_h)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging = False
        super().mouseReleaseEvent(event)


class _OCRWorker(QThread):
    finished_result = Signal(int, object)  # (page_idx, OCRResult)
    progress_updated = Signal(int, str)  # (0..100, stage)
    failed = Signal(str)

    def __init__(
        self,
        engine: HybridOCREngine,
        bgr: np.ndarray,
        page_idx: int,
        mode: str,
        use_memory: bool,
        profile: str,
        threshold: float,
        doc_name: str,
        paper_spec: str = "Auto",
        orientation: str = "auto",
        custom_mm: Optional[tuple[float, float]] = None,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.bgr = bgr
        self.page_idx = page_idx
        self.mode = mode
        self.use_memory = use_memory
        self.profile = profile
        self.threshold = threshold
        self.doc_name = doc_name
        self.paper_spec = paper_spec
        self.orientation = orientation
        self.custom_mm = custom_mm

    def run(self) -> None:
        try:
            res = self.engine.scan_image(
                self.bgr,
                mode=self.mode,
                use_adaptive_memory=self.use_memory,
                profile=self.profile,
                capture_threshold=self.threshold,
                enqueue_low_conf=True,
                doc_name=self.doc_name,
                page_idx=self.page_idx,
                paper_spec=self.paper_spec,
                orientation=self.orientation,
                custom_mm=self.custom_mm,
                progress_cb=lambda pct, stage: self.progress_updated.emit(int(pct), str(stage)),
            )
            self.finished_result.emit(self.page_idx, res)
        except Exception as exc:
            self.failed.emit(str(exc))


class _BatchWorker(QThread):
    progress = Signal(int, int, str)
    finished_all = Signal(int)

    def __init__(
        self,
        engine: HybridOCREngine,
        history: HistoryStore,
        files: list[str],
        mode: str,
        use_memory: bool,
        profile: str,
        threshold: float,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.history = history
        self.files = files
        self.mode = mode
        self.use_memory = use_memory
        self.profile = profile
        self.threshold = threshold

    def run(self) -> None:
        done = 0
        total = len(self.files)
        for fp in self.files:
            p = Path(fp)
            self.progress.emit(done, total, f"Scanning {p.name}...")
            try:
                if p.suffix.lower() == ".pdf":
                    pages = load_pdf_pages_bgr(p)
                else:
                    pages = [load_image_bgr(p)]
                texts: list[str] = []
                for idx, bgr in enumerate(pages):
                    enh = enhance_document(bgr, EnhancementParams(preset="white_paper"))
                    res = self.engine.scan_image(
                        enh,
                        mode=self.mode,
                        use_adaptive_memory=self.use_memory,
                        profile=self.profile,
                        capture_threshold=self.threshold,
                        enqueue_low_conf=True,
                        doc_name=p.name,
                        page_idx=idx,
                    )
                    texts.append(res.full_text)
                self.history.add_entry(
                    title=p.name,
                    text_content="\n\n".join(texts),
                    preview_bgr=pages[0] if pages else None,
                    source_path=str(p),
                    page_count=len(pages),
                    ocr_mode=self.mode,
                )
            except Exception as exc:
                self.progress.emit(done, total, f"Error on {p.name}: {exc}")
            done += 1
            self.progress.emit(done, total, f"Completed {done}/{total}: {p.name}")
        self.finished_all.emit(done)


class MainWindow(QMainWindow):
    """Main desktop window combining macOS Finder aesthetics with Windows 11 top-right controls & snap."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        super().__init__()
        self.config = config or AppConfig.load()
        self.i18n = I18nManager(self.config.ui_language)
        self.memory = AdaptiveMemoryStore()
        self.history = HistoryStore()
        self.autosave = AutoSaveManager()
        self.engine = HybridOCREngine(
            memory_store=self.memory,
            custom_det_model=self.config.custom_det_model,
            custom_rec_model=self.config.custom_rec_model,
            custom_cls_model=self.config.custom_cls_model,
            custom_trocr_dir=self.config.custom_trocr_dir,
        )
        self.watch_service = WatchFolderService(self)
        self.watch_service.file_detected.connect(self._on_watch_file)

        self._ocr_worker: Optional[_OCRWorker] = None
        self._batch_worker: Optional[_BatchWorker] = None
        self._current_doc_name = "Untitled"
        self._session_doc_uid = f"doc_{uuid.uuid4().hex[:10]}"
        self._sidebar_history_entries: list[HistoryEntry] = []
        self._resize_margin = 6
        self._hotkey_registered = False

        # Frameless window with Windows 11 top-right Minimize/Maximize/Close controls
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
        )
        self.setWindowTitle(__app_name__)
        ico_p = get_assets_dir() / "paper_scanner.ico"
        if ico_p.exists():
            self.setWindowIcon(QIcon(str(ico_p)))
        self.resize(1320, 820)
        self.setMinimumSize(980, 640)
        self.setAcceptDrops(True)

        # Main outer container
        container = QWidget()
        container.setObjectName("MainContainer")
        outer_lay = QVBoxLayout(container)
        outer_lay.setContentsMargins(0, 0, 0, 0)
        outer_lay.setSpacing(0)

        # 1. Unified macOS Finder Top Toolbar + Windows 11 ─ □ ✕ controls at top-right
        self.titlebar = FinderTitleBar(self.i18n, self)
        self.titlebar.set_ocr_mode(self.config.ocr_mode)
        self.titlebar.set_theme_icon(self.config.theme)
        self.titlebar.open_clicked.connect(self.open_files_dialog)
        self.titlebar.snip_clicked.connect(self.start_screen_snip)
        self.titlebar.paste_clicked.connect(self.paste_from_clipboard)
        self.titlebar.camera_clicked.connect(self.capture_from_camera)
        self.titlebar.scan_clicked.connect(self.run_ocr_current_page)
        self.titlebar.scan_picture_clicked.connect(self.run_picture_scan_current_page)
        self.titlebar.ocr_mode_changed.connect(self._on_ocr_mode_changed)
        self.titlebar.search_changed.connect(self._on_global_search)
        self.titlebar.theme_toggle_clicked.connect(self.toggle_theme)
        self.titlebar.minimize_clicked.connect(self.showMinimized)
        self.titlebar.maximize_clicked.connect(self.toggle_maximize)
        self.titlebar.close_clicked.connect(self.close)
        outer_lay.addWidget(self.titlebar)

        # 2. Body: Left Finder Sidebar + Right Stacked Workspace
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        self.sidebar = self._build_sidebar()
        body.addWidget(self.sidebar)

        self.stack = QStackedWidget()
        self.scanner_view = ScannerView(self.i18n, self)
        self.batch_view = BatchHistoryView(self.i18n, self.history, self)
        self.author_view = AuthorModeView(self.i18n, self.memory, self)
        self.memory_view = MemoryBankView(self.i18n, self.memory, self)
        self.settings_view = SettingsView(self.config, self.i18n, self.memory, self)

        self.stack.addWidget(self.scanner_view)  # 0
        self.stack.addWidget(self.batch_view)    # 1
        self.stack.addWidget(self.author_view)   # 2
        self.stack.addWidget(self.memory_view)   # 3
        self.stack.addWidget(self.settings_view) # 4
        body.addWidget(self.stack, 1)
        outer_lay.addLayout(body, 1)

        # 3. Bottom Finder Info / Status Bar + Bottom-Right Custom Window Resize Grip
        self.status_bar_w = QWidget()
        self.status_bar_w.setObjectName("FinderStatusBar")
        self.status_bar_w.setFixedHeight(28)
        sb_lay = QHBoxLayout(self.status_bar_w)
        sb_lay.setContentsMargins(14, 0, 4, 0)
        sb_lay.setSpacing(12)

        self.lbl_status = QLabel()
        self.lbl_status.setObjectName("StatusText")
        self.lbl_res = QLabel("—")
        self.lbl_res.setObjectName("StatusText")
        self.lbl_counts = QLabel("0 words • 0 chars")
        self.lbl_counts.setObjectName("StatusText")
        self.btn_review_badge = QPushButton()
        self.btn_review_badge.setObjectName("ReviewBadgeBtn")
        self.btn_review_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_review_badge.clicked.connect(lambda: self.switch_nav(2))
        self.btn_review_badge.hide()

        self.corner_grip = _CornerResizeGrip(self)

        sb_lay.addWidget(self.lbl_status)
        sb_lay.addWidget(self.lbl_res)
        sb_lay.addWidget(self.lbl_counts)
        sb_lay.addStretch(1)
        sb_lay.addWidget(self.btn_review_badge)
        sb_lay.addWidget(self.corner_grip, 0, Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight)
        outer_lay.addWidget(self.status_bar_w)

        self.setCentralWidget(container)

        # Floating Helpers: Right-Click Inline AI Assist Popover & Screen Snipping Overlay
        self.assist_popup = InlineAIAssistPopup(self.i18n, self)
        self.assist_popup.teach_submitted.connect(self._on_inline_teach_submitted)
        self.assist_popup.mark_noise_requested.connect(self._on_inline_mark_noise)
        self.assist_popup.inspect_requested.connect(self._on_inline_inspect)

        self.snip_overlay = ScreenSnippingOverlay()
        self.snip_overlay.captured.connect(self._on_snip_captured)

        # Connect view signals
        self.scanner_view.add_page_requested.connect(lambda: self.open_files_dialog(append=True))
        self.scanner_view.perspective_reopen_requested.connect(self._reopen_perspective_for_page)
        self.scanner_view.export_word_requested.connect(self.export_word_dialog)
        self.scanner_view.export_pdf_requested.connect(self.export_pdf_dialog)
        self.scanner_view.export_txt_requested.connect(self.export_txt_dialog)
        self.scanner_view.export_image_requested.connect(self.export_image_dialog)
        self.scanner_view.compare_fidelity_requested.connect(self.open_fidelity_compare)
        self.scanner_view.roi_scan_requested.connect(self._run_roi_ocr)
        self.scanner_view.box_right_clicked.connect(self._open_inline_assist)
        self.scanner_view.text_changed_by_user.connect(self._update_status_counts)
        self.scanner_view.page_changed.connect(self._on_page_changed)
        self.scanner_view.document_modified.connect(self._save_current_session_to_history)

        self.author_view.box_right_clicked.connect(self._open_inline_assist)
        self.author_view.manual_capture_created.connect(self._on_manual_capture)
        self.author_view.memory_updated.connect(self._on_memory_updated)

        self.memory_view.memory_changed.connect(self._on_memory_updated)

        self.batch_view.batch_start_requested.connect(self._start_batch_scan)
        self.batch_view.history_open_requested.connect(self._open_history_entry)
        self.batch_view.history_changed.connect(self._refresh_sidebar_history)

        self.settings_view.settings_saved.connect(self._apply_config)
        self.settings_view.language_changed_live.connect(self._on_language_changed_live)
        self.settings_view.theme_changed_live.connect(self._on_theme_changed_live)

        # 2-Second Hover Info Card Manager across all menus & controls
        self.hover_info = HoverInfoManager(self.i18n, self)
        self._register_hover_info_widgets()

        # Shortcuts (Ctrl+V paste, Ctrl+O open, Ctrl+Tab / Ctrl+Shift+Tab / Ctrl+W page tabs)
        QShortcut(QKeySequence("Ctrl+V"), self, activated=self.paste_from_clipboard)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.open_files_dialog)
        QShortcut(QKeySequence("Ctrl+Tab"), self, activated=lambda: self.scanner_view.select_next_page(1))
        QShortcut(QKeySequence("Ctrl+Shift+Tab"), self, activated=lambda: self.scanner_view.select_next_page(-1))
        QShortcut(QKeySequence("Ctrl+W"), self, activated=self.scanner_view.remove_current_page)

        # Periodic Auto-Save timer (every 20s)
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(20_000)
        self._autosave_timer.timeout.connect(self._perform_autosave)
        if self.config.auto_save_enabled:
            self._autosave_timer.start()

        # System tray setup
        self._tray: Optional[QSystemTrayIcon] = None
        self._setup_tray()

        self.i18n.language_changed.connect(lambda _: self._retranslate_shell())
        self._apply_theme(self.config.theme)
        self._retranslate_shell()
        self.switch_nav(0)
        self._refresh_sidebar_history()
        self._refresh_review_badge()
        self._apply_watch_folder()
        self._register_global_hotkey()

    def _register_hover_info_widgets(self) -> None:
        h = self.hover_info.register
        h(self.titlebar.btn_open, "btn_open")
        h(self.titlebar.btn_snip, "btn_snip")
        h(self.titlebar.btn_paste, "btn_paste")
        h(self.titlebar.btn_camera, "btn_camera")
        h(self.titlebar.btn_scan, "btn_scan_ocr")
        h(self.titlebar.btn_scan_pic, "btn_scan_picture")
        h(self.titlebar.combo_mode, "combo_mode")
        h(self.titlebar.edit_search, "edit_search")
        h(self.titlebar.btn_theme, "btn_theme")

        h(self.btn_nav_scanner, "nav_scanner")
        h(self.btn_nav_batch, "nav_batch")
        h(self.btn_nav_author, "nav_author")
        h(self.btn_nav_memory, "nav_memory")
        h(self.btn_nav_settings, "nav_settings")
        h(self.list_history_files, "history_list")
        h(self.btn_new_file, "btn_new_file")
        h(self.btn_open_file, "btn_open_file")

        sv = self.scanner_view
        h(sv.combo_paper, "combo_paper")
        h(sv.btn_persp, "btn_crop_perspective")
        h(sv.btn_rot_l, "btn_rotate_l")
        h(sv.btn_rot_r, "btn_rotate_r")
        h(sv.btn_deskew, "btn_deskew")
        h(sv.btn_roi, "btn_roi")
        h(sv.btn_add_page, "btn_add_page")
        h(sv.btn_rem_page, "btn_remove_page")
        h(sv._preset_btns["original"], "preset_original")
        h(sv._preset_btns["white_paper"], "preset_white_paper")
        h(sv._preset_btns["magic_color"], "preset_magic")
        h(sv._preset_btns["grayscale"], "preset_grayscale")
        h(sv._preset_btns["bw"], "preset_bw")
        h(sv.sliders["brightness"], "slider_brightness")
        h(sv.sliders["contrast"], "slider_contrast")
        h(sv.sliders["sharpen"], "slider_sharpen")
        h(sv.sliders["shadow_removal"], "slider_shadow")
        h(sv.sliders["white_point"], "slider_whitepoint")
        h(sv.btn_copy_all, "btn_copy_all")
        h(sv.btn_exp_word, "btn_export_word")
        h(sv.btn_exp_pdf, "btn_export_pdf")
        h(sv.btn_exp_txt, "btn_export_txt")
        h(sv.btn_pic_save_img, "btn_export_image")
        h(sv.btn_clean, "btn_clean_text")
        h(sv.btn_find_toggle, "btn_find")
        h(sv.text_edit, "text_edit")
        h(self.corner_grip, "resize_grip")

    # ---- Sidebar, Scrollable History Files & Bottom-Left Live Progress ----
    def _build_sidebar(self) -> QWidget:
        sb = QWidget()
        sb.setObjectName("FinderSidebar")
        sb.setFixedWidth(218)
        lay = QVBoxLayout(sb)
        lay.setContentsMargins(0, 6, 0, 10)
        lay.setSpacing(2)

        self.sec_ws = QLabel()
        self.sec_ws.setObjectName("SidebarSectionLabel")
        self.btn_nav_scanner = self._make_nav_btn(0)
        self.btn_nav_batch = self._make_nav_btn(1)

        self.sec_au = QLabel()
        self.sec_au.setObjectName("SidebarSectionLabel")
        self.btn_nav_author = self._make_nav_btn(2)
        self.btn_nav_memory = self._make_nav_btn(3)

        self.sec_sys = QLabel()
        self.sec_sys.setObjectName("SidebarSectionLabel")
        self.btn_nav_settings = self._make_nav_btn(4)

        self._nav_buttons = [
            self.btn_nav_scanner,
            self.btn_nav_batch,
            self.btn_nav_author,
            self.btn_nav_memory,
            self.btn_nav_settings,
        ]

        lay.addWidget(self.sec_ws)
        lay.addWidget(self.btn_nav_scanner)
        lay.addWidget(self.btn_nav_batch)
        lay.addWidget(self.sec_au)
        lay.addWidget(self.btn_nav_author)
        lay.addWidget(self.btn_nav_memory)
        lay.addWidget(self.sec_sys)
        lay.addWidget(self.btn_nav_settings)

        # ---- Scrollable History Files Section + New File / Open File Bar ----
        self.sec_hist = QLabel()
        self.sec_hist.setObjectName("SidebarSectionLabel")
        lay.addWidget(self.sec_hist)

        self.list_history_files = QListWidget()
        self.list_history_files.setObjectName("HistorySidebarList")
        self.list_history_files.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.list_history_files.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_history_files.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list_history_files.customContextMenuRequested.connect(self._on_history_context_menu)
        self.list_history_files.itemDoubleClicked.connect(self._on_sidebar_history_double_clicked)
        lay.addWidget(self.list_history_files, 1)

        # Directly below History Files: [New File] [Open File] buttons
        file_btn_row = QHBoxLayout()
        file_btn_row.setContentsMargins(10, 2, 10, 6)
        file_btn_row.setSpacing(6)
        self.btn_new_file = QPushButton()
        self.btn_new_file.setObjectName("SidebarActionBtn")
        self.btn_new_file.setFixedHeight(28)
        self.btn_new_file.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_new_file.clicked.connect(self.start_new_file_session)

        self.btn_open_file = QPushButton()
        self.btn_open_file.setObjectName("SidebarActionBtn")
        self.btn_open_file.setFixedHeight(28)
        self.btn_open_file.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_file.clicked.connect(self._on_sidebar_open_file_clicked)

        file_btn_row.addWidget(self.btn_new_file, 1)
        file_btn_row.addWidget(self.btn_open_file, 1)
        lay.addLayout(file_btn_row)

        # ---- Bottom-Left Live Progress Bar + Percentage (0%–100%) ----
        self.progress_box = QWidget()
        self.progress_box.setObjectName("SidebarProgressBox")
        pb_outer = QVBoxLayout(self.progress_box)
        pb_outer.setContentsMargins(9, 7, 9, 8)
        pb_outer.setSpacing(5)

        pb_top = QHBoxLayout()
        pb_top.setContentsMargins(0, 0, 0, 0)
        pb_top.setSpacing(4)
        self.lbl_prog_stage = QLabel("Idle")
        self.lbl_prog_stage.setObjectName("ProgressStageLabel")
        self.lbl_prog_pct = QLabel("0%")
        self.lbl_prog_pct.setObjectName("ProgressPctLabel")
        pb_top.addWidget(self.lbl_prog_stage, 1)
        pb_top.addWidget(self.lbl_prog_pct)
        pb_outer.addLayout(pb_top)

        self.prog_bar = QProgressBar()
        self.prog_bar.setObjectName("BottomProgressBar")
        self.prog_bar.setRange(0, 100)
        self.prog_bar.setValue(0)
        self.prog_bar.setTextVisible(False)
        pb_outer.addWidget(self.prog_bar)

        pb_wrap = QHBoxLayout()
        pb_wrap.setContentsMargins(10, 2, 10, 2)
        pb_wrap.addWidget(self.progress_box)
        lay.addLayout(pb_wrap)

        lbl_off = QLabel("🔒 100% Offline Local Engine")
        lbl_off.setStyleSheet("color: #6B7280; font-size: 10px; padding: 4px 14px 2px 14px;")
        lay.addWidget(lbl_off)
        return sb

    def set_progress(self, pct: int, stage: str = "") -> None:
        val = max(0, min(100, int(pct)))
        self.prog_bar.setValue(val)
        self.lbl_prog_pct.setText(f"{val}%")
        if stage:
            short = stage if len(stage) <= 24 else stage[:23] + "…"
            self.lbl_prog_stage.setText(short)
            self.lbl_prog_stage.setToolTip(stage)

    def _refresh_sidebar_history(self) -> None:
        self._sidebar_history_entries = self.history.list_entries(limit=250)
        self.list_history_files.clear()
        for entry in self._sidebar_history_entries:
            badge = f" ({entry.page_count})" if entry.page_count > 1 else ""
            item = QListWidgetItem(f"📄 {entry.title}{badge}")
            item.setData(Qt.ItemDataRole.UserRole, entry.id)
            item.setToolTip(f"{entry.title}\n{entry.page_count} page(s) • {entry.word_count} words • {entry.paper_size}")
            self.list_history_files.addItem(item)
            if entry.doc_uid == self._session_doc_uid:
                item.setSelected(True)

    def _entry_for_sidebar_row(self, row: int) -> Optional[HistoryEntry]:
        if 0 <= row < len(self._sidebar_history_entries):
            return self._sidebar_history_entries[row]
        return None

    def _on_sidebar_history_double_clicked(self, _item: QListWidgetItem) -> None:
        entry = self._entry_for_sidebar_row(self.list_history_files.currentRow())
        if entry is not None:
            self._open_history_entry(entry)

    def _on_sidebar_open_file_clicked(self) -> None:
        sel = self.list_history_files.selectedItems()
        if sel:
            row = self.list_history_files.row(sel[0])
            entry = self._entry_for_sidebar_row(row)
            if entry is not None:
                self._open_history_entry(entry)
                return
        self.open_files_dialog(append=False)

    def _on_history_context_menu(self, local_pos: QPoint) -> None:
        item = self.list_history_files.itemAt(local_pos)
        if item is None:
            return
        row = self.list_history_files.row(item)
        entry = self._entry_for_sidebar_row(row)
        if entry is None:
            return
        menu = QMenu(self)
        act_open = QAction(f"📂 {self.i18n.t('ctx_open_file')}", self)
        act_rename = QAction(f"✏ {self.i18n.t('ctx_rename_file')}", self)
        act_delete = QAction(f"🗑 {self.i18n.t('ctx_delete_file')}", self)
        act_open.triggered.connect(lambda: self._open_history_entry(entry))
        act_rename.triggered.connect(lambda: self._rename_history_entry(entry))
        act_delete.triggered.connect(lambda: self._confirm_delete_history_entry(entry))
        menu.addAction(act_open)
        menu.addAction(act_rename)
        menu.addSeparator()
        menu.addAction(act_delete)
        menu.exec(self.list_history_files.viewport().mapToGlobal(local_pos))

    def _rename_history_entry(self, entry: HistoryEntry) -> None:
        new_name, ok = QInputDialog.getText(
            self,
            self.i18n.t("rename_title"),
            self.i18n.t("rename_prompt"),
            text=entry.title,
        )
        if ok and new_name.strip():
            self.history.rename_entry(entry.id, new_name.strip())
            if entry.doc_uid == self._session_doc_uid:
                self._current_doc_name = new_name.strip()
            self._refresh_sidebar_history()
            self.batch_view.refresh_history()

    def _confirm_delete_history_entry(self, entry: HistoryEntry, skip_confirm: bool = False) -> bool:
        if not skip_confirm:
            ans = QMessageBox.question(
                self,
                self.i18n.t("confirm_delete_title"),
                self.i18n.t("confirm_delete_msg").format(name=entry.title),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return False
        self.history.delete_entry(entry.id)
        if entry.doc_uid == self._session_doc_uid:
            self.start_new_file_session()
        self._refresh_sidebar_history()
        self.batch_view.refresh_history()
        return True

    def start_new_file_session(self) -> None:
        """Start a completely fresh empty New File session (previous session remains saved in History Files)."""
        self._session_doc_uid = f"doc_{uuid.uuid4().hex[:10]}"
        self._current_doc_name = "Untitled"
        self.scanner_view.clear_pages()
        self.list_history_files.clearSelection()
        self.switch_nav(0)
        self.set_progress(0, self.i18n.t("prog_ready"))
        self._on_page_changed(-1)

    def _save_current_session_to_history(self) -> None:
        """Persist ALL pages of the active session as ONE unified multi-page entry in History Files."""
        if not self.scanner_view.pages:
            return
        pages_payload: list[dict[str, Any]] = []
        for pg in self.scanner_view.pages:
            pages_payload.append(
                {
                    "name": pg.name,
                    "raw_bgr": pg.raw_bgr,
                    "enhanced_bgr": pg.enhanced_bgr,
                    "params": pg.params,
                    "edited_text": pg.edited_text,
                    "paper_spec": pg.paper_spec,
                    "orientation": pg.orientation,
                    "custom_mm": pg.custom_mm,
                    "scan_mode": pg.scan_mode,
                    "structured_page": pg.ocr_result.structured_page if pg.ocr_result else None,
                }
            )
        self.history.upsert_session_document(
            doc_uid=self._session_doc_uid,
            title=self._current_doc_name or "Document",
            pages=pages_payload,
            ocr_mode=self.config.ocr_mode,
        )
        self._refresh_sidebar_history()
        self.batch_view.refresh_history()

    def _make_nav_btn(self, idx: int) -> QPushButton:
        b = QPushButton()
        b.setObjectName("SidebarItem")
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(lambda checked=False, i=idx: self.switch_nav(i))
        return b

    def switch_nav(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        for i, btn in enumerate(self._nav_buttons):
            btn.setProperty("active", i == idx)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if idx == 2:
            self._sync_author_view()
        elif idx == 3:
            self.memory_view.refresh()
        elif idx == 1:
            self.batch_view.refresh_history()

    def _retranslate_shell(self) -> None:
        t = self.i18n.t
        self.sec_ws.setText(t("sec_workspace"))
        self.sec_au.setText(t("sec_author"))
        self.sec_sys.setText(t("sec_system"))
        self.sec_hist.setText(t("sec_history_files"))
        self.btn_nav_scanner.setText(f"📄  {t('nav_scanner')}")
        self.btn_nav_batch.setText(f"🗂  {t('nav_batch')}")
        self.btn_nav_author.setText(f"🛠  {t('nav_author')}")
        self.btn_nav_memory.setText(f"🧠  {t('nav_memory')}")
        self.btn_nav_settings.setText(f"⚙  {t('nav_settings')}")
        self.btn_new_file.setText(f"＋ {t('btn_new_file')}")
        self.btn_open_file.setText(f"📂 {t('btn_open_file')}")
        if self.prog_bar.value() == 0:
            self.lbl_prog_stage.setText(t("prog_ready"))
        self.lbl_status.setText(f"● {t('status_ready')}")
        self._update_status_counts()
        self._refresh_review_badge()

    def _on_language_changed_live(self, lang: str) -> None:
        self.config.ui_language = lang
        self.i18n.set_language(lang)

    def _on_theme_changed_live(self, theme: str) -> None:
        self.config.theme = theme
        self._apply_theme(theme)

    # ---- Theme & Window Controls (Windows 11 Snap + Maximize/Restore) ----
    def _apply_theme(self, theme: str) -> None:
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(get_stylesheet(theme))
        is_dark = theme == "dark"
        self.scanner_view.canvas.set_dark_background(is_dark)
        self.scanner_view.page_tab_bar.set_dark(is_dark)
        self.author_view.canvas.set_dark_background(is_dark)
        self.titlebar.set_theme_icon(theme)
        self.corner_grip.set_dark(is_dark)
        self.settings_view.set_theme_silently(theme)
        apply_windows_rounded_corners(self, rounded=not self.isMaximized(), dark=is_dark)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        apply_windows_rounded_corners(self, rounded=not self.isMaximized(), dark=(self.config.theme == "dark"))

    def toggle_theme(self) -> None:
        self.config.theme = "dark" if self.config.theme == "light" else "light"
        self.config.save()
        self._apply_theme(self.config.theme)

    def toggle_maximize(self) -> None:
        if self.isMaximized():
            self.showNormal()
            self.titlebar.set_maximized_state(False)
            self.corner_grip.setVisible(True)
        else:
            self.showMaximized()
            self.titlebar.set_maximized_state(True)
            self.corner_grip.setVisible(False)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if hasattr(self, "titlebar") and self.titlebar is not None:
            is_max = self.isMaximized()
            self.titlebar.set_maximized_state(is_max)
            if hasattr(self, "corner_grip") and self.corner_grip is not None:
                self.corner_grip.setVisible(not is_max)
            apply_windows_rounded_corners(self, rounded=not is_max, dark=(self.config.theme == "dark"))

    def nativeEvent(self, eventType: QByteArray, message: int):
        """Enable native Windows 11 edge resizing, Snap, and Global Hotkey WM_HOTKEY."""
        if sys.platform == "win32" and eventType == b"windows_generic_MSG":
            try:
                msg = ctypes.wintypes.MSG.from_address(int(message))
                if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID_SNIP:
                    QTimer.singleShot(50, self.start_screen_snip)
                    return True, 0
                if msg.message == WM_NCHITTEST and not self.isMaximized():
                    x = ctypes.c_short(msg.lParam & 0xFFFF).value
                    y = ctypes.c_short((msg.lParam >> 16) & 0xFFFF).value
                    local = self.mapFromGlobal(QPoint(x, y))
                    m = self._resize_margin
                    w, h = self.width(), self.height()
                    left = local.x() < m
                    right = local.x() > w - m
                    top = local.y() < m
                    bottom = local.y() > h - m
                    if top and left:
                        return True, 13  # HTTOPLEFT
                    if top and right:
                        return True, 14  # HTTOPRIGHT
                    if bottom and left:
                        return True, 16  # HTBOTTOMLEFT
                    if bottom and right:
                        return True, 17  # HTBOTTOMRIGHT
                    if left:
                        return True, 10  # HTLEFT
                    if right:
                        return True, 11  # HTRIGHT
                    if top:
                        return True, 12  # HTTOP
                    if bottom:
                        return True, 15  # HTBOTTOM
            except Exception:
                pass
        return super().nativeEvent(eventType, message)

    def _register_global_hotkey(self) -> None:
        if sys.platform != "win32":
            return
        try:
            user32 = ctypes.windll.user32
            if self._hotkey_registered:
                user32.UnregisterHotKey(int(self.winId()), HOTKEY_ID_SNIP)
                self._hotkey_registered = False
            # Default Ctrl+Shift+O (MOD_CONTROL=0x0002, MOD_SHIFT=0x0004, VK_O=0x4F)
            if user32.RegisterHotKey(int(self.winId()), HOTKEY_ID_SNIP, 0x0002 | 0x0004, 0x4F):
                self._hotkey_registered = True
        except Exception:
            pass

    def _setup_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self._tray = QSystemTrayIcon(self)
        ico_p = get_assets_dir() / "paper_scanner.ico"
        if ico_p.exists():
            self._tray.setIcon(QIcon(str(ico_p)))
        self._tray.setToolTip("Paper Scanner (100% Offline)")
        menu = QMenu(self)
        act_show = QAction("Open Paper Scanner", self)
        act_snip = QAction("Snip Screen OCR (Ctrl+Shift+O)", self)
        act_quit = QAction("Quit", self)
        act_show.triggered.connect(self._restore_from_tray)
        act_snip.triggered.connect(self.start_screen_snip)
        act_quit.triggered.connect(self._force_quit)
        menu.addAction(act_show)
        menu.addAction(act_snip)
        menu.addSeparator()
        menu.addAction(act_quit)
        self._tray.setContextMenu(menu)
        self._tray.activated.connect(lambda reason: self._restore_from_tray() if reason == QSystemTrayIcon.ActivationReason.DoubleClick else None)

    def _restore_from_tray(self) -> None:
        self.showNormal()
        self.activateWindow()
        self.raise_()

    def _force_quit(self) -> None:
        self.config.minimize_to_tray = False
        self.close()

    def closeEvent(self, event) -> None:
        if self.config.minimize_to_tray and self._tray is not None:
            self._tray.show()
            self.hide()
            event.ignore()
            return
        if self.config.auto_save_enabled:
            self._perform_autosave()
        self.watch_service.stop()
        if sys.platform == "win32" and self._hotkey_registered:
            try:
                ctypes.windll.user32.UnregisterHotKey(int(self.winId()), HOTKEY_ID_SNIP)
            except Exception:
                pass
        super().closeEvent(event)

    # ---- Input Handlers (Open, Drag&Drop, Paste, Snip, Camera) ----
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.load_file_paths(paths, append=False)

    def open_files_dialog(self, append: bool = False) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Open Document Images or PDF",
            "",
            "Images & PDF (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff *.pdf)",
        )
        if files:
            self.load_file_paths(files, append=append)

    def load_file_paths(self, paths: list[str], append: bool = False) -> None:
        loaded_images: list[np.ndarray] = []
        chosen_preset = "original"
        chosen_paper = "Auto"
        chosen_orient = "auto"
        chosen_custom_mm: Optional[tuple[float, float]] = None
        doc_title = Path(paths[0]).stem if paths else "Document"

        total_paths = max(1, len(paths))
        for idx_p, fp in enumerate(paths):
            p = Path(fp)
            self.set_progress(10 + int((idx_p / total_paths) * 75), f"Loading {p.name}...")
            QApplication.processEvents()
            try:
                raw_pages = load_pdf_pages_bgr(p) if p.suffix.lower() == ".pdf" else [load_image_bgr(p)]
                for bgr in raw_pages:
                    # F3-1: Always show 4-point corner + paper scale preview one by one for EVERY page/image
                    if self.config.show_perspective_modal:
                        dlg = PerspectivePreviewDialog(bgr, self.i18n, always_show=self.config.show_perspective_modal, parent=self)
                        if dlg.exec() and dlg.result_bgr is not None:
                            bgr = dlg.result_bgr
                            chosen_preset = dlg.selected_preset
                            chosen_paper = dlg.selected_paper_spec
                            chosen_orient = dlg.selected_orientation
                            chosen_custom_mm = dlg.custom_size_mm
                            self.config.show_perspective_modal = dlg.always_show_setting
                            self.config.save()
                        else:
                            continue
                    loaded_images.append(bgr)
            except Exception as exc:
                QMessageBox.warning(self, "Load Error", f"Could not load {p.name}:\n{exc}")

        if not loaded_images:
            self.set_progress(0, self.i18n.t("prog_ready"))
            return

        # 1 session = 1 unified multi-page Document File:
        # if pages already exist in the active session, auto-append as next page until user clicks New File!
        if self.scanner_view.pages:
            self.scanner_view.append_pages(
                loaded_images,
                preset=chosen_preset,
                base_name=doc_title,
                paper_spec=chosen_paper,
                orientation=chosen_orient,
                custom_mm=chosen_custom_mm,
            )
        else:
            self._current_doc_name = doc_title
            self.scanner_view.set_pages(
                loaded_images,
                preset=chosen_preset,
                base_name=doc_title,
                paper_spec=chosen_paper,
                orientation=chosen_orient,
                custom_mm=chosen_custom_mm,
            )
        self.set_progress(100, self.i18n.t("prog_done"))
        self.switch_nav(0)
        self._save_current_session_to_history()
        self._on_page_changed(self.scanner_view.current_page_idx)

    def _reopen_perspective_for_page(self, page_idx: int) -> None:
        if not (0 <= page_idx < len(self.scanner_view.pages)):
            return
        pg = self.scanner_view.pages[page_idx]
        dlg = PerspectivePreviewDialog(pg.raw_bgr, self.i18n, always_show=self.config.show_perspective_modal, parent=self)
        if dlg.exec() and dlg.result_bgr is not None:
            self.scanner_view.replace_current_raw_image(
                dlg.result_bgr,
                preset=dlg.selected_preset,
                paper_spec=dlg.selected_paper_spec,
                orientation=dlg.selected_orientation,
                custom_mm=dlg.custom_size_mm,
            )
            self._save_current_session_to_history()
            self._on_page_changed(page_idx)

    def paste_from_clipboard(self) -> None:
        cb = QGuiApplication.clipboard()
        qimg = cb.image()
        if qimg.isNull():
            return
        bgr = qimage_to_bgr(qimg)
        preset = "original"
        chosen_paper = "Auto"
        chosen_orient = "auto"
        chosen_custom_mm = None
        if self.config.show_perspective_modal:
            dlg = PerspectivePreviewDialog(bgr, self.i18n, always_show=self.config.show_perspective_modal, parent=self)
            if dlg.exec() and dlg.result_bgr is not None:
                bgr = dlg.result_bgr
                preset = dlg.selected_preset
                chosen_paper = dlg.selected_paper_spec
                chosen_orient = dlg.selected_orientation
                chosen_custom_mm = dlg.custom_size_mm
        if self.scanner_view.pages:
            self.scanner_view.append_pages(
                [bgr], preset=preset, base_name="Clipboard",
                paper_spec=chosen_paper, orientation=chosen_orient, custom_mm=chosen_custom_mm,
            )
        else:
            self._current_doc_name = "Clipboard_Scan"
            self.scanner_view.set_pages(
                [bgr], preset=preset, base_name="Clipboard",
                paper_spec=chosen_paper, orientation=chosen_orient, custom_mm=chosen_custom_mm,
            )
        self.switch_nav(0)
        self._save_current_session_to_history()
        self._on_page_changed(self.scanner_view.current_page_idx)

    def start_screen_snip(self) -> None:
        self.showMinimized()
        QTimer.singleShot(220, self.snip_overlay.begin_capture)

    def _on_snip_captured(self, bgr: np.ndarray) -> None:
        self.showNormal()
        self.activateWindow()
        preset = "original"
        chosen_paper = "Auto"
        chosen_orient = "auto"
        chosen_custom_mm = None
        if self.config.show_perspective_modal:
            dlg = PerspectivePreviewDialog(bgr, self.i18n, always_show=self.config.show_perspective_modal, parent=self)
            if dlg.exec() and dlg.result_bgr is not None:
                bgr = dlg.result_bgr
                preset = dlg.selected_preset
                chosen_paper = dlg.selected_paper_spec
                chosen_orient = dlg.selected_orientation
                chosen_custom_mm = dlg.custom_size_mm
        if self.scanner_view.pages:
            self.scanner_view.append_pages(
                [bgr], preset=preset, base_name="Snip",
                paper_spec=chosen_paper, orientation=chosen_orient, custom_mm=chosen_custom_mm,
            )
        else:
            self._current_doc_name = "Screen_Snip"
            self.scanner_view.set_pages(
                [bgr], preset=preset, base_name="Snip",
                paper_spec=chosen_paper, orientation=chosen_orient, custom_mm=chosen_custom_mm,
            )
        self.switch_nav(0)
        self._save_current_session_to_history()
        self.run_ocr_current_page()

    def capture_from_camera(self) -> None:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            QMessageBox.information(self, "Camera", "No webcam detected on this PC.")
            return
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            QMessageBox.warning(self, "Camera", "Failed to capture image from camera.")
            return
        preset = "white_paper"
        chosen_paper = "Auto"
        chosen_orient = "auto"
        chosen_custom_mm = None
        dlg = PerspectivePreviewDialog(frame, self.i18n, always_show=self.config.show_perspective_modal, parent=self)
        if dlg.exec() and dlg.result_bgr is not None:
            frame = dlg.result_bgr
            preset = dlg.selected_preset
            chosen_paper = dlg.selected_paper_spec
            chosen_orient = dlg.selected_orientation
            chosen_custom_mm = dlg.custom_size_mm
        if self.scanner_view.pages:
            self.scanner_view.append_pages(
                [frame], preset=preset, base_name="Camera",
                paper_spec=chosen_paper, orientation=chosen_orient, custom_mm=chosen_custom_mm,
            )
        else:
            self._current_doc_name = "Camera_Scan"
            self.scanner_view.set_pages(
                [frame], preset=preset, base_name="Camera",
                paper_spec=chosen_paper, orientation=chosen_orient, custom_mm=chosen_custom_mm,
            )
        self.switch_nav(0)
        self._save_current_session_to_history()

    # ---- OCR & Scan Picture Execution ----
    def run_picture_scan_current_page(self) -> None:
        """Scan Picture mode (F3-6): keep entire paper as tuned image without OCR."""
        pg = self.scanner_view.current_page()
        if pg is None:
            return
        self.set_progress(40, "Scan Picture...")
        self.scanner_view.set_scan_mode_for_current_page("picture")
        self._save_current_session_to_history()
        self.set_progress(100, self.i18n.t("prog_done"))
        self.lbl_status.setText(f"🖼 Scan Picture ready ({pg.paper_spec})")

    def run_ocr_current_page(self) -> None:
        pg = self.scanner_view.current_page()
        if pg is None:
            return
        pg.scan_mode = "ocr"
        if self._ocr_worker is not None and self._ocr_worker.isRunning():
            return
        self.lbl_status.setText(f"⏳ {self.i18n.t('status_scanning')}")
        self.set_progress(4, self.i18n.t("status_scanning"))
        self.titlebar.btn_scan.setEnabled(False)
        self._ocr_worker = _OCRWorker(
            engine=self.engine,
            bgr=pg.enhanced_bgr.copy(),
            page_idx=self.scanner_view.current_page_idx,
            mode=self.config.ocr_mode,
            use_memory=self.config.enable_adaptive_memory,
            profile=self.config.active_style_profile,
            threshold=self.config.author_capture_threshold,
            doc_name=self._current_doc_name,
            paper_spec=pg.paper_spec,
            orientation=pg.orientation,
            custom_mm=pg.custom_mm,
        )
        self._ocr_worker.progress_updated.connect(self.set_progress)
        self._ocr_worker.finished_result.connect(self._on_ocr_done)
        self._ocr_worker.failed.connect(self._on_ocr_failed)
        self._ocr_worker.start()

    def _run_roi_ocr(self, bbox: list[int]) -> None:
        pg = self.scanner_view.current_page()
        if pg is None:
            return
        x, y, w, h = bbox
        crop = pg.enhanced_bgr[y : y + h, x : x + w].copy()
        if crop.size == 0:
            return
        res = self.engine.scan_image(
            crop,
            mode=self.config.ocr_mode,
            use_adaptive_memory=self.config.enable_adaptive_memory,
            profile=self.config.active_style_profile,
            capture_threshold=self.config.author_capture_threshold,
            enqueue_low_conf=True,
            doc_name=f"{self._current_doc_name}_ROI",
            page_idx=self.scanner_view.current_page_idx,
        )
        pg.edited_text = res.full_text
        self.scanner_view._set_editor_text(res.full_text)
        self._update_status_counts()
        self._refresh_review_badge()

    def _on_ocr_done(self, page_idx: int, result: OCRResult) -> None:
        self.titlebar.btn_scan.setEnabled(True)
        self.set_progress(100, self.i18n.t("prog_done"))
        self.lbl_status.setText(f"● {self.i18n.t('status_ready')}  ({result.elapsed_ms:.0f} ms)")
        self.scanner_view.set_ocr_result_for_page(page_idx, result)
        self._save_current_session_to_history()
        if self.stack.currentIndex() == 2:
            self._sync_author_view()
        self._update_status_counts()
        self._refresh_review_badge()

    def _on_ocr_failed(self, err: str) -> None:
        self.titlebar.btn_scan.setEnabled(True)
        self.set_progress(0, "OCR Error")
        self.lbl_status.setText("⚠ OCR Error")
        QMessageBox.warning(self, "OCR Error", err)

    # ---- Author Mode Right-Click Inline AI Assist & Manual Capture ----
    def _sync_author_view(self) -> None:
        self.author_view.set_active_profile(self.config.active_style_profile)
        pg = self.scanner_view.current_page()
        if pg is not None:
            self.author_view.load_page_state(pg.raw_bgr, pg.enhanced_bgr, pg.params, pg.ocr_result)
        else:
            self.author_view.load_page_state(None, None, None, None)

    def _open_inline_assist(self, payload: dict[str, Any], global_pos: QPoint) -> None:
        pg = self.scanner_view.current_page()
        patch = None
        if pg is not None and "bbox" in payload:
            x, y, w, h = payload["bbox"]
            ih, iw = pg.enhanced_bgr.shape[:2]
            x1, y1 = max(0, x - 2), max(0, y - 2)
            x2, y2 = min(iw, x + w + 2), min(ih, y + h + 2)
            if x2 > x1 and y2 > y1:
                patch = pg.enhanced_bgr[y1:y2, x1:x2].copy()
        self.assist_popup.show_for_box(payload, patch, global_pos)

    def _on_inline_teach_submitted(self, payload: dict[str, Any], correct_text: str, apply_similar: bool) -> None:
        pg = self.scanner_view.current_page()
        if pg is None:
            return
        x, y, w, h = payload.get("bbox", [0, 0, 0, 0])
        ih, iw = pg.enhanced_bgr.shape[:2]
        x1, y1 = max(0, x - 2), max(0, y - 2)
        x2, y2 = min(iw, x + w + 2), min(ih, y + h + 2)
        patch = pg.enhanced_bgr[y1:y2, x1:x2].copy()
        # Wide context strip
        cx1, cy1 = max(0, x - 40), max(0, y - 10)
        cx2, cy2 = min(iw, x + w + 40), min(ih, y + h + 10)
        ctx_patch = pg.enhanced_bgr[cy1:cy2, cx1:cx2].copy()

        ocr_guess = str(payload.get("raw_text", payload.get("text", "")))
        conf = float(payload.get("confidence", 0.0))
        level = str(payload.get("level", "char"))

        # Teach into persistent Adaptive Memory Bank
        self.memory.teach_glyph(
            patch_bgr=patch,
            correct_text=correct_text,
            ocr_guess=ocr_guess,
            ocr_confidence=conf,
            profile=self.config.active_style_profile,
            level="char" if level == "char" else "word",
            is_noise=False,
            category="High-Confidence Misread" if conf >= self.config.author_capture_threshold else "Author Right-Click Assist",
            context_bgr=ctx_patch,
            source_doc=self._current_doc_name,
            high_conf_threshold=self.config.author_capture_threshold,
        )

        # Immediately update active OCRResult & displayed text!
        if pg.ocr_result is not None:
            self._apply_live_box_correction(pg.ocr_result, payload, correct_text, apply_similar)
            pg.edited_text = pg.ocr_result.full_text
            self.scanner_view._refresh_current_page_ui(reset_zoom=False)
            if self.stack.currentIndex() == 2:
                self._sync_author_view()

        self._on_memory_updated()
        self.lbl_status.setText(f"🧠 Taught AI: '{ocr_guess}' → '{correct_text}' (Saved to Memory Bank)")

    def _apply_live_box_correction(
        self,
        result: OCRResult,
        payload: dict[str, Any],
        correct_text: str,
        apply_similar: bool,
    ) -> None:
        level = payload.get("level")
        idx = int(payload.get("index", -1))
        old_txt = str(payload.get("text", ""))

        if level == "char" and 0 <= idx < len(result.chars):
            ch = result.chars[idx]
            ch.char = correct_text
            ch.adapted_by_memory = True
            # Rebuild owning word & line
            for ln in result.lines:
                for wb in ln.words:
                    if ch in wb.chars:
                        wb.text = "".join(c.char for c in wb.chars)
                        wb.adapted_by_memory = True
                    elif apply_similar and old_txt and old_txt in wb.text:
                        for c2 in wb.chars:
                            if c2.char == old_txt:
                                c2.char = correct_text
                                c2.adapted_by_memory = True
                        wb.text = "".join(c.char for c in wb.chars)
                ln.text = " ".join(w.text for w in ln.words if w.text)
        elif level == "word" and 0 <= idx < len(result.words):
            wb = result.words[idx]
            wb.text = correct_text
            wb.adapted_by_memory = True
            if apply_similar and old_txt:
                for w2 in result.words:
                    if w2.text == old_txt:
                        w2.text = correct_text
                        w2.adapted_by_memory = True
            for ln in result.lines:
                ln.text = " ".join(w.text for w in ln.words if w.text)
        elif level == "line" and 0 <= idx < len(result.lines):
            result.lines[idx].text = correct_text

        result.full_text = "\n".join(ln.text for ln in result.lines)

    def _on_inline_mark_noise(self, payload: dict[str, Any]) -> None:
        pg = self.scanner_view.current_page()
        if pg is None:
            return
        x, y, w, h = payload.get("bbox", [0, 0, 0, 0])
        patch = pg.enhanced_bgr[max(0, y) : y + h, max(0, x) : x + w].copy()
        self.memory.teach_glyph(
            patch_bgr=patch,
            correct_text="",
            ocr_guess=str(payload.get("text", "")),
            ocr_confidence=float(payload.get("confidence", 0.0)),
            profile=self.config.active_style_profile,
            is_noise=True,
            category="Bukan Teks / Noise",
            source_doc=self._current_doc_name,
        )
        if pg.ocr_result is not None:
            self._apply_live_box_correction(pg.ocr_result, payload, "", False)
            pg.edited_text = pg.ocr_result.full_text
            self.scanner_view._refresh_current_page_ui(reset_zoom=False)
            if self.stack.currentIndex() == 2:
                self._sync_author_view()
        self._on_memory_updated()

    def _on_inline_inspect(self, payload: dict[str, Any]) -> None:
        self.switch_nav(2)
        self.author_view.inspect_payload(payload)

    def _on_manual_capture(self, bbox: list[int]) -> None:
        pg = self.scanner_view.current_page()
        if pg is None:
            return
        x, y, w, h = bbox
        patch = pg.enhanced_bgr[y : y + h, x : x + w].copy()
        cx1, cy1 = max(0, x - 35), max(0, y - 10)
        cx2, cy2 = min(pg.enhanced_bgr.shape[1], x + w + 35), min(pg.enhanced_bgr.shape[0], y + h + 10)
        ctx = pg.enhanced_bgr[cy1:cy2, cx1:cx2].copy()
        self.memory.enqueue_review(
            patch_bgr=patch,
            ocr_guess="",
            ocr_confidence=0.0,
            bbox=bbox,
            doc_name=self._current_doc_name,
            page_idx=self.scanner_view.current_page_idx,
            context_bgr=ctx,
            context_text="(Manual Capture)",
            is_manual=True,
        )
        self.author_view.refresh_review_queue()
        self._refresh_review_badge()

    # ---- Export Dialogs (Smart PDF, Word .docx, TXT) ----
    def export_pdf_dialog(self) -> None:
        if not self.scanner_view.pages:
            QMessageBox.information(self, "Export PDF", "Open or scan a document first.")
            return
        dlg = SmartPdfExportDialog(self.i18n, page_count=len(self.scanner_view.pages), parent=self)
        if not dlg.exec():
            return
        out, _ = QFileDialog.getSaveFileName(self, "Save PDF", f"{self._current_doc_name}.pdf", "PDF Document (*.pdf)")
        if not out:
            return
        pages_bgr = [pg.enhanced_bgr for pg in self.scanner_view.pages]
        ocr_res = [pg.ocr_result for pg in self.scanner_view.pages]

        def _cb(pct: int, stage: str) -> None:
            self.set_progress(pct, stage)
            QApplication.processEvents()

        info = export_to_pdf(
            output_path=out,
            pages_bgr=pages_bgr,
            ocr_results=ocr_res,
            pdf_type=dlg.pdf_type,
            quality_preset=dlg.quality_preset,
            max_size_bytes=dlg.max_size_bytes,
            progress_cb=_cb,
        )
        size_kb = info["bytes"] / 1024.0
        extra = f"\nTarget Limit Applied (dim={info['used_dim']}px, Q={info['used_quality']})" if info.get("capped") else ""
        QMessageBox.information(
            self,
            "PDF Exported",
            f"Saved PDF successfully:\n{info['path']}\n\nFinal Size: {size_kb:.1f} KB ({size_kb / 1024.0:.2f} MB){extra}",
        )

    def export_word_dialog(self) -> None:
        if not self.scanner_view.pages and not self.scanner_view.get_all_text().strip():
            QMessageBox.information(self, "Export Word", "Open or scan a document first.")
            return
        choices = [
            "OCR Text & Tables (.docx)",
            "Scanned Paper Images (.docx)",
            "Combined (Scanned Images + OCR Text)",
        ]
        cur_pg = self.scanner_view.current_page()
        default_idx = 1 if (cur_pg is not None and cur_pg.scan_mode == "picture") else 0
        choice, ok = QInputDialog.getItem(self, "Export to Word (.docx)", "Select Word document layout:", choices, default_idx, False)
        if not ok:
            return
        mode = "text" if choice == choices[0] else ("images" if choice == choices[1] else "combined")
        out, _ = QFileDialog.getSaveFileName(self, "Save Word Document", f"{self._current_doc_name}.docx", "Word Document (*.docx)")
        if not out:
            return
        pages_bgr = [pg.enhanced_bgr for pg in self.scanner_view.pages]
        ocr_res = [pg.ocr_result for pg in self.scanner_view.pages]

        def _cb(pct: int, stage: str) -> None:
            self.set_progress(pct, stage)
            QApplication.processEvents()

        info = export_to_word(out, pages_bgr, ocr_res, mode=mode, progress_cb=_cb)
        QMessageBox.information(self, "Word Exported", f"Saved Word document:\n{info['path']}\n({info['bytes'] / 1024.0:.1f} KB)")

    def export_txt_dialog(self) -> None:
        txt = self.scanner_view.get_all_text()
        out, _ = QFileDialog.getSaveFileName(self, "Save Text File", f"{self._current_doc_name}.txt", "Text File (*.txt)")
        if out:
            export_to_txt(out, txt)
            QMessageBox.information(self, "TXT Exported", f"Saved text file:\n{out}")

    def export_image_dialog(self) -> None:
        pg = self.scanner_view.current_page()
        if pg is None:
            QMessageBox.information(self, "Save Image", "Open or scan a document first.")
            return
        out, _ = QFileDialog.getSaveFileName(
            self,
            "Save Scanned Image",
            f"{self._current_doc_name}_p{self.scanner_view.current_page_idx + 1}.png",
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg)",
        )
        if out:
            info = export_to_image(out, pg.enhanced_bgr)
            QMessageBox.information(self, "Image Saved", f"Saved scanned image:\n{info['path']}\n({info['bytes'] / 1024.0:.1f} KB)")

    def open_fidelity_compare(self) -> None:
        pg = self.scanner_view.current_page()
        if pg is None or pg.ocr_result is None or pg.ocr_result.structured_page is None:
            QMessageBox.information(self, "Fidelity Check", "Run Scan OCR first to generate a reconstructed document layout.")
            return
        dlg = FidelityCompareDialog(pg.enhanced_bgr, pg.ocr_result.structured_page, self)
        dlg.exec()

    # ---- Batch, History, Watch Folder, Settings, Auto-Save ----
    def _start_batch_scan(self, files: list[str]) -> None:
        if self._batch_worker is not None and self._batch_worker.isRunning():
            return
        self._batch_worker = _BatchWorker(
            engine=self.engine,
            history=self.history,
            files=files,
            mode=self.config.ocr_mode,
            use_memory=self.config.enable_adaptive_memory,
            profile=self.config.active_style_profile,
            threshold=self.config.author_capture_threshold,
        )
        self._batch_worker.progress.connect(self.batch_view.update_batch_progress)
        self._batch_worker.finished_all.connect(self._on_batch_done)
        self._batch_worker.start()

    def _on_batch_done(self, count: int) -> None:
        self._refresh_sidebar_history()
        self.batch_view.refresh_history()
        self._refresh_review_badge()
        self.set_progress(100, self.i18n.t("prog_done"))
        QMessageBox.information(self, "Batch Complete", f"Finished scanning {count} document(s). Results saved to Scan History.")

    def _open_history_entry(self, entry: HistoryEntry) -> None:
        self._session_doc_uid = entry.doc_uid
        self._current_doc_name = entry.title
        loaded = self.history.load_session_document(entry.doc_uid)
        if loaded and loaded.get("pages"):
            doc_pages: list[DocumentPage] = []
            for p in loaded["pages"]:
                sp = p.get("structured_page")
                ocr_res = None
                if sp is not None:
                    ocr_res = OCRResult(
                        full_text=p.get("edited_text", ""),
                        structured_page=sp,
                        engine_summary="Loaded from History",
                    )
                doc_pages.append(
                    DocumentPage(
                        raw_bgr=p["raw_bgr"],
                        enhanced_bgr=p["enhanced_bgr"],
                        params=p["params"],
                        ocr_result=ocr_res,
                        edited_text=p.get("edited_text", ""),
                        name=p.get("name", entry.title),
                        paper_spec=p.get("paper_spec", "Auto"),
                        orientation=p.get("orientation", "auto"),
                        custom_mm=p.get("custom_mm"),
                        scan_mode=p.get("scan_mode", "ocr"),
                    )
                )
            self.scanner_view.set_loaded_pages(doc_pages)
        else:
            prev = self.history.resolve_preview(entry.preview_path)
            if prev:
                self.scanner_view.set_pages([load_image_bgr(prev)], preset="original", base_name=entry.title)
            if self.scanner_view.pages:
                self.scanner_view.pages[0].edited_text = entry.text_content
            self.scanner_view._set_editor_text(entry.text_content)
        self.switch_nav(0)
        self._refresh_sidebar_history()
        self._on_page_changed(self.scanner_view.current_page_idx)

    def _on_watch_file(self, path_str: str) -> None:
        self.lbl_status.setText(f"👁 Watch Folder detected: {Path(path_str).name}")
        self._start_batch_scan([path_str])

    def _apply_watch_folder(self) -> None:
        if self.config.watch_folder_enabled and self.config.watch_folder_path:
            self.watch_service.start(self.config.watch_folder_path)
        else:
            self.watch_service.stop()

    def _on_ocr_mode_changed(self, mode: str) -> None:
        self.config.ocr_mode = mode
        self.config.save()

    def _on_global_search(self, query: str) -> None:
        idx = self.stack.currentIndex()
        if idx == 0:
            self.scanner_view.highlight_search(query)
        elif idx == 3:
            self.memory_view.edit_search.setText(query)
        elif idx == 1:
            self.batch_view.edit_hsearch.setText(query)

    def _apply_config(self, cfg: AppConfig) -> None:
        self.config = cfg
        self.i18n.set_language(cfg.ui_language)
        self._apply_theme(cfg.theme)
        self.engine.reload_models(
            det_model=cfg.custom_det_model,
            rec_model=cfg.custom_rec_model,
            cls_model=cfg.custom_cls_model,
            trocr_dir=cfg.custom_trocr_dir,
        )
        self._apply_watch_folder()
        if cfg.auto_save_enabled and not self._autosave_timer.isActive():
            self._autosave_timer.start()
        elif not cfg.auto_save_enabled:
            self._autosave_timer.stop()
        self.lbl_status.setText("✓ Settings saved & applied")

    def _on_page_changed(self, _idx: int) -> None:
        pg = self.scanner_view.current_page()
        if pg is not None:
            h, w = pg.enhanced_bgr.shape[:2]
            self.lbl_res.setText(f"{w} × {h} px  •  Page {self.scanner_view.current_page_idx + 1}/{len(self.scanner_view.pages)}")
        else:
            self.lbl_res.setText("—")
        self._update_status_counts()

    def _update_status_counts(self) -> None:
        txt = self.scanner_view.text_edit.toPlainText()
        words = len(txt.split()) if txt.strip() else 0
        chars = len(txt)
        self.lbl_counts.setText(f"{words} {self.i18n.t('status_words')} • {chars} {self.i18n.t('status_chars')}")

    def _refresh_review_badge(self) -> None:
        pending = self.memory.get_stats()["pending_review"]
        if pending > 0:
            self.btn_review_badge.setText(f"⚠ {pending} {self.i18n.t('status_needs_review')}")
            self.btn_review_badge.show()
        else:
            self.btn_review_badge.hide()

    def _on_memory_updated(self) -> None:
        self.memory_view.reload_profiles()
        self.memory_view.refresh()
        self.settings_view.load_from_config(self.config)
        self._refresh_review_badge()

    def _perform_autosave(self) -> None:
        if not self.scanner_view.pages:
            return
        try:
            self.autosave.save_session(
                doc_name=self._current_doc_name,
                text=self.scanner_view.get_all_text(),
                pages_bgr=[pg.raw_bgr for pg in self.scanner_view.pages],
            )
        except Exception:
            pass

    def archive_previous_autosave_and_start_fresh(self) -> None:
        """Archive any leftover draft safely into History Files, then ALWAYS open a fresh empty New File."""
        sess = self.autosave.load_session()
        if sess and sess.get("pages_bgr"):
            try:
                pages_payload = [
                    {
                        "name": f"Page {i + 1}",
                        "raw_bgr": bgr,
                        "enhanced_bgr": bgr,
                        "params": EnhancementParams(preset="original"),
                        "edited_text": sess.get("text", "") if i == 0 else "",
                        "paper_spec": "Auto",
                        "orientation": "auto",
                        "custom_mm": None,
                        "structured_page": None,
                    }
                    for i, bgr in enumerate(sess["pages_bgr"])
                ]
                self.history.upsert_session_document(
                    doc_uid=f"autosave_{uuid.uuid4().hex[:8]}",
                    title=sess.get("doc_name", "Previous Draft"),
                    pages=pages_payload,
                    ocr_mode=self.config.ocr_mode,
                )
            except Exception:
                pass
            self.autosave.clear_session()
        self.start_new_file_session()
        self._refresh_sidebar_history()

    def check_and_restore_autosave(self) -> None:
        """Legacy entry point kept for compatibility — now archives any draft and starts fresh as New File."""
        self.archive_previous_autosave_and_start_fresh()
