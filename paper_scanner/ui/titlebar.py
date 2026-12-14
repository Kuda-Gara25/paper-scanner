"""Unified macOS Finder-inspired Top Toolbar with Windows 11 Minimize/Maximize/Close controls at top-right."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from paper_scanner.i18n import I18nManager
from paper_scanner.paths import get_assets_dir


class FinderTitleBar(QWidget):
    """Unified top bar combining Finder quick actions and Windows standard ─ □ ✕ controls."""

    open_clicked = Signal()
    snip_clicked = Signal()
    paste_clicked = Signal()
    camera_clicked = Signal()
    scan_clicked = Signal()
    scan_picture_clicked = Signal()
    ocr_mode_changed = Signal(str)
    search_changed = Signal(str)
    theme_toggle_clicked = Signal()
    minimize_clicked = Signal()
    maximize_clicked = Signal()
    close_clicked = Signal()

    def __init__(self, i18n: I18nManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TitleBar")
        self.setFixedHeight(44)
        self.i18n = i18n
        self._drag_pos: QPoint | None = None
        self._current_theme: str = "light"

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 0, 0, 0)
        lay.setSpacing(6)

        # App Icon (Apple-style squircle PNG) + Name
        self.lbl_icon = QLabel()
        self.lbl_icon.setFixedSize(22, 22)
        self.lbl_icon.setStyleSheet("border: none; background: transparent;")
        icon_png = get_assets_dir() / "paper_scanner.png"
        if icon_png.exists():
            self.lbl_icon.setPixmap(
                QPixmap(str(icon_png)).scaled(
                    22, 22, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
            )
        else:
            self.lbl_icon.setText("📄")
        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("AppTitleLabel")
        lay.addWidget(self.lbl_icon)
        lay.addWidget(self.lbl_title)
        lay.addSpacing(10)

        # Quick Finder Toolbar Actions
        self.btn_open = QPushButton()
        self.btn_snip = QPushButton()
        self.btn_paste = QPushButton()
        self.btn_camera = QPushButton()
        self.btn_scan = QPushButton()
        self.btn_scan.setObjectName("PrimaryBtn")
        self.btn_scan_pic = QPushButton()

        for b in (self.btn_open, self.btn_snip, self.btn_paste, self.btn_camera, self.btn_scan, self.btn_scan_pic):
            b.setFixedHeight(28)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            lay.addWidget(b)

        lay.addSpacing(6)

        # OCR Mode selector (Printed / Handwriting TrOCR / Hybrid)
        self.combo_mode = QComboBox()
        self.combo_mode.setFixedHeight(28)
        self.combo_mode.setMinimumWidth(165)
        self.combo_mode.addItem("", "hybrid")
        self.combo_mode.addItem("", "printed")
        self.combo_mode.addItem("", "handwriting")
        lay.addWidget(self.combo_mode)

        lay.addStretch(1)

        # Finder Search Box
        self.edit_search = QLineEdit()
        self.edit_search.setObjectName("FinderSearch")
        self.edit_search.setFixedHeight(28)
        self.edit_search.setFixedWidth(185)
        self.edit_search.setClearButtonEnabled(True)
        lay.addWidget(self.edit_search)

        # Quick Light/Dark Pill Bar with active theme text inside ("☀ Light" / "🌙 Dark")
        self.btn_theme = QPushButton("☀ Light")
        self.btn_theme.setObjectName("ThemePillBtn")
        self.btn_theme.setFixedHeight(28)
        self.btn_theme.setMinimumWidth(82)
        self.btn_theme.setCursor(Qt.CursorShape.PointingHandCursor)
        lay.addWidget(self.btn_theme)
        lay.addSpacing(6)

        # Windows 11 Standard Top-Right Window Controls (Minimize, Maximize/Restore, Close)
        self.btn_min = QPushButton("─")
        self.btn_min.setObjectName("WinBtnMin")
        self.btn_min.setToolTip("Minimize")

        self.btn_max = QPushButton("□")
        self.btn_max.setObjectName("WinBtnMax")
        self.btn_max.setToolTip("Maximize")

        self.btn_close = QPushButton("✕")
        self.btn_close.setObjectName("WinBtnClose")
        self.btn_close.setToolTip("Close")

        win_box = QHBoxLayout()
        win_box.setContentsMargins(0, 0, 0, 0)
        win_box.setSpacing(0)
        win_box.addWidget(self.btn_min)
        win_box.addWidget(self.btn_max)
        win_box.addWidget(self.btn_close)
        lay.addLayout(win_box)

        # Connect signals
        self.btn_open.clicked.connect(self.open_clicked.emit)
        self.btn_snip.clicked.connect(self.snip_clicked.emit)
        self.btn_paste.clicked.connect(self.paste_clicked.emit)
        self.btn_camera.clicked.connect(self.camera_clicked.emit)
        self.btn_scan.clicked.connect(self.scan_clicked.emit)
        self.btn_scan_pic.clicked.connect(self.scan_picture_clicked.emit)
        self.combo_mode.currentIndexChanged.connect(self._on_mode_idx)
        self.edit_search.textChanged.connect(self.search_changed.emit)
        self.btn_theme.clicked.connect(self.theme_toggle_clicked.emit)
        self.btn_min.clicked.connect(self.minimize_clicked.emit)
        self.btn_max.clicked.connect(self.maximize_clicked.emit)
        self.btn_close.clicked.connect(self.close_clicked.emit)

        self.i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()

    def _on_mode_idx(self, idx: int) -> None:
        data = self.combo_mode.itemData(idx)
        if data:
            self.ocr_mode_changed.emit(str(data))

    def set_ocr_mode(self, mode: str) -> None:
        for i in range(self.combo_mode.count()):
            if self.combo_mode.itemData(i) == mode:
                self.combo_mode.blockSignals(True)
                self.combo_mode.setCurrentIndex(i)
                self.combo_mode.blockSignals(False)
                break

    def set_maximized_state(self, is_max: bool) -> None:
        self.btn_max.setText("❐" if is_max else "□")
        self.btn_max.setToolTip("Restore" if is_max else "Maximize")

    def set_theme_icon(self, theme: str) -> None:
        self._current_theme = "dark" if theme == "dark" else "light"
        if self._current_theme == "dark":
            self.btn_theme.setText(f"🌙 {self.i18n.t('theme_dark')}")
        else:
            self.btn_theme.setText(f"☀ {self.i18n.t('theme_light')}")

    def retranslate(self) -> None:
        t = self.i18n.t
        self.lbl_title.setText(t("app_title"))
        self.btn_open.setText(f"📂 {t('btn_open')}")
        self.btn_snip.setText(f"✂ {t('btn_snip')}")
        self.btn_paste.setText(f"📋 {t('btn_paste')}")
        self.btn_camera.setText(f"📷 {t('btn_camera')}")
        self.btn_scan.setText(f"⚡ {t('btn_scan_ocr')}")
        self.btn_scan_pic.setText(f"🖼 {t('btn_scan_picture')}")
        self.edit_search.setPlaceholderText(f"🔍 {t('lbl_search')}")
        self.combo_mode.setItemText(0, t("mode_hybrid"))
        self.combo_mode.setItemText(1, t("mode_printed"))
        self.combo_mode.setItemText(2, t("mode_handwriting"))
        self.set_theme_icon(self._current_theme)

    def is_interactive_child_at(self, local_pos: QPoint) -> bool:
        child = self.childAt(local_pos)
        return isinstance(child, (QPushButton, QLineEdit, QComboBox))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self.is_interactive_child_at(event.position().toPoint()):
            win = self.window()
            if win and win.windowHandle() and hasattr(win.windowHandle(), "startSystemMove"):
                win.windowHandle().startSystemMove()
                event.accept()
                return
            self._drag_pos = event.globalPosition().toPoint() - win.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            win = self.window()
            if win and not win.isMaximized():
                win.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_pos = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self.is_interactive_child_at(event.position().toPoint()):
            self.maximize_clicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)
