"""Modern macOS-inspired Scrollable Pill PageTabBar with mini thumbnails, status dots, drag-reorder, and context menu."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QEasingCurve, QMimeData, QPoint, QPropertyAnimation, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDrag,
    QDragEnterEvent,
    QDropEvent,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QWidget,
)

from paper_scanner.core.image_ops import bgr_to_qimage


class _PageTabPill(QFrame):
    """Single pill tab displaying mini thumbnail, page label, status indicator, and hover close button."""

    clicked = Signal(int)
    close_clicked = Signal(int)
    context_action = Signal(str, int)  # ("duplicate"|"rotate"|"recrop"|"remove", idx)
    reorder_requested = Signal(int, int)  # (from_idx, to_idx)

    def __init__(self, index: int, title: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.index = index
        self._active = False
        self._dark = False
        self._status = "unscanned"  # "unscanned" | "scanned" | "review"
        self._drag_start: Optional[QPoint] = None

        self.setFixedHeight(36)
        self.setMinimumWidth(104)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAcceptDrops(True)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(7, 4, 6, 4)
        lay.setSpacing(6)

        self.lbl_thumb = QLabel()
        self.lbl_thumb.setFixedSize(20, 26)
        self.lbl_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_thumb.setStyleSheet("border: 1px solid #CBD5E1; border-radius: 3px; background: #FFFFFF;")

        self.lbl_dot = QLabel("●")
        self.lbl_dot.setFixedWidth(10)
        self.lbl_dot.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet("border: none; background: transparent; font-size: 12px;")

        self.btn_close = QPushButton("✕")
        self.btn_close.setFixedSize(18, 18)
        self.btn_close.setStyleSheet(
            "QPushButton { border: none; border-radius: 9px; background: transparent; font-size: 10px; padding: 0; color: #6B7280; }"
            "QPushButton:hover { background: #E5E7EB; color: #111827; }"
        )
        self.btn_close.clicked.connect(lambda: self.close_clicked.emit(self.index))
        self.btn_close.hide()

        lay.addWidget(self.lbl_thumb)
        lay.addWidget(self.lbl_dot)
        lay.addWidget(self.lbl_title)
        lay.addWidget(self.btn_close)
        self._apply_style()

    def set_thumbnail(self, bgr: Optional[np.ndarray]) -> None:
        if bgr is None or bgr.size == 0:
            self.lbl_thumb.setPixmap(QPixmap())
            return
        pix = QPixmap.fromImage(bgr_to_qimage(bgr)).scaled(
            18, 24, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.lbl_thumb.setPixmap(pix)

    def set_status(self, status: str) -> None:
        self._status = status
        colors = {"unscanned": "#9CA3AF", "scanned": "#16A34A", "review": "#D97706"}
        col = colors.get(status, "#9CA3AF")
        self.lbl_dot.setStyleSheet(f"border: none; background: transparent; font-size: 8px; color: {col};")

    def set_active(self, active: bool) -> None:
        self._active = active
        self._apply_style()

    def set_dark(self, dark: bool) -> None:
        self._dark = dark
        self._apply_style()

    def _apply_style(self) -> None:
        if self._dark:
            if self._active:
                bg, bd, fg, fw = "#1E3A5F", "#3B82F6", "#93C5FD", "600"
            else:
                bg, bd, fg, fw = "#252932", "#343A46", "#D1D5DB", "500"
        else:
            if self._active:
                bg, bd, fg, fw = "#E0ECFF", "#60A5FA", "#0052D9", "600"
            else:
                bg, bd, fg, fw = "#F3F5F8", "#E2E5EE", "#374151", "500"
        self.setStyleSheet(f"_PageTabPill {{ background-color: {bg}; border: 1px solid {bd}; border-radius: 10px; }}")
        self.lbl_title.setStyleSheet(f"border: none; background: transparent; font-size: 12px; font-weight: {fw}; color: {fg};")
        self.set_status(self._status)

    def enterEvent(self, event) -> None:
        self.btn_close.show()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        if not self._active:
            self.btn_close.hide()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = event.position().toPoint()
            self.clicked.emit(self.index)
        elif event.button() == Qt.MouseButton.RightButton:
            menu = QMenu(self)
            act_dup = menu.addAction("Duplicate Page")
            act_rot = menu.addAction("Rotate 90°")
            act_crop = menu.addAction("Re-crop 4 Corners")
            menu.addSeparator()
            act_rem = menu.addAction("Remove Page")
            chosen = menu.exec(event.globalPosition().toPoint())
            if chosen == act_dup:
                self.context_action.emit("duplicate", self.index)
            elif chosen == act_rot:
                self.context_action.emit("rotate", self.index)
            elif chosen == act_crop:
                self.context_action.emit("recrop", self.index)
            elif chosen == act_rem:
                self.context_action.emit("remove", self.index)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_start is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            if (event.position().toPoint() - self._drag_start).manhattanLength() >= 14:
                drag = QDrag(self)
                mime = QMimeData()
                mime.setText(f"page_tab:{self.index}")
                drag.setMimeData(mime)
                drag.exec(Qt.DropAction.MoveAction)
                self._drag_start = None
                return
        super().mouseMoveEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasText() and event.mimeData().text().startswith("page_tab:"):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        txt = event.mimeData().text()
        if txt.startswith("page_tab:"):
            try:
                from_idx = int(txt.split(":", 1)[1])
                if from_idx != self.index:
                    self.reorder_requested.emit(from_idx, self.index)
                    event.acceptProposedAction()
            except ValueError:
                pass


class _HorizontalScrollArea(QScrollArea):
    """ScrollArea translating vertical mouse wheel into smooth horizontal scrolling + edge fade cues."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._dark = False
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self._anim = QPropertyAnimation(self.horizontalScrollBar(), b"value", self)
        self._anim.setDuration(180)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def smooth_scroll_to(self, target: int) -> None:
        sb = self.horizontalScrollBar()
        clamped = max(sb.minimum(), min(sb.maximum(), target))
        self._anim.stop()
        self._anim.setStartValue(sb.value())
        self._anim.setEndValue(clamped)
        self._anim.start()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta != 0:
            sb = self.horizontalScrollBar()
            self.smooth_scroll_to(sb.value() - int(delta * 0.9))
            event.accept()
            return
        super().wheelEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        sb = self.horizontalScrollBar()
        if sb.maximum() <= 0:
            return
        p = QPainter(self.viewport())
        bg = QColor("#181A1E") if self._dark else QColor("#FFFFFF")
        trans = QColor(bg.red(), bg.green(), bg.blue(), 0)
        fade_w = 22
        if sb.value() > 0:
            g = QLinearGradient(0, 0, fade_w, 0)
            g.setColorAt(0.0, bg)
            g.setColorAt(1.0, trans)
            p.fillRect(0, 0, fade_w, self.viewport().height(), g)
        if sb.value() < sb.maximum():
            w = self.viewport().width()
            g = QLinearGradient(w - fade_w, 0, w, 0)
            g.setColorAt(0.0, trans)
            g.setColorAt(1.0, bg)
            p.fillRect(w - fade_w, 0, fade_w, self.viewport().height(), g)


class PageTabBar(QWidget):
    """Scrollable pill tab bar for multi-page documents with ‹ › arrows, thumbnails, drag-reorder, and context menu."""

    page_selected = Signal(int)
    page_close_requested = Signal(int)
    page_reordered = Signal(int, int)
    page_context_action = Signal(str, int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(44)
        self._tabs: list[_PageTabPill] = []
        self._current_idx = -1
        self._dark = False

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(4)

        self.btn_left = QPushButton("‹")
        self.btn_left.setFixedSize(26, 34)
        self.btn_left.setToolTip("Scroll pages left")
        self.btn_left.clicked.connect(lambda: self.scroll_by(-220))

        self.scroll_area = _HorizontalScrollArea(self)
        self.inner = QWidget()
        self.inner.setStyleSheet("background: transparent;")
        self.inner_lay = QHBoxLayout(self.inner)
        self.inner_lay.setContentsMargins(2, 2, 2, 2)
        self.inner_lay.setSpacing(6)
        self.inner_lay.addStretch(1)
        self.scroll_area.setWidget(self.inner)

        self.btn_right = QPushButton("›")
        self.btn_right.setFixedSize(26, 34)
        self.btn_right.setToolTip("Scroll pages right")
        self.btn_right.clicked.connect(lambda: self.scroll_by(220))

        self.scroll_area.horizontalScrollBar().valueChanged.connect(self._update_arrows)
        self.scroll_area.horizontalScrollBar().rangeChanged.connect(self._update_arrows)

        lay.addWidget(self.btn_left)
        lay.addWidget(self.scroll_area, 1)
        lay.addWidget(self.btn_right)
        self._update_arrows()

    def set_dark(self, dark: bool) -> None:
        self._dark = dark
        self.scroll_area._dark = dark
        for tab in self._tabs:
            tab.set_dark(dark)

    def scroll_by(self, dx: int) -> None:
        sb = self.scroll_area.horizontalScrollBar()
        self.scroll_area.smooth_scroll_to(sb.value() + dx)

    def _update_arrows(self, *_args) -> None:
        sb = self.scroll_area.horizontalScrollBar()
        has_overflow = sb.maximum() > 0
        self.btn_left.setVisible(has_overflow)
        self.btn_right.setVisible(has_overflow)
        self.btn_left.setEnabled(sb.value() > 0)
        self.btn_right.setEnabled(sb.value() < sb.maximum())

    def set_pages_metadata(self, items: list[tuple[str, Optional[np.ndarray], str]], active_idx: int) -> None:
        """Rebuild pill tabs from list of (label, thumbnail_bgr, status)."""
        for tab in self._tabs:
            self.inner_lay.removeWidget(tab)
            tab.deleteLater()
        self._tabs.clear()

        for idx, (label, thumb, status) in enumerate(items):
            pill = _PageTabPill(idx, label, self.inner)
            pill.set_dark(self._dark)
            pill.set_thumbnail(thumb)
            pill.set_status(status)
            pill.clicked.connect(self._on_tab_clicked)
            pill.close_clicked.connect(self.page_close_requested.emit)
            pill.reorder_requested.connect(self.page_reordered.emit)
            pill.context_action.connect(self.page_context_action.emit)
            self.inner_lay.insertWidget(idx, pill)
            self._tabs.append(pill)

        self.set_current_index(active_idx, emit_signal=False)
        self._update_arrows()

    def set_current_index(self, idx: int, emit_signal: bool = False) -> None:
        self._current_idx = idx
        for i, tab in enumerate(self._tabs):
            active = i == idx
            tab.set_active(active)
            if active:
                tab.btn_close.show()
            else:
                tab.btn_close.hide()
        if 0 <= idx < len(self._tabs):
            tab = self._tabs[idx]
            # Center active tab smoothly in viewport
            vp_w = self.scroll_area.viewport().width()
            target = tab.x() - max(0, (vp_w - tab.width()) // 2)
            self.scroll_area.smooth_scroll_to(target)
        if emit_signal and 0 <= idx < len(self._tabs):
            self.page_selected.emit(idx)

    def _on_tab_clicked(self, idx: int) -> None:
        if idx != self._current_idx:
            self.set_current_index(idx, emit_signal=True)

    def count(self) -> int:
        return len(self._tabs)
