"""Full-screen translucent Windows Screen Capture / Snipping OCR overlay."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QKeyEvent, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from paper_scanner.core.image_ops import qimage_to_bgr


class ScreenSnippingOverlay(QWidget):
    """Captures the desktop and lets the user drag a rectangle to OCR any screen area."""

    captured = Signal(object)  # emits BGR numpy array
    cancelled = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._screenshot: Optional[QPixmap] = None
        self._origin: Optional[QPoint] = None
        self._current: Optional[QPoint] = None

    def begin_capture(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            self.cancelled.emit()
            return
        self._screenshot = screen.grabWindow(0)
        geo = screen.geometry()
        self.setGeometry(geo)
        self._origin = None
        self._current = None
        self.showFullScreen()
        self.activateWindow()
        self.raise_()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            self.cancelled.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            self.hide()
            self.cancelled.emit()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._origin is not None:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._origin is not None and self._current is not None:
            rect = QRect(self._origin, self._current).normalized()
            self.hide()
            if self._screenshot is not None and rect.width() >= 8 and rect.height() >= 8:
                dpr = self._screenshot.devicePixelRatio()
                scaled = QRect(
                    int(rect.x() * dpr),
                    int(rect.y() * dpr),
                    int(rect.width() * dpr),
                    int(rect.height() * dpr),
                )
                cropped = self._screenshot.copy(scaled)
                bgr = qimage_to_bgr(cropped.toImage())
                self.captured.emit(bgr)
            else:
                self.cancelled.emit()

    def paintEvent(self, event) -> None:
        if self._screenshot is None:
            return
        p = QPainter(self)
        p.drawPixmap(self.rect(), self._screenshot)
        p.fillRect(self.rect(), QColor(0, 0, 0, 105))

        if self._origin is not None and self._current is not None:
            sel = QRect(self._origin, self._current).normalized()
            dpr = self._screenshot.devicePixelRatio()
            src = QRect(
                int(sel.x() * dpr),
                int(sel.y() * dpr),
                int(sel.width() * dpr),
                int(sel.height() * dpr),
            )
            p.drawPixmap(sel, self._screenshot, src)
            p.setPen(QPen(QColor("#0A84FF"), 2))
            p.drawRect(sel)
            p.setPen(QColor("#FFFFFF"))
            p.drawText(sel.topLeft() + QPoint(4, -6), f"{sel.width()} x {sel.height()} px")
        else:
            p.setPen(QColor("#FFFFFF"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Drag to capture text area • Press Esc to cancel")
