"""macOS Finder-style Quick Look modal triggered by Spacebar."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from paper_scanner.core.image_ops import bgr_to_qimage


class QuickLookDialog(QDialog):
    """Instant Finder-like preview dialog (Spacebar / Esc closes cleanly)."""

    def __init__(
        self,
        title: str,
        image_bgr: Optional[np.ndarray],
        text_content: str,
        meta: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Quick Look — {title}")
        self.resize(840, 560)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        head = QHBoxLayout()
        lbl_t = QLabel(title)
        lbl_t.setStyleSheet("font-weight: 700; font-size: 14px;")
        lbl_m = QLabel(meta)
        lbl_m.setStyleSheet("color: #6B7280; font-size: 12px;")
        head.addWidget(lbl_t)
        head.addStretch(1)
        head.addWidget(lbl_m)
        root.addLayout(head)

        split = QSplitter(Qt.Orientation.Horizontal)
        lbl_img = QLabel()
        lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_img.setStyleSheet("border: 1px solid #E2E5EB; border-radius: 8px; background: #F3F4F6;")
        if image_bgr is not None and image_bgr.size > 0:
            pix = QPixmap.fromImage(bgr_to_qimage(image_bgr)).scaled(
                440, 440, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            lbl_img.setPixmap(pix)
        else:
            lbl_img.setText("No preview image")
        split.addWidget(lbl_img)

        txt = QPlainTextEdit()
        txt.setPlainText(text_content)
        txt.setReadOnly(True)
        split.addWidget(txt)
        split.setSizes([420, 380])
        root.addWidget(split, 1)

        foot = QHBoxLayout()
        lbl_tip = QLabel("Press Space or Esc to close")
        lbl_tip.setStyleSheet("font-size: 11px; color: #6B7280;")
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        foot.addWidget(lbl_tip)
        foot.addStretch(1)
        foot.addWidget(btn_close)
        root.addLayout(foot)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Escape):
            self.accept()
            event.accept()
            return
        super().keyPressEvent(event)
