"""Right-Click Inline AI Assist Popover for Author Mode (allows correcting & teaching ANY scanned character/word)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from paper_scanner.core.image_ops import bgr_to_qimage
from paper_scanner.i18n import I18nManager


class InlineAIAssistPopup(QFrame):
    """Floating right-click correction bar where Author directly types the true letter/word to teach AI."""

    teach_submitted = Signal(dict, str, bool)  # (payload, correct_text, apply_similar_on_page)
    mark_noise_requested = Signal(dict)
    inspect_requested = Signal(dict)

    def __init__(self, i18n: I18nManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("InlineAssistPopover")
        self.i18n = i18n
        self._payload: dict[str, Any] = {}
        self.setFixedWidth(330)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Header
        self.lbl_header = QLabel()
        self.lbl_header.setStyleSheet("font-weight: 700; font-size: 12px;")
        root.addWidget(self.lbl_header)

        # Glyph preview + OCR guess info
        top_row = QHBoxLayout()
        top_row.setSpacing(10)
        self.lbl_thumb = QLabel()
        self.lbl_thumb.setFixedSize(64, 52)
        self.lbl_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_thumb.setStyleSheet("border: 1px solid #D5D9E0; border-radius: 6px; background: #FFFFFF;")
        top_row.addWidget(self.lbl_thumb)

        info_col = QVBoxLayout()
        info_col.setSpacing(2)
        self.lbl_guess = QLabel()
        self.lbl_guess.setStyleSheet("font-weight: 600;")
        self.lbl_conf = QLabel()
        self.lbl_conf.setStyleSheet("font-size: 11px; color: #6B7280;")
        self.lbl_hc_warn = QLabel()
        self.lbl_hc_warn.setStyleSheet("font-size: 10px; color: #B45309; font-weight: 600;")
        info_col.addWidget(self.lbl_guess)
        info_col.addWidget(self.lbl_conf)
        info_col.addWidget(self.lbl_hc_warn)
        top_row.addLayout(info_col, 1)
        root.addLayout(top_row)

        # Direct inline correction input bar + Teach AI button
        input_row = QHBoxLayout()
        input_row.setSpacing(6)
        self.edit_correct = QLineEdit()
        self.edit_correct.returnPressed.connect(self._submit_single)
        self.btn_teach = QPushButton()
        self.btn_teach.setObjectName("PrimaryBtn")
        self.btn_teach.clicked.connect(self._submit_single)
        input_row.addWidget(self.edit_correct, 1)
        input_row.addWidget(self.btn_teach)
        root.addLayout(input_row)

        # Quick action buttons
        self.btn_apply_page = QPushButton()
        self.btn_apply_page.clicked.connect(self._submit_page)
        root.addWidget(self.btn_apply_page)

        bot_row = QHBoxLayout()
        bot_row.setSpacing(6)
        self.btn_noise = QPushButton()
        self.btn_noise.setObjectName("DangerBtn")
        self.btn_noise.clicked.connect(self._on_noise)
        self.btn_inspect = QPushButton()
        self.btn_inspect.clicked.connect(self._on_inspect)
        bot_row.addWidget(self.btn_noise, 1)
        bot_row.addWidget(self.btn_inspect, 1)
        root.addLayout(bot_row)

        self._retranslate()

    def _retranslate(self) -> None:
        t = self.i18n.t
        self.lbl_header.setText(f"✨ {t('assist_title')}")
        self.edit_correct.setPlaceholderText(t("assist_placeholder"))
        self.btn_teach.setText(t("assist_teach"))
        self.btn_apply_page.setText(f"⚡ {t('assist_apply_page')}")
        self.btn_noise.setText(t("assist_mark_noise"))
        self.btn_inspect.setText(t("assist_open_inspector"))

    def show_for_box(self, payload: dict[str, Any], patch_bgr: Optional[np.ndarray], global_pos: QPoint) -> None:
        self._retranslate()
        self._payload = payload
        guess = str(payload.get("text", ""))
        conf = float(payload.get("confidence", 0.0))
        level = str(payload.get("level", "char")).upper()

        self.lbl_guess.setText(f"{self.i18n.t('assist_ocr_guess')} [{level}]:  \"{guess}\"")
        self.lbl_conf.setText(f"Confidence: {conf * 100:.1f}%")
        if conf >= 0.72:
            self.lbl_hc_warn.setText("⚠ High-Confidence Check: override trains Misread Guard")
            self.lbl_hc_warn.show()
        else:
            self.lbl_hc_warn.hide()

        if patch_bgr is not None and patch_bgr.size > 0:
            pix = QPixmap.fromImage(bgr_to_qimage(patch_bgr)).scaled(
                60, 48, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self.lbl_thumb.setPixmap(pix)
        else:
            self.lbl_thumb.setText("—")

        self.edit_correct.setText(guess)
        self.edit_correct.selectAll()

        self.adjustSize()
        self.move(global_pos + QPoint(8, 8))
        self.show()
        self.edit_correct.setFocus()

    def _submit_single(self) -> None:
        txt = self.edit_correct.text()
        if not txt.strip():
            return
        self.hide()
        self.teach_submitted.emit(self._payload, txt.strip(), False)

    def _submit_page(self) -> None:
        txt = self.edit_correct.text()
        if not txt.strip():
            return
        self.hide()
        self.teach_submitted.emit(self._payload, txt.strip(), True)

    def _on_noise(self) -> None:
        self.hide()
        self.mark_noise_requested.emit(self._payload)

    def _on_inspect(self) -> None:
        self.hide()
        self.inspect_requested.emit(self._payload)
