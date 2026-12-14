"""Floating 6-level (0%, 20%, 40%, 60%, 80%, 100%) Background Removal bar for right-clicking inline images."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from paper_scanner.core.region_segmenter import BG_REMOVE_LEVELS
from paper_scanner.i18n import I18nManager


class BgRemoveBarPopup(QFrame):
    """Floating right-click bar allowing 6-level background removal (0%–100%) on non-OCR images."""

    strength_selected = Signal(int)

    def __init__(self, i18n: I18nManager, parent: QWidget | None = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint,
        )
        self.setObjectName("BgRemovePopup")
        self.i18n = i18n
        self._current_strength: int = 60
        self.level_buttons: dict[int, QPushButton] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 10)
        outer.setSpacing(6)

        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("BgRemoveTitle")
        outer.addWidget(self.lbl_title)

        row = QHBoxLayout()
        row.setSpacing(5)
        for lvl in BG_REMOVE_LEVELS:
            btn = QPushButton(f"{lvl}%")
            btn.setObjectName("BgStrengthBtn")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, v=lvl: self._choose(v))
            row.addWidget(btn)
            self.level_buttons[lvl] = btn
        outer.addLayout(row)

        self.i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()

    def retranslate(self) -> None:
        self.lbl_title.setText(f"✨ {self.i18n.t('bg_remove_title')}")

    def _set_active_strength(self, strength: int) -> None:
        self._current_strength = strength
        for lvl, btn in self.level_buttons.items():
            btn.setProperty("active", "true" if lvl == strength else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _choose(self, strength: int) -> None:
        self._set_active_strength(strength)
        self.strength_selected.emit(int(strength))
        self.close()

    def popup_at(self, global_pos: QPoint, current_strength: int = 60) -> None:
        self.retranslate()
        self._set_active_strength(current_strength)
        self.adjustSize()

        screen = QGuiApplication.screenAt(global_pos) or QGuiApplication.primaryScreen()
        x, y = global_pos.x(), global_pos.y() + 6
        if screen is not None:
            geo = screen.availableGeometry()
            x = min(max(geo.left() + 8, x), geo.right() - self.width() - 8)
            if y + self.height() > geo.bottom() - 8:
                y = global_pos.y() - self.height() - 6
            y = max(geo.top() + 8, y)
        self.move(x, y)
        self.show()
