"""2-second Hover Info Card system for Paper Scanner menus and controls."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer
from PySide6.QtGui import QCursor, QGuiApplication
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from paper_scanner.i18n import I18nManager


class HoverInfoCard(QFrame):
    """Sleek themed floating info card shown after hovering >= 2 seconds on any menu."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.ToolTip
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint,
        )
        self.setObjectName("HoverInfoCard")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setMaximumWidth(300)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(11, 9, 11, 9)
        lay.setSpacing(4)

        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("HoverInfoTitle")
        self.lbl_title.setWordWrap(True)

        self.lbl_body = QLabel()
        self.lbl_body.setObjectName("HoverInfoBody")
        self.lbl_body.setWordWrap(True)

        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_body)

    def set_content(self, title: str, body: str) -> None:
        self.lbl_title.setText(title)
        self.lbl_body.setText(body)
        self.adjustSize()


class HoverInfoManager(QObject):
    """Installs a 2000 ms (2-second) hover event filter across registered menu widgets."""

    HOVER_DELAY_MS: int = 2000

    def __init__(self, i18n: I18nManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.i18n = i18n
        self._widgets: dict[int, tuple[QWidget, str]] = {}
        self._active_widget: Optional[QWidget] = None
        self._active_key: str = ""
        self.card = HoverInfoCard(parent)
        self.card.hide()

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(self.HOVER_DELAY_MS)
        self.timer.timeout.connect(self._on_timer_fired)

        self.i18n.language_changed.connect(self._on_language_changed)

    def register(self, widget: QWidget, help_key: str) -> None:
        wid = id(widget)
        if wid not in self._widgets:
            widget.installEventFilter(self)
            widget.destroyed.connect(lambda _obj=None, k=wid: self._unregister_id(k))
        self._widgets[wid] = (widget, help_key)

    def _unregister_id(self, wid: int) -> None:
        entry = self._widgets.pop(wid, None)
        if entry is not None and entry[0] is self._active_widget:
            self.hide_card()

    def hide_card(self) -> None:
        self.timer.stop()
        self._active_widget = None
        self._active_key = ""
        self.card.hide()

    def _on_language_changed(self, _lang: str) -> None:
        if self.card.isVisible() and self._active_key:
            title, body = self.i18n.help_info(self._active_key)
            if body:
                self.card.set_content(title, body)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        wid = id(watched)
        entry = self._widgets.get(wid)
        if entry is None:
            return False

        etype = event.type()
        if etype == QEvent.Type.Enter:
            self._active_widget, self._active_key = entry
            self.card.hide()
            self.timer.start(self.HOVER_DELAY_MS)
        elif etype in (
            QEvent.Type.Leave,
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonDblClick,
            QEvent.Type.Wheel,
            QEvent.Type.Hide,
            QEvent.Type.Close,
        ):
            if self._active_widget is watched:
                self.hide_card()
        return False

    def _show_for_widget(self, widget: QWidget, help_key: str) -> None:
        title, body = self.i18n.help_info(help_key)
        if not body:
            return
        self.card.set_content(title, body)
        self.card.adjustSize()

        # Position cleanly below (or above if near bottom) the target widget
        top_left = widget.mapToGlobal(QPoint(0, widget.height() + 6))
        screen = QGuiApplication.screenAt(top_left) or QGuiApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            x = min(max(geo.left() + 8, top_left.x()), geo.right() - self.card.width() - 8)
            y = top_left.y()
            if y + self.card.height() > geo.bottom() - 8:
                y = widget.mapToGlobal(QPoint(0, 0)).y() - self.card.height() - 6
            y = max(geo.top() + 8, y)
            self.card.move(x, y)
        else:
            self.card.move(top_left)
        self.card.show()

    def _on_timer_fired(self) -> None:
        w = self._active_widget
        if w is None or not w.isVisible():
            self.hide_card()
            return
        # Ensure cursor is still inside the widget's global rect
        gpos = QCursor.pos()
        rect = w.rect()
        top_left = w.mapToGlobal(rect.topLeft())
        if not rect.translated(top_left).contains(gpos):
            self.hide_card()
            return
        self._show_for_widget(w, self._active_key)

    def trigger_now_for(self, widget: QWidget) -> bool:
        """Helper for deterministic inspection/testing of the hover info card."""
        entry = self._widgets.get(id(widget))
        if entry is None:
            return False
        self._active_widget, self._active_key = entry
        self._show_for_widget(entry[0], entry[1])
        return self.card.isVisible()
