"""Windows 11 DWM native rounded corners, drop shadow, and AppUserModelID for taskbar icon."""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtCore import QRect
from PySide6.QtGui import QPainterPath, QRegion
from PySide6.QtWidgets import QWidget

DWMWA_NCRENDERING_POLICY = 2
DWMNCRP_ENABLED = 2
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWCP_DEFAULT = 0
DWMWCP_DONOTROUND = 1
DWMWCP_ROUND = 2
DWMWA_BORDER_COLOR = 34


class _MARGINS(ctypes.Structure):
    _fields_ = [
        ("cxLeftWidth", ctypes.c_int),
        ("cxRightWidth", ctypes.c_int),
        ("cyTopHeight", ctypes.c_int),
        ("cyBottomHeight", ctypes.c_int),
    ]


def set_app_user_model_id(app_id: str = "PaperScanner.App.1") -> bool:
    """Ensure Windows taskbar uses Paper Scanner's own icon & pinning group instead of Python's."""
    if sys.platform != "win32":
        return False
    try:
        res = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
        return res == 0
    except Exception:
        return False


def apply_windows_rounded_corners(widget: QWidget, rounded: bool = True, dark: bool = False) -> bool:
    """Apply native Windows 11 DWM rounded corners & subtle shadow (preserves Snap Layouts & resize)."""
    if sys.platform != "win32":
        return False
    try:
        hwnd = int(widget.winId())
        if not hwnd:
            return False
        dwmapi = ctypes.windll.dwmapi

        # 1. Native Windows 11 rounded corners (or square when maximized)
        pref = ctypes.c_int(DWMWCP_ROUND if rounded else DWMWCP_DONOTROUND)
        hr = dwmapi.DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            ctypes.byref(pref),
            ctypes.sizeof(pref),
        )

        # 2. Subtle hairline DWM border matching Light/Dark theme (COLORREF = 0x00BBGGRR)
        border_col = ctypes.c_uint(0x003D342F if dark else 0x00E3DCD8)
        dwmapi.DwmSetWindowAttribute(
            hwnd,
            DWMWA_BORDER_COLOR,
            ctypes.byref(border_col),
            ctypes.sizeof(border_col),
        )

        # 3. Enable DWM non-client shadow on frameless window
        ncrp = ctypes.c_int(DWMNCRP_ENABLED)
        dwmapi.DwmSetWindowAttribute(
            hwnd,
            DWMWA_NCRENDERING_POLICY,
            ctypes.byref(ncrp),
            ctypes.sizeof(ncrp),
        )
        margins = _MARGINS(1, 1, 1, 1)
        dwmapi.DwmExtendFrameIntoClientArea(hwnd, ctypes.byref(margins))

        if hr == 0:
            widget.clearMask()
            return True
    except Exception:
        pass

    # Fallback for Windows 10 (no DWMWA_WINDOW_CORNER_PREFERENCE): smooth QRegion mask
    if rounded and not widget.isMaximized():
        path = QPainterPath()
        path.addRoundedRect(QRect(0, 0, widget.width(), widget.height()), 10.0, 10.0)
        widget.setMask(QRegion(path.toFillPolygon().toPolygon()))
    else:
        widget.clearMask()
    return False
