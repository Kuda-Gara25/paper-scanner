"""Offline font loader for Plus Jakarta Sans UI typography."""

from __future__ import annotations

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

from paper_scanner.paths import get_assets_dir

_LOADED_FAMILY: str = ""


def load_ui_fonts(app: QApplication | None = None) -> str:
    """Register bundled Plus Jakarta Sans TTF weights into QFontDatabase and set default app font."""
    global _LOADED_FAMILY
    if not _LOADED_FAMILY:
        fonts_dir = get_assets_dir() / "fonts"
        loaded_families: list[str] = []
        if fonts_dir.exists():
            for ttf in sorted(fonts_dir.glob("*.ttf")):
                fid = QFontDatabase.addApplicationFont(str(ttf))
                if fid >= 0:
                    loaded_families.extend(QFontDatabase.applicationFontFamilies(fid))
        _LOADED_FAMILY = loaded_families[0] if loaded_families else "Segoe UI Variable"

    if app is not None:
        font = QFont(_LOADED_FAMILY, 10)
        font.setWeight(QFont.Weight.Normal)
        font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
        app.setFont(font)
    return _LOADED_FAMILY


def get_ui_font_family() -> str:
    return _LOADED_FAMILY or "Plus Jakarta Sans"


def get_mono_font(point_size: int = 9) -> QFont:
    f = QFont("Cascadia Mono", point_size)
    f.setStyleHint(QFont.StyleHint.Monospace)
    return f
