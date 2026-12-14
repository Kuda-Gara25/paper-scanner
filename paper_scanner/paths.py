"""Portable path resolver for both development and PyInstaller frozen builds."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def get_app_root() -> Path:
    """Return root folder where executable (or project root in dev) lives."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_bundle_root() -> Path:
    """Return directory containing bundled read-only resources."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_models_dir() -> Path:
    """Return directory holding offline ONNX models (prefer external portable models/)."""
    ext = get_app_root() / "models"
    if ext.exists():
        return ext
    bundled = get_bundle_root() / "models"
    if bundled.exists():
        return bundled
    ext.mkdir(parents=True, exist_ok=True)
    return ext


def get_assets_dir() -> Path:
    """Return directory containing icons & bundled Plus Jakarta Sans fonts."""
    ext = get_app_root() / "assets"
    if ext.exists():
        return ext
    bundled = get_bundle_root() / "assets"
    if bundled.exists():
        return bundled
    ext.mkdir(parents=True, exist_ok=True)
    return ext


def get_data_dir() -> Path:
    """Return writable portable data directory (next to exe if writable, else APPDATA)."""
    portable_dir = get_app_root() / "data"
    try:
        portable_dir.mkdir(parents=True, exist_ok=True)
        probe = portable_dir / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return portable_dir
    except OSError:
        fallback = Path(os.environ.get("APPDATA", str(Path.home()))) / "PaperScanner"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def get_memory_dir() -> Path:
    """Return directory for persistent Adaptive Memory Bank (DB + glyph patches)."""
    d = get_app_root() / "memory"
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return d
    except OSError:
        d = get_data_dir() / "memory"
        d.mkdir(parents=True, exist_ok=True)
        return d


def get_history_dir() -> Path:
    d = get_data_dir() / "history"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_autosave_dir() -> Path:
    d = get_data_dir() / "autosave"
    d.mkdir(parents=True, exist_ok=True)
    return d
