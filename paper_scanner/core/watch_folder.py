"""Background Watch Folder service for automatic document scanning."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".pdf"}


class WatchFolderService(QObject):
    file_detected = Signal(str)

    def __init__(self, parent: QObject | None = None, interval_ms: int = 2500) -> None:
        super().__init__(parent)
        self._folder: Path | None = None
        self._seen: dict[str, int] = {}
        self._pending: dict[str, int] = {}
        self._timer = QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self._poll)

    def start(self, folder_path: str | Path) -> None:
        p = Path(folder_path)
        if not p.exists() or not p.is_dir():
            self.stop()
            return
        self._folder = p
        # Snapshot existing files so we only auto-scan newly arrived files
        self._seen = {
            str(f): f.stat().st_size
            for f in p.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
        }
        self._pending.clear()
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()
        self._folder = None
        self._pending.clear()

    def is_running(self) -> bool:
        return self._timer.isActive()

    def _poll(self) -> None:
        if self._folder is None or not self._folder.exists():
            return
        for f in self._folder.iterdir():
            if not f.is_file() or f.suffix.lower() not in SUPPORTED_EXTS:
                continue
            key = str(f)
            if key in self._seen:
                continue
            try:
                sz = f.stat().st_size
            except OSError:
                continue
            if sz <= 0:
                continue
            # Require file size to remain stable across 2 polls before emitting
            if key in self._pending and self._pending[key] == sz:
                self._pending.pop(key, None)
                self._seen[key] = sz
                self.file_detected.emit(key)
            else:
                self._pending[key] = sz
