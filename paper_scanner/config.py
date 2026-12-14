"""Persistent application configuration manager."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from paper_scanner.paths import get_data_dir


@dataclass
class AppConfig:
    ui_language: str = "en"  # "en" (default macOS Finder style) or "id"
    theme: str = "light"  # "light" (default) or "dark"
    ocr_mode: str = "hybrid"  # "printed", "handwriting", "hybrid"
    ocr_language: str = "id+en"  # "id+en", "en", "id"
    show_perspective_modal: bool = True
    author_capture_threshold: float = 0.72
    enable_adaptive_memory: bool = True
    active_style_profile: str = "Default"
    watch_folder_enabled: bool = False
    watch_folder_path: str = ""
    watch_folder_output: str = ""
    minimize_to_tray: bool = False
    global_hotkey: str = "Ctrl+Shift+O"
    custom_det_model: str = ""
    custom_rec_model: str = ""
    custom_cls_model: str = ""
    custom_trocr_dir: str = ""
    auto_save_enabled: bool = True

    @classmethod
    def config_path(cls) -> Path:
        return get_data_dir() / "config.json"

    @classmethod
    def load(cls) -> "AppConfig":
        path = cls.config_path()
        if not path.exists():
            cfg = cls()
            cfg.save()
            return cfg
        try:
            raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
            return cls(**valid)
        except Exception:
            return cls()

    def save(self) -> None:
        path = self.config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
