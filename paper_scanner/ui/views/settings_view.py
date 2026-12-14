"""Settings View: Bilingual UI, Light/Dark Theme, Author Threshold, Watch Folder, Hotkey, Tray, and Custom ONNX Model Hot-Swap."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from paper_scanner.config import AppConfig
from paper_scanner.core.adaptive_memory import AdaptiveMemoryStore
from paper_scanner.i18n import I18nManager
from paper_scanner.paths import get_app_root, get_memory_dir, get_models_dir


class SettingsView(QWidget):
    settings_saved = Signal(object)  # emits AppConfig
    language_changed_live = Signal(str)  # real-time EN / ID switch without restart
    theme_changed_live = Signal(str)  # real-time light / dark switch without restart

    def __init__(
        self,
        config: AppConfig,
        i18n: I18nManager,
        memory: AdaptiveMemoryStore,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.i18n = i18n
        self.memory = memory
        self._loading = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        container = QWidget()
        root = QVBoxLayout(container)
        root.setContentsMargins(20, 14, 20, 18)
        root.setSpacing(14)

        self.lbl_title = QLabel()
        self.lbl_title.setStyleSheet("font-size: 16px; font-weight: 700;")
        root.addWidget(self.lbl_title)

        # ---- Group 1: Appearance & Language (Real-Time) ----
        self.grp_ui = QGroupBox()
        f_ui = QFormLayout(self.grp_ui)

        self.lbl_lang_row = QLabel()
        self.combo_lang = QComboBox()
        self.combo_lang.addItem("English (macOS Finder Style)", "en")
        self.combo_lang.addItem("Bahasa Indonesia", "id")

        self.lbl_theme_row = QLabel()
        self.combo_theme = QComboBox()
        self.combo_theme.addItem("☀ Light", "light")
        self.combo_theme.addItem("🌙 Dark", "dark")

        self.chk_persp = QCheckBox()

        f_ui.addRow(self.lbl_lang_row, self.combo_lang)
        f_ui.addRow(self.lbl_theme_row, self.combo_theme)
        f_ui.addRow("", self.chk_persp)
        root.addWidget(self.grp_ui)

        # ---- Group 2: OCR, Author Mode & Adaptive Memory ----
        self.grp_ocr = QGroupBox()
        f_ocr = QFormLayout(self.grp_ocr)

        self.chk_adaptive = QCheckBox()
        self.lbl_profile_row = QLabel()
        self.combo_profile = QComboBox()

        self.lbl_thresh_row = QLabel()
        th_row = QHBoxLayout()
        self.sl_thresh = QSlider(Qt.Orientation.Horizontal)
        self.sl_thresh.setRange(40, 95)
        self.lbl_thresh_val = QLabel("72%")
        self.sl_thresh.valueChanged.connect(lambda v: self.lbl_thresh_val.setText(f"{v}%"))
        th_row.addWidget(self.sl_thresh, 1)
        th_row.addWidget(self.lbl_thresh_val)

        f_ocr.addRow("", self.chk_adaptive)
        f_ocr.addRow(self.lbl_profile_row, self.combo_profile)
        f_ocr.addRow(self.lbl_thresh_row, th_row)
        root.addWidget(self.grp_ocr)

        # ---- Group 3: Windows Automation (Watch Folder, Tray, Hotkey) ----
        self.grp_win = QGroupBox()
        f_win = QFormLayout(self.grp_win)

        self.chk_watch = QCheckBox()
        self.lbl_wf_row = QLabel()
        wf_row = QHBoxLayout()
        self.edit_watch = QLineEdit()
        self.btn_wf = QPushButton()
        self.btn_wf.clicked.connect(self._pick_watch_dir)
        wf_row.addWidget(self.edit_watch, 1)
        wf_row.addWidget(self.btn_wf)

        self.lbl_hotkey_row = QLabel()
        self.edit_hotkey = QLineEdit()
        self.chk_tray = QCheckBox()
        self.chk_autosave = QCheckBox()

        lbl_portable = QLabel(
            f"Portable Root: {get_app_root()}\nModels Folder (100% Offline): {get_models_dir()}\nMemory Bank Folder: {get_memory_dir()}"
        )
        lbl_portable.setStyleSheet("font-size: 11px; color: #6B7280;")

        f_win.addRow("", self.chk_watch)
        f_win.addRow(self.lbl_wf_row, wf_row)
        f_win.addRow(self.lbl_hotkey_row, self.edit_hotkey)
        f_win.addRow("", self.chk_tray)
        f_win.addRow("", self.chk_autosave)
        f_win.addRow("Offline Portable Paths:", lbl_portable)
        root.addWidget(self.grp_win)

        # ---- Group 4: Custom ONNX Model Hot-Swap ----
        self.grp_mod = QGroupBox()
        f_mod = QFormLayout(self.grp_mod)
        self.edit_det = self._path_picker_row(f_mod, "Custom RapidOCR Det (.onnx):", is_dir=False)
        self.edit_rec = self._path_picker_row(f_mod, "Custom RapidOCR Rec (.onnx):", is_dir=False)
        self.edit_cls = self._path_picker_row(f_mod, "Custom RapidOCR Cls (.onnx):", is_dir=False)
        self.edit_trocr = self._path_picker_row(f_mod, "Custom TrOCR ONNX Dir:", is_dir=True)
        root.addWidget(self.grp_mod)

        # Save Button
        foot = QHBoxLayout()
        foot.addStretch(1)
        self.btn_save = QPushButton()
        self.btn_save.setObjectName("PrimaryBtn")
        self.btn_save.setFixedHeight(34)
        self.btn_save.clicked.connect(self._save)
        foot.addWidget(self.btn_save)
        root.addLayout(foot)
        root.addStretch(1)

        scroll.setWidget(container)
        outer.addWidget(scroll)

        # Real-time language & theme switching (instant without restart)
        self.combo_lang.currentIndexChanged.connect(self._on_lang_changed_live)
        self.combo_theme.currentIndexChanged.connect(self._on_theme_changed_live)

        self.i18n.language_changed.connect(lambda _: self.retranslate())
        self.load_from_config(config)
        self.retranslate()

    def _path_picker_row(self, form: QFormLayout, label: str, is_dir: bool) -> QLineEdit:
        row = QHBoxLayout()
        ed = QLineEdit()
        ed.setPlaceholderText("Leave empty to use bundled offline model")
        btn = QPushButton("Browse...")
        if is_dir:
            btn.clicked.connect(lambda: self._browse_dir(ed))
        else:
            btn.clicked.connect(lambda: self._browse_onnx(ed))
        row.addWidget(ed, 1)
        row.addWidget(btn)
        form.addRow(label, row)
        return ed

    def _browse_onnx(self, edit: QLineEdit) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Select Custom ONNX Model", "", "ONNX Model (*.onnx)")
        if p:
            edit.setText(p)

    def _browse_dir(self, edit: QLineEdit) -> None:
        p = QFileDialog.getExistingDirectory(self, "Select Custom TrOCR ONNX Model Folder")
        if p:
            edit.setText(p)

    def _pick_watch_dir(self) -> None:
        p = QFileDialog.getExistingDirectory(self, "Select Watch Folder")
        if p:
            self.edit_watch.setText(p)

    def _on_lang_changed_live(self, _idx: int) -> None:
        if self._loading:
            return
        lang = str(self.combo_lang.currentData() or "en")
        self.config.ui_language = lang
        self.config.save()
        self.language_changed_live.emit(lang)

    def _on_theme_changed_live(self, _idx: int) -> None:
        if self._loading:
            return
        theme = str(self.combo_theme.currentData() or "light")
        self.config.theme = theme
        self.config.save()
        self.theme_changed_live.emit(theme)

    def set_theme_silently(self, theme: str) -> None:
        idx_t = self.combo_theme.findData(theme)
        if idx_t >= 0:
            self.combo_theme.blockSignals(True)
            self.combo_theme.setCurrentIndex(idx_t)
            self.combo_theme.blockSignals(False)

    def retranslate(self) -> None:
        t = self.i18n.t
        self.lbl_title.setText(f"⚙ {t('settings_title')}")
        self.grp_ui.setTitle(t("settings_grp_general"))
        self.grp_ocr.setTitle(t("settings_grp_ocr"))
        self.grp_win.setTitle(t("settings_grp_automation"))
        self.grp_mod.setTitle(t("settings_grp_models"))
        self.lbl_lang_row.setText(f"{t('settings_ui_lang')}:")
        self.lbl_theme_row.setText(f"{t('settings_theme')}:")
        self.combo_theme.setItemText(0, f"☀ {t('settings_light')}")
        self.combo_theme.setItemText(1, f"🌙 {t('settings_dark')}")
        self.chk_persp.setText(t("settings_persp_default"))
        self.chk_adaptive.setText(t("settings_adaptive"))
        self.lbl_profile_row.setText(f"{t('memory_profile')}:")
        self.lbl_thresh_row.setText(f"{t('settings_threshold')}:")
        self.chk_watch.setText(t("settings_watch"))
        self.lbl_wf_row.setText(t("settings_watch_folder"))
        self.btn_wf.setText(t("settings_browse"))
        self.lbl_hotkey_row.setText(f"{t('settings_hotkey')}:")
        self.chk_tray.setText(t("settings_tray"))
        self.chk_autosave.setText("Auto-Save Draft & Crash Recovery" if self.i18n.lang == "en" else "Auto-Save Draf & Pemulihan Crash")
        self.btn_save.setText(f"✓ {t('settings_save')}")

    def load_from_config(self, cfg: AppConfig) -> None:
        self._loading = True
        try:
            self.config = cfg
            idx_l = self.combo_lang.findData(cfg.ui_language)
            if idx_l >= 0:
                self.combo_lang.setCurrentIndex(idx_l)
            idx_t = self.combo_theme.findData(cfg.theme)
            if idx_t >= 0:
                self.combo_theme.setCurrentIndex(idx_t)
            self.chk_persp.setChecked(cfg.show_perspective_modal)
            self.chk_adaptive.setChecked(cfg.enable_adaptive_memory)
            self.combo_profile.clear()
            for p in self.memory.list_profiles():
                self.combo_profile.addItem(p)
            idx_p = self.combo_profile.findText(cfg.active_style_profile)
            if idx_p >= 0:
                self.combo_profile.setCurrentIndex(idx_p)
            self.sl_thresh.setValue(int(round(cfg.author_capture_threshold * 100)))
            self.chk_watch.setChecked(cfg.watch_folder_enabled)
            self.edit_watch.setText(cfg.watch_folder_path)
            self.edit_hotkey.setText(cfg.global_hotkey)
            self.chk_tray.setChecked(cfg.minimize_to_tray)
            self.chk_autosave.setChecked(cfg.auto_save_enabled)
            self.edit_det.setText(cfg.custom_det_model)
            self.edit_rec.setText(cfg.custom_rec_model)
            self.edit_cls.setText(cfg.custom_cls_model)
            self.edit_trocr.setText(cfg.custom_trocr_dir)
        finally:
            self._loading = False

    def _save(self) -> None:
        self.config.ui_language = str(self.combo_lang.currentData() or "en")
        self.config.theme = str(self.combo_theme.currentData() or "light")
        self.config.show_perspective_modal = self.chk_persp.isChecked()
        self.config.enable_adaptive_memory = self.chk_adaptive.isChecked()
        self.config.active_style_profile = self.combo_profile.currentText() or "Default"
        self.config.author_capture_threshold = self.sl_thresh.value() / 100.0
        self.config.watch_folder_enabled = self.chk_watch.isChecked()
        self.config.watch_folder_path = self.edit_watch.text().strip()
        self.config.global_hotkey = self.edit_hotkey.text().strip() or "Ctrl+Shift+O"
        self.config.minimize_to_tray = self.chk_tray.isChecked()
        self.config.auto_save_enabled = self.chk_autosave.isChecked()
        self.config.custom_det_model = self.edit_det.text().strip()
        self.config.custom_rec_model = self.edit_rec.text().strip()
        self.config.custom_cls_model = self.edit_cls.text().strip()
        self.config.custom_trocr_dir = self.edit_trocr.text().strip()
        self.config.save()
        self.settings_saved.emit(self.config)
