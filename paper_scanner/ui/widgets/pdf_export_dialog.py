"""Smart PDF Export Dialog with Maximum Quality / Small Quality primary buttons and optional Target Max Size cap."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from paper_scanner.i18n import I18nManager


class SmartPdfExportDialog(QDialog):
    """Export dialog providing Maximum Quality & Small Quality buttons plus an optional Max File Size limit."""

    def __init__(self, i18n: I18nManager, page_count: int = 1, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.i18n = i18n
        self.quality_preset: str = "maximum"  # "maximum" | "small"
        self.pdf_type: str = "vector"  # "vector" (default) | "searchable" | "image" | "text"
        self.max_size_bytes: Optional[int] = None

        self.setWindowTitle(f"{i18n.t('pdf_title')} ({page_count} page{'s' if page_count != 1 else ''})")
        self.setFixedWidth(540)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        # 1. PDF Document Type (Vector Reconstructed is default per Fix Handoff 9)
        lbl_type = QLabel(i18n.t("pdf_mode_label"))
        lbl_type.setStyleSheet("font-weight: 600;")
        root.addWidget(lbl_type)

        self.rb_vector = QRadioButton("Vector Reconstructed PDF (Sharp text, tables, lines & embedded logos — like original)")
        self.rb_searchable = QRadioButton(i18n.t("pdf_type_searchable"))
        self.rb_image = QRadioButton(i18n.t("pdf_type_image"))
        self.rb_text = QRadioButton(i18n.t("pdf_type_text"))
        self.rb_vector.setChecked(True)
        type_grp = QButtonGroup(self)
        for rb in (self.rb_vector, self.rb_searchable, self.rb_image, self.rb_text):
            type_grp.addButton(rb)
            root.addWidget(rb)

        # 2. Primary 2 Quality Buttons: Maximum Quality & Small Quality
        lbl_q = QLabel(i18n.t("pdf_quality_label"))
        lbl_q.setStyleSheet("font-weight: 600; margin-top: 4px;")
        root.addWidget(lbl_q)

        q_row = QHBoxLayout()
        q_row.setSpacing(10)

        self.btn_max = QPushButton(f"★  {i18n.t('pdf_max_quality')}\n{i18n.t('pdf_max_desc')}")
        self.btn_max.setObjectName("QualityCard")
        self.btn_max.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_max.setMinimumHeight(86)

        self.btn_small = QPushButton(f"⚡  {i18n.t('pdf_small_quality')}\n{i18n.t('pdf_small_desc')}")
        self.btn_small.setObjectName("QualityCard")
        self.btn_small.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_small.setMinimumHeight(86)

        self.btn_max.clicked.connect(lambda: self._select_quality("maximum"))
        self.btn_small.clicked.connect(lambda: self._select_quality("small"))
        q_row.addWidget(self.btn_max, 1)
        q_row.addWidget(self.btn_small, 1)
        root.addLayout(q_row)

        # 3. Optional Max PDF Size Cap Box
        opt_frame = QFrame()
        opt_frame.setStyleSheet("QFrame { border: 1px solid #E2E5EB; border-radius: 8px; padding: 6px; }")
        opt_lay = QVBoxLayout(opt_frame)
        opt_lay.setContentsMargins(10, 8, 10, 8)
        opt_lay.setSpacing(8)

        self.chk_limit = QCheckBox(i18n.t("pdf_limit_toggle"))
        self.chk_limit.setStyleSheet("font-weight: 600;")
        self.chk_limit.toggled.connect(self._on_limit_toggled)
        opt_lay.addWidget(self.chk_limit)

        lbl_lim_hint = QLabel(i18n.t("pdf_limit_hint"))
        lbl_lim_hint.setWordWrap(True)
        lbl_lim_hint.setStyleSheet("font-size: 11px; color: #6B7280; border: none;")
        opt_lay.addWidget(lbl_lim_hint)

        self.limit_controls = QWidget()
        lc_lay = QHBoxLayout(self.limit_controls)
        lc_lay.setContentsMargins(0, 0, 0, 0)
        lc_lay.setSpacing(6)

        self.spin_size = QDoubleSpinBox()
        self.spin_size.setRange(0.1, 200.0)
        self.spin_size.setDecimals(2)
        self.spin_size.setValue(1.0)
        self.spin_size.setFixedWidth(92)

        self.combo_unit = QComboBox()
        self.combo_unit.addItems(["MB", "KB"])
        self.combo_unit.setFixedWidth(68)

        lc_lay.addWidget(self.spin_size)
        lc_lay.addWidget(self.combo_unit)

        for label, val, unit in [("500 KB", 500.0, "KB"), ("1 MB", 1.0, "MB"), ("2 MB", 2.0, "MB"), ("5 MB", 5.0, "MB")]:
            chip = QPushButton(label)
            chip.setObjectName("PresetChip")
            chip.clicked.connect(lambda checked=False, v=val, u=unit: self._set_quick_limit(v, u))
            lc_lay.addWidget(chip)

        lc_lay.addStretch(1)
        self.limit_controls.setEnabled(False)
        opt_lay.addWidget(self.limit_controls)
        root.addWidget(opt_frame)

        # Footer buttons
        foot = QHBoxLayout()
        foot.addStretch(1)
        btn_cancel = QPushButton(i18n.t("pdf_cancel_btn"))
        btn_export = QPushButton(f"📄 {i18n.t('pdf_export_btn')}")
        btn_export.setObjectName("PrimaryBtn")
        btn_cancel.clicked.connect(self.reject)
        btn_export.clicked.connect(self._on_export)
        foot.addWidget(btn_cancel)
        foot.addWidget(btn_export)
        root.addLayout(foot)

        self._select_quality("maximum")

    def _select_quality(self, preset: str) -> None:
        self.quality_preset = preset
        for btn, key in ((self.btn_max, "maximum"), (self.btn_small, "small")):
            btn.setProperty("active", key == preset)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _on_limit_toggled(self, checked: bool) -> None:
        self.limit_controls.setEnabled(checked)

    def _set_quick_limit(self, val: float, unit: str) -> None:
        self.chk_limit.setChecked(True)
        self.combo_unit.setCurrentText(unit)
        self.spin_size.setValue(val)

    def _on_export(self) -> None:
        if self.rb_vector.isChecked():
            self.pdf_type = "vector"
        elif self.rb_searchable.isChecked():
            self.pdf_type = "searchable"
        elif self.rb_image.isChecked():
            self.pdf_type = "image"
        else:
            self.pdf_type = "text"

        if self.chk_limit.isChecked():
            val = float(self.spin_size.value())
            if self.combo_unit.currentText() == "MB":
                self.max_size_bytes = int(val * 1024 * 1024)
            else:
                self.max_size_bytes = int(val * 1024)
        else:
            self.max_size_bytes = None
        self.accept()
