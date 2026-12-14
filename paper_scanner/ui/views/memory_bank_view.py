"""Finder-style Adaptive Memory Bank Manager with Quick Look (Spacebar), Profiles, Search, Edit, and .ocrmem Backup/Restore."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIcon, QKeyEvent, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from paper_scanner.core.adaptive_memory import AdaptiveMemoryStore, GlyphMemoryEntry
from paper_scanner.core.image_ops import bgr_to_qimage, load_image_bgr
from paper_scanner.i18n import I18nManager
from paper_scanner.ui.widgets.quick_look_dialog import QuickLookDialog


class MemoryBankView(QWidget):
    """Manage all persistently remembered characters/words taught by the Author."""

    memory_changed = Signal()

    def __init__(
        self,
        i18n: I18nManager,
        memory: AdaptiveMemoryStore,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.i18n = i18n
        self.memory = memory
        self._entries: list[GlyphMemoryEntry] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Header & KPI Summary
        head = QHBoxLayout()
        self.lbl_title = QLabel()
        self.lbl_title.setStyleSheet("font-size: 15px; font-weight: 700;")
        self.lbl_stats = QLabel()
        self.lbl_stats.setStyleSheet("font-size: 12px; color: #6B7280;")
        head.addWidget(self.lbl_title)
        head.addStretch(1)
        head.addWidget(self.lbl_stats)
        root.addLayout(head)

        # Controls Bar
        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.combo_profile = QComboBox()
        self.combo_profile.currentTextChanged.connect(self.refresh)
        btn_new_prof = QPushButton("+ Profile")
        btn_new_prof.clicked.connect(self._add_profile)

        self.edit_search = QLineEdit()
        self.edit_search.setObjectName("FinderSearch")
        self.edit_search.setPlaceholderText("🔍 Filter learned writings...")
        self.edit_search.textChanged.connect(self.refresh)

        self.btn_backup = QPushButton()
        self.btn_backup.clicked.connect(self._backup_memory)
        self.btn_restore = QPushButton()
        self.btn_restore.clicked.connect(self._import_memory)
        self.btn_edit = QPushButton("✏ Edit")
        self.btn_edit.clicked.connect(self._edit_selected)
        self.btn_delete = QPushButton()
        self.btn_delete.setObjectName("DangerBtn")
        self.btn_delete.clicked.connect(self._delete_selected)

        bar.addWidget(self.combo_profile)
        bar.addWidget(btn_new_prof)
        bar.addWidget(self.edit_search, 1)
        bar.addWidget(self.btn_edit)
        bar.addWidget(self.btn_backup)
        bar.addWidget(self.btn_restore)
        bar.addWidget(self.btn_delete)
        root.addLayout(bar)

        # Finder-style Table
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels([
            "Patch", "OCR Guess", "Learned Text", "Profile", "Category", "Misread Guard", "Weight", "Hits"
        ])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 68)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setDefaultSectionSize(44)
        self.table.doubleClicked.connect(self._edit_selected)
        root.addWidget(self.table, 1)

        lbl_ql = QLabel("💡 Press Space on any selected memory row for macOS Finder Quick Look preview.")
        lbl_ql.setStyleSheet("font-size: 11px; color: #6B7280;")
        root.addWidget(lbl_ql)

        self.i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()
        self.reload_profiles()
        self.refresh()

    def retranslate(self) -> None:
        t = self.i18n.t
        self.lbl_title.setText(f"🧠 {t('memory_title')}")
        self.btn_backup.setText(f"💾 {t('memory_backup')}")
        self.btn_restore.setText(f"📥 {t('memory_restore')}")
        self.btn_delete.setText(t("memory_delete"))

    def reload_profiles(self) -> None:
        cur = self.combo_profile.currentText()
        self.combo_profile.blockSignals(True)
        self.combo_profile.clear()
        self.combo_profile.addItem("All")
        for p in self.memory.list_profiles():
            self.combo_profile.addItem(p)
        idx = self.combo_profile.findText(cur)
        self.combo_profile.setCurrentIndex(idx if idx >= 0 else 0)
        self.combo_profile.blockSignals(False)

    def refresh(self) -> None:
        prof = self.combo_profile.currentText() or "All"
        self._entries = self.memory.list_glyph_memories(profile=prof, search=self.edit_search.text())
        stats = self.memory.get_stats()
        self.lbl_stats.setText(
            f"Learned: {stats['glyph_count']}  •  Adaptive Hits: {stats['total_hits']}  •  "
            f"Misread Guards: {stats['high_conf_misreads']}  •  Word Rules: {stats['word_rules']}"
        )

        self.table.setRowCount(len(self._entries))
        for r, e in enumerate(self._entries):
            thumb_item = QTableWidgetItem("")
            p = self.memory.resolve_patch_path(e.patch_path)
            if p:
                pix = QPixmap.fromImage(bgr_to_qimage(load_image_bgr(p))).scaled(
                    52, 36, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
                thumb_item.setIcon(QIcon(pix))
            self.table.setItem(r, 0, thumb_item)
            self.table.setItem(r, 1, QTableWidgetItem(e.ocr_guess or "—"))
            self.table.setItem(r, 2, QTableWidgetItem("[NOISE]" if e.is_noise else e.correct_text))
            self.table.setItem(r, 3, QTableWidgetItem(e.profile))
            self.table.setItem(r, 4, QTableWidgetItem(e.category))
            self.table.setItem(r, 5, QTableWidgetItem("Yes" if e.is_high_conf_misread else "No"))
            self.table.setItem(r, 6, QTableWidgetItem(f"{e.weight:.2f}"))
            self.table.setItem(r, 7, QTableWidgetItem(str(e.hit_count)))

    def _add_profile(self) -> None:
        name, ok = QInputDialog.getText(self, "New Writing Style Profile", "Profile name (e.g. Lecture Notes):")
        if ok and name.strip():
            self.memory.add_profile(name.strip())
            self.reload_profiles()
            self.combo_profile.setCurrentText(name.strip())
            self.memory_changed.emit()

    def _edit_selected(self) -> None:
        row = self.table.currentRow()
        if not (0 <= row < len(self._entries)):
            return
        e = self._entries[row]
        new_txt, ok = QInputDialog.getText(self, "Edit Learned Text", "Correct text:", text=e.correct_text)
        if ok:
            self.memory.update_glyph_memory(e.id, new_txt.strip(), e.category, e.notes)
            self.refresh()
            self.memory_changed.emit()

    def _delete_selected(self) -> None:
        row = self.table.currentRow()
        if not (0 <= row < len(self._entries)):
            return
        e = self._entries[row]
        self.memory.delete_glyph_memory(e.id)
        self.refresh()
        self.memory_changed.emit()

    def _backup_memory(self) -> None:
        out, _ = QFileDialog.getSaveFileName(self, "Backup Adaptive Memory", "paper_scanner_memory.ocrmem", "OCR Memory Backup (*.ocrmem *.zip)")
        if not out:
            return
        p = self.memory.export_backup(out)
        QMessageBox.information(self, "Memory Backed Up", f"Saved persistent memory backup to:\n{p}")

    def _import_memory(self) -> None:
        src, _ = QFileDialog.getOpenFileName(self, "Import Adaptive Memory", "", "OCR Memory Backup (*.ocrmem *.zip)")
        if not src:
            return
        try:
            count = self.memory.import_backup(src)
            self.reload_profiles()
            self.refresh()
            self.memory_changed.emit()
            QMessageBox.information(self, "Memory Imported", f"Successfully merged {count} learned entries into Memory Bank.")
        except Exception as exc:
            QMessageBox.warning(self, "Import Failed", str(exc))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space:
            row = self.table.currentRow()
            if 0 <= row < len(self._entries):
                e = self._entries[row]
                p = self.memory.resolve_patch_path(e.context_path) or self.memory.resolve_patch_path(e.patch_path)
                img = load_image_bgr(p) if p else None
                txt = (
                    f"Learned Text: {e.correct_text}\n"
                    f"Original OCR Guess: {e.ocr_guess} ({e.ocr_confidence * 100:.1f}%)\n"
                    f"Profile: {e.profile}\nCategory: {e.category}\n"
                    f"High-Confidence Misread Guard: {e.is_high_conf_misread}\n"
                    f"Weight: {e.weight:.2f} | Adaptive Hits: {e.hit_count}\nNotes: {e.notes}"
                )
                dlg = QuickLookDialog(f"Memory #{e.id}", img, txt, e.source_doc, self)
                dlg.exec()
                event.accept()
                return
        super().keyPressEvent(event)
