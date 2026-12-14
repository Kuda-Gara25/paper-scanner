"""Batch Scanning Queue & Scan History view with macOS Finder Quick Look (Spacebar)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from paper_scanner.core.image_ops import load_image_bgr
from paper_scanner.core.storage import HistoryEntry, HistoryStore
from paper_scanner.i18n import I18nManager
from paper_scanner.ui.widgets.quick_look_dialog import QuickLookDialog


class BatchHistoryView(QWidget):
    """Handles multi-file Batch OCR Queue and searchable Scan History."""

    batch_start_requested = Signal(list)  # list of file paths
    history_open_requested = Signal(object)  # HistoryEntry
    history_changed = Signal()

    def __init__(
        self,
        i18n: I18nManager,
        history: HistoryStore,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.i18n = i18n
        self.history = history
        self._batch_files: list[str] = []
        self._history_items: list[HistoryEntry] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        self.lbl_title = QLabel()
        self.lbl_title.setStyleSheet("font-size: 15px; font-weight: 700;")
        root.addWidget(self.lbl_title)

        self.tabs = QTabWidget()

        # Tab 1: Batch Queue
        t_batch = QWidget()
        b_lay = QVBoxLayout(t_batch)
        b_lay.setContentsMargins(10, 10, 10, 10)
        b_lay.setSpacing(8)

        b_top = QHBoxLayout()
        self.btn_add_files = QPushButton()
        self.btn_add_files.clicked.connect(self._add_batch_files)
        self.btn_clear_batch = QPushButton("Clear Queue")
        self.btn_clear_batch.clicked.connect(self._clear_batch)
        self.btn_start_batch = QPushButton()
        self.btn_start_batch.setObjectName("PrimaryBtn")
        self.btn_start_batch.clicked.connect(self._start_batch)
        b_top.addWidget(self.btn_add_files)
        b_top.addWidget(self.btn_clear_batch)
        b_top.addStretch(1)
        b_top.addWidget(self.btn_start_batch)
        b_lay.addLayout(b_top)

        self.list_batch = QListWidget()
        b_lay.addWidget(self.list_batch, 1)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.lbl_batch_status = QLabel("Idle")
        self.lbl_batch_status.setStyleSheet("font-size: 12px; color: #6B7280;")
        b_lay.addWidget(self.progress)
        b_lay.addWidget(self.lbl_batch_status)

        # Tab 2: Scan History
        t_hist = QWidget()
        h_lay = QVBoxLayout(t_hist)
        h_lay.setContentsMargins(10, 10, 10, 10)
        h_lay.setSpacing(8)

        h_top = QHBoxLayout()
        self.edit_hsearch = QLineEdit()
        self.edit_hsearch.setObjectName("FinderSearch")
        self.edit_hsearch.setPlaceholderText("🔍 Search scan history...")
        self.edit_hsearch.textChanged.connect(self.refresh_history)
        btn_open_hist = QPushButton("Open in Scanner")
        btn_open_hist.clicked.connect(self._open_selected_history)
        btn_del_hist = QPushButton("Delete")
        btn_del_hist.setObjectName("DangerBtn")
        btn_del_hist.clicked.connect(self._delete_selected_history)
        h_top.addWidget(self.edit_hsearch, 1)
        h_top.addWidget(btn_open_hist)
        h_top.addWidget(btn_del_hist)
        h_lay.addLayout(h_top)

        self.table_hist = QTableWidget(0, 5)
        self.table_hist.setHorizontalHeaderLabels(["Document", "Pages", "Words", "Mode", "Date"])
        self.table_hist.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_hist.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table_hist.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table_hist.setAlternatingRowColors(True)
        self.table_hist.doubleClicked.connect(self._open_selected_history)
        h_lay.addWidget(self.table_hist, 1)

        self.tabs.addTab(t_batch, "")
        self.tabs.addTab(t_hist, "")
        root.addWidget(self.tabs, 1)

        self.i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()
        self.refresh_history()

    def retranslate(self) -> None:
        t = self.i18n.t
        self.lbl_title.setText(f"🗂 {t('batch_title')}")
        self.btn_add_files.setText(f"+ {t('batch_add_files')}")
        self.btn_start_batch.setText(f"▶ {t('batch_start')}")
        self.tabs.setTabText(0, t("batch_tab_queue"))
        self.tabs.setTabText(1, t("batch_tab_history"))

    def _add_batch_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Images or PDFs for Batch Scan",
            "",
            "Documents (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff *.pdf)",
        )
        for f in files:
            if f not in self._batch_files:
                self._batch_files.append(f)
                self.list_batch.addItem(f)

    def _clear_batch(self) -> None:
        self._batch_files.clear()
        self.list_batch.clear()
        self.progress.setValue(0)
        self.lbl_batch_status.setText("Idle")

    def _start_batch(self) -> None:
        if not self._batch_files:
            return
        self.progress.setRange(0, len(self._batch_files))
        self.progress.setValue(0)
        self.batch_start_requested.emit(list(self._batch_files))

    def update_batch_progress(self, done: int, total: int, message: str) -> None:
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(done)
        self.lbl_batch_status.setText(message)

    def refresh_history(self) -> None:
        self._history_items = self.history.list_entries(search=self.edit_hsearch.text())
        self.table_hist.setRowCount(len(self._history_items))
        for r, item in enumerate(self._history_items):
            dt = time.strftime("%Y-%m-%d %H:%M", time.localtime(item.created_at))
            self.table_hist.setItem(r, 0, QTableWidgetItem(item.title))
            self.table_hist.setItem(r, 1, QTableWidgetItem(str(item.page_count)))
            self.table_hist.setItem(r, 2, QTableWidgetItem(str(item.word_count)))
            self.table_hist.setItem(r, 3, QTableWidgetItem(item.ocr_mode))
            self.table_hist.setItem(r, 4, QTableWidgetItem(dt))

    def _open_selected_history(self) -> None:
        row = self.table_hist.currentRow()
        if 0 <= row < len(self._history_items):
            self.history_open_requested.emit(self._history_items[row])

    def _delete_selected_history(self) -> None:
        row = self.table_hist.currentRow()
        if 0 <= row < len(self._history_items):
            self.history.delete_entry(self._history_items[row].id)
            self.refresh_history()
            self.history_changed.emit()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space:
            if self.tabs.currentIndex() == 1:
                row = self.table_hist.currentRow()
                if 0 <= row < len(self._history_items):
                    h = self._history_items[row]
                    prev = self.history.resolve_preview(h.preview_path)
                    img = load_image_bgr(prev) if prev else None
                    dlg = QuickLookDialog(h.title, img, h.text_content, f"{h.page_count} page(s) • {h.word_count} words", self)
                    dlg.exec()
                    event.accept()
                    return
            else:
                row = self.list_batch.currentRow()
                if 0 <= row < len(self._batch_files):
                    fp = Path(self._batch_files[row])
                    img = load_image_bgr(fp) if fp.suffix.lower() != ".pdf" else None
                    dlg = QuickLookDialog(fp.name, img, f"Queued file:\n{fp}", f"{fp.stat().st_size // 1024} KB", self)
                    dlg.exec()
                    event.accept()
                    return
        super().keyPressEvent(event)
