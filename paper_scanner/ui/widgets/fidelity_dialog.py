"""Fidelity Comparison Dialog: Side-by-Side & Overlay comparison between original scan and reconstructed document."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from paper_scanner.core.fidelity import compute_fidelity_report, make_overlay_comparison, make_side_by_side
from paper_scanner.core.image_ops import bgr_to_qimage
from paper_scanner.core.layout_model import StructuredDocument, StructuredPage


class FidelityCompareDialog(QDialog):
    """Visual verification dialog comparing reconstructed document layout against original photo."""

    def __init__(
        self,
        orig_bgr: np.ndarray,
        structured_page: StructuredPage,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.structured_page = structured_page
        self.setWindowTitle("Fidelity Check — Compare Reconstructed Layout with Original")
        self.resize(980, 680)

        report = compute_fidelity_report(orig_bgr, structured_page)
        recon_bgr = report["recon_bgr"]
        side_bgr = make_side_by_side(orig_bgr, recon_bgr)
        overlay_bgr = make_overlay_comparison(orig_bgr, recon_bgr)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        head = QHBoxLayout()
        score = report["visual_score_pct"]
        badge_col = "#16A34A" if score >= 75 else ("#D97706" if score >= 55 else "#DC2626")
        lbl_score = QLabel(f"Fidelity Score: {score:.1f}%")
        lbl_score.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {badge_col};")
        lbl_meta = QLabel(
            f"Paper: {report['paper_size']} ({report['dpi']:.0f} DPI)  •  "
            f"Paragraphs: {report['paragraphs']}  •  Tables: {report['tables']}  •  "
            f"Rules: {report['rules']}  •  Figures: {report['figures']}"
        )
        lbl_meta.setStyleSheet("font-size: 12px; color: #6B7280;")
        head.addWidget(lbl_score)
        head.addSpacing(12)
        head.addWidget(lbl_meta)
        head.addStretch(1)
        root.addLayout(head)

        tabs = QTabWidget()
        tabs.addTab(self._make_img_label(side_bgr), "Side-by-Side (Original | Reconstructed)")
        tabs.addTab(self._make_img_label(overlay_bgr), "Overlay (Blue = Original, Red = Reconstructed)")
        root.addWidget(tabs, 1)

        foot = QHBoxLayout()
        btn_psdoc = QPushButton("💾 Save Structure (.psdoc JSON)")
        btn_psdoc.clicked.connect(self._save_psdoc)
        btn_close = QPushButton("Close")
        btn_close.setObjectName("PrimaryBtn")
        btn_close.clicked.connect(self.accept)
        foot.addWidget(btn_psdoc)
        foot.addStretch(1)
        foot.addWidget(btn_close)
        root.addLayout(foot)

    @staticmethod
    def _make_img_label(bgr: np.ndarray) -> QLabel:
        lbl = QLabel()
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pix = QPixmap.fromImage(bgr_to_qimage(bgr)).scaled(
            920, 540, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        lbl.setPixmap(pix)
        return lbl

    def _save_psdoc(self) -> None:
        out, _ = QFileDialog.getSaveFileName(self, "Save Structured Document (.psdoc)", "document.psdoc", "Paper Scanner Document (*.psdoc *.json)")
        if out:
            StructuredDocument(pages=[self.structured_page]).save_psdoc(out)
            QMessageBox.information(self, "Saved", f"Saved structured document model to:\n{out}")
