"""High-performance QGraphicsView document canvas with zoom/pan, BBox overlays, Sync Highlight, ROI/Manual Capture, and Right-Click AI Assist."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QRubberBand,
)

from paper_scanner.core.image_ops import bgr_to_qimage
from paper_scanner.core.layout_model import FigureBlock, ParagraphBlock, RuleBlock, StructuredTableBlock
from paper_scanner.core.ocr_engine import OCRResult


class _OverlayBoxItem(QGraphicsRectItem):
    """Clickable & right-clickable bounding box representing a line, word, or character."""

    def __init__(self, rect: QRectF, payload: dict[str, Any], pen: QPen, brush: QBrush) -> None:
        super().__init__(rect)
        self.payload = payload
        self._base_pen = pen
        self._base_brush = brush
        self.setPen(pen)
        self.setBrush(brush)
        self.setAcceptHoverEvents(True)
        self.setZValue(10)
        lbl = payload.get("text", "")
        conf = payload.get("confidence", 0.0)
        adapted = " [Memory]" if payload.get("adapted") else ""
        self.setToolTip(f"'{lbl}' ({conf * 100:.0f}%){adapted}\nRight-click to teach AI")

    def set_highlighted(self, active: bool) -> None:
        if active:
            self.setPen(QPen(QColor("#0A66FF"), 2.5))
            self.setBrush(QBrush(QColor(10, 102, 255, 55)))
            self.setZValue(25)
        else:
            self.setPen(self._base_pen)
            self.setBrush(self._base_brush)
            self.setZValue(10)


class DocumentCanvas(QGraphicsView):
    """Interactive document viewer supporting zoom, pan, overlays, sync-highlight, ROI crop, manual capture, and right-click on ANY char/word."""

    box_clicked = Signal(dict)  # Sync Highlight: canvas -> text editor
    box_right_clicked = Signal(dict, QPoint)  # Author Right-Click Inline AI Assist
    roi_selected = Signal(list)  # [x, y, w, h] in image coordinates
    manual_box_drawn = Signal(list)  # [x, y, w, h] in image coordinates

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setStyleSheet("QGraphicsView { border: 1px solid #E2E5EB; border-radius: 8px; background: #ECEFF4; }")

        self._pixmap_item: Optional[QGraphicsPixmapItem] = None
        self._box_items: list[_OverlayBoxItem] = []
        self._img_w = 0
        self._img_h = 0
        self._ocr_result: Optional[OCRResult] = None
        self._overlay_level: str = "words"  # "none" | "lines" | "words" | "chars"
        self._tool_mode: str = "pan"  # "pan" | "roi" | "manual_capture"
        self._rubber_band = QRubberBand(QRubberBand.Shape.Rectangle, self)
        self._rubber_origin: Optional[QPoint] = None

    def set_dark_background(self, dark: bool) -> None:
        bg = "#14161A" if dark else "#ECEFF4"
        bd = "#303540" if dark else "#E2E5EB"
        self.setStyleSheet(f"QGraphicsView {{ border: 1px solid {bd}; border-radius: 8px; background: {bg}; }}")

    def set_image(self, bgr: Optional[np.ndarray], reset_zoom: bool = True) -> None:
        self._clear_boxes()
        if self._pixmap_item is not None:
            self._scene.removeItem(self._pixmap_item)
            self._pixmap_item = None
        if bgr is None or bgr.size == 0:
            self._img_w = self._img_h = 0
            return
        qimg = bgr_to_qimage(bgr)
        pix = QPixmap.fromImage(qimg)
        self._pixmap_item = self._scene.addPixmap(pix)
        self._pixmap_item.setZValue(0)
        self._img_w, self._img_h = pix.width(), pix.height()
        self._scene.setSceneRect(0, 0, self._img_w, self._img_h)
        if reset_zoom:
            self.fit_to_view()
        if self._ocr_result is not None:
            self._rebuild_overlays()

    def fit_to_view(self) -> None:
        if self._pixmap_item is not None:
            self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def zoom_by(self, factor: float) -> None:
        self.scale(factor, factor)

    def set_tool_mode(self, mode: str) -> None:
        self._tool_mode = mode
        if mode == "pan":
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setCursor(Qt.CursorShape.CrossCursor)

    def set_ocr_result(self, result: Optional[OCRResult], overlay_level: Optional[str] = None) -> None:
        self._ocr_result = result
        if overlay_level is not None:
            self._overlay_level = overlay_level
        self._rebuild_overlays()

    def set_overlay_level(self, level: str) -> None:
        self._overlay_level = level
        self._rebuild_overlays()

    def _clear_boxes(self) -> None:
        for it in self._box_items:
            self._scene.removeItem(it)
        self._box_items.clear()

    @staticmethod
    def _style_for_confidence(conf: float, adapted: bool) -> tuple[QPen, QBrush]:
        if adapted:
            return QPen(QColor("#0A66FF"), 1.8, Qt.PenStyle.DashLine), QBrush(QColor(10, 102, 255, 28))
        if conf >= 0.85:
            return QPen(QColor("#16A34A"), 1.3), QBrush(QColor(22, 163, 74, 18))
        if conf >= 0.60:
            return QPen(QColor("#D97706"), 1.5), QBrush(QColor(217, 119, 6, 30))
        return QPen(QColor("#DC2626"), 1.8), QBrush(QColor(220, 38, 38, 42))

    def _rebuild_overlays(self) -> None:
        self._clear_boxes()
        if self._ocr_result is None or self._overlay_level == "none":
            return

        if self._overlay_level == "lines":
            for idx, ln in enumerate(self._ocr_result.lines):
                x, y, w, h = ln.bbox
                pen, brush = self._style_for_confidence(ln.confidence, False)
                item = _OverlayBoxItem(
                    QRectF(x, y, w, h),
                    {
                        "level": "line",
                        "index": idx,
                        "text": ln.text,
                        "raw_text": ln.text,
                        "confidence": ln.confidence,
                        "bbox": ln.bbox,
                        "adapted": False,
                    },
                    pen,
                    brush,
                )
                self._scene.addItem(item)
                self._box_items.append(item)
        elif self._overlay_level == "words":
            for idx, wb in enumerate(self._ocr_result.words):
                x, y, w, h = wb.bbox
                pen, brush = self._style_for_confidence(wb.confidence, wb.adapted_by_memory)
                item = _OverlayBoxItem(
                    QRectF(x, y, w, h),
                    {
                        "level": "word",
                        "index": idx,
                        "text": wb.text,
                        "raw_text": wb.raw_text,
                        "confidence": wb.confidence,
                        "bbox": wb.bbox,
                        "adapted": wb.adapted_by_memory,
                        "text_start": wb.text_start,
                        "text_end": wb.text_end,
                        "line_idx": wb.line_idx,
                    },
                    pen,
                    brush,
                )
                self._scene.addItem(item)
                self._box_items.append(item)
        elif self._overlay_level == "chars":
            for idx, ch in enumerate(self._ocr_result.chars):
                x, y, w, h = ch.bbox
                pen, brush = self._style_for_confidence(ch.confidence, ch.adapted_by_memory)
                item = _OverlayBoxItem(
                    QRectF(x, y, w, h),
                    {
                        "level": "char",
                        "index": idx,
                        "text": ch.char,
                        "raw_text": ch.raw_char,
                        "confidence": ch.confidence,
                        "bbox": ch.bbox,
                        "adapted": ch.adapted_by_memory,
                        "line_idx": ch.line_idx,
                        "word_idx": ch.word_idx,
                        "char_idx": ch.char_idx,
                    },
                    pen,
                    brush,
                )
                self._scene.addItem(item)
                self._box_items.append(item)
        elif self._overlay_level == "structure" and self._ocr_result.structured_page is not None:
            sp = self._ocr_result.structured_page
            for idx, blk in enumerate(sp.blocks):
                if isinstance(blk, ParagraphBlock):
                    x, y, w, h = blk.bbox_px
                    r0 = blk.lines[0].runs[0] if (blk.lines and blk.lines[0].runs) else None
                    tag = f"PARA [{blk.alignment.upper()}] {r0.font_family if r0 else ''} {r0.font_size_pt if r0 else 11}pt"
                    if r0 and r0.bold:
                        tag += " B"
                    if r0 and r0.italic:
                        tag += " I"
                    item = _OverlayBoxItem(
                        QRectF(x, y, w, h),
                        {"level": "paragraph", "index": idx, "text": tag, "confidence": 1.0, "bbox": blk.bbox_px, "adapted": False},
                        QPen(QColor("#7C3AED"), 1.8, Qt.PenStyle.DashLine),
                        QBrush(QColor(124, 58, 237, 20)),
                    )
                    self._scene.addItem(item)
                    self._box_items.append(item)
                elif isinstance(blk, StructuredTableBlock):
                    for c in blk.cells:
                        cx, cy, cw, ch = c.bbox_px
                        lbl = f"CELL ({c.row},{c.col}) span={c.rowspan}x{c.colspan}: {c.text[:24]}"
                        item = _OverlayBoxItem(
                            QRectF(cx, cy, cw, ch),
                            {"level": "table_cell", "index": idx, "text": lbl, "confidence": 1.0, "bbox": c.bbox_px, "adapted": False},
                            QPen(QColor("#0D9488"), 1.6),
                            QBrush(QColor(13, 148, 136, 22)),
                        )
                        self._scene.addItem(item)
                        self._box_items.append(item)
                elif isinstance(blk, RuleBlock):
                    x, y, w, h = blk.bbox_px
                    item = _OverlayBoxItem(
                        QRectF(x, y, w, max(3, h)),
                        {"level": "rule", "index": idx, "text": f"RULE ({blk.style}, {blk.thickness_pt}pt)", "confidence": 1.0, "bbox": blk.bbox_px, "adapted": False},
                        QPen(QColor("#EA580C"), 2.0),
                        QBrush(QColor(234, 88, 12, 35)),
                    )
                    self._scene.addItem(item)
                    self._box_items.append(item)
                elif isinstance(blk, FigureBlock):
                    x, y, w, h = blk.bbox_px
                    item = _OverlayBoxItem(
                        QRectF(x, y, w, h),
                        {"level": "figure", "index": idx, "text": f"FIGURE ({blk.kind})", "confidence": 1.0, "bbox": blk.bbox_px, "adapted": False},
                        QPen(QColor("#DB2777"), 2.0, Qt.PenStyle.DashDotLine),
                        QBrush(QColor(219, 39, 119, 25)),
                    )
                    self._scene.addItem(item)
                    self._box_items.append(item)

    def highlight_word_by_offset(self, char_offset: int) -> None:
        """Sync Highlight: highlight the box corresponding to a cursor position in the text editor."""
        target_item: Optional[_OverlayBoxItem] = None
        for it in self._box_items:
            p = it.payload
            if "text_start" in p and p["text_start"] <= char_offset <= p["text_end"]:
                it.set_highlighted(True)
                target_item = it
            else:
                it.set_highlighted(False)
        if target_item is not None:
            self.ensureVisible(target_item, 40, 40)

    def highlight_bbox(self, bbox: list[int]) -> None:
        for it in self._box_items:
            match = it.payload.get("bbox") == bbox
            it.set_highlighted(match)
            if match:
                self.ensureVisible(it, 50, 50)

    def _find_box_at_scene_pos(self, scene_pos: QPointF) -> Optional[_OverlayBoxItem]:
        for it in reversed(self._box_items):
            if it.rect().contains(scene_pos):
                return it
        return None

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.angleDelta().y() > 0:
            self.scale(1.15, 1.15)
        else:
            self.scale(1.0 / 1.15, 1.0 / 1.15)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position().toPoint()
        scene_pos = self.mapToScene(pos)

        # Right-click on ANY scanned box -> Inline AI Assist Popover!
        if event.button() == Qt.MouseButton.RightButton:
            box_item = self._find_box_at_scene_pos(scene_pos)
            if box_item is not None:
                for it in self._box_items:
                    it.set_highlighted(it is box_item)
                self.box_right_clicked.emit(box_item.payload, event.globalPosition().toPoint())
                event.accept()
                return

        if self._tool_mode in ("roi", "manual_capture") and event.button() == Qt.MouseButton.LeftButton:
            self._rubber_origin = pos
            self._rubber_band.setGeometry(QRectF(pos, pos).toRect())
            self._rubber_band.show()
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            box_item = self._find_box_at_scene_pos(scene_pos)
            if box_item is not None:
                for it in self._box_items:
                    it.set_highlighted(it is box_item)
                self.box_clicked.emit(box_item.payload)

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._rubber_origin is not None:
            rect = QRectF(self._rubber_origin, event.position().toPoint()).normalized().toRect()
            self._rubber_band.setGeometry(rect)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._rubber_origin is not None and event.button() == Qt.MouseButton.LeftButton:
            rect = QRectF(self._rubber_origin, event.position().toPoint()).normalized().toRect()
            self._rubber_band.hide()
            self._rubber_origin = None
            tl = self.mapToScene(rect.topLeft())
            br = self.mapToScene(rect.bottomRight())
            x1 = max(0, int(round(min(tl.x(), br.x()))))
            y1 = max(0, int(round(min(tl.y(), br.y()))))
            x2 = min(self._img_w, int(round(max(tl.x(), br.x()))))
            y2 = min(self._img_h, int(round(max(tl.y(), br.y()))))
            if (x2 - x1) >= 6 and (y2 - y1) >= 6:
                bbox = [x1, y1, x2 - x1, y2 - y1]
                if self._tool_mode == "roi":
                    self.roi_selected.emit(bbox)
                elif self._tool_mode == "manual_capture":
                    self.manual_box_drawn.emit(bbox)
            self.set_tool_mode("pan")
            event.accept()
            return
        super().mouseReleaseEvent(event)
