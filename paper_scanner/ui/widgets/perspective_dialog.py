"""CamScanner-inspired Pre-Import Preview & 4-Point Perspective Straightening Modal with Physical Paper Size Selector, Live Scale Ruler, and Magnifying Loupe."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from paper_scanner.core.image_ops import (
    bgr_to_qimage,
    detect_document_corners,
    order_quad_points,
    rotate_image,
    warp_perspective_4pt,
)
from paper_scanner.core.page_scale import (
    PAPER_CHOICES,
    get_target_aspect_wh,
    resolve_page_scale,
)
from paper_scanner.i18n import I18nManager


class _PerspectiveEditorWidget(QWidget):
    """Custom widget rendering image + 4 draggable paper corner handles + edge cm ticks + circular magnifying loupe."""

    corners_changed = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 400)
        self.setMouseTracking(True)
        self._bgr: Optional[np.ndarray] = None
        self._pixmap: Optional[QPixmap] = None
        self._corners = np.zeros((4, 2), dtype=np.float32)  # image pixel coords
        self._active_handle: int = -1  # 0..3 corners, 4..7 edge midpoints
        self._img_rect = QRectF()
        self._scale = 1.0
        self._paper_w_mm = 210.0
        self._paper_h_mm = 297.0

    def set_paper_dims_mm(self, w_mm: float, h_mm: float) -> None:
        self._paper_w_mm = max(30.0, w_mm)
        self._paper_h_mm = max(30.0, h_mm)
        self.update()

    def set_image_and_corners(self, bgr: np.ndarray, corners: np.ndarray) -> None:
        self._bgr = bgr
        self._pixmap = QPixmap.fromImage(bgr_to_qimage(bgr))
        self._corners = order_quad_points(corners)
        self.update()
        self.corners_changed.emit()

    def set_full_corners(self) -> None:
        if self._bgr is None:
            return
        h, w = self._bgr.shape[:2]
        self._corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        self.update()
        self.corners_changed.emit()

    def auto_detect(self) -> None:
        if self._bgr is None:
            return
        self._corners = detect_document_corners(self._bgr)
        self.update()
        self.corners_changed.emit()

    def get_corners(self) -> np.ndarray:
        return order_quad_points(self._corners)

    def get_quad_pixel_dims(self) -> tuple[int, int]:
        rect = order_quad_points(self._corners)
        tl, tr, br, bl = rect
        w = max(32, int(round(max(float(np.linalg.norm(br - bl)), float(np.linalg.norm(tr - tl))))))
        h = max(32, int(round(max(float(np.linalg.norm(tr - br)), float(np.linalg.norm(tl - bl))))))
        return w, h

    def _compute_layout(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            self._img_rect = QRectF()
            self._scale = 1.0
            return
        pad = 22
        avail_w = max(10, self.width() - 2 * pad)
        avail_h = max(10, self.height() - 2 * pad)
        pw, ph = self._pixmap.width(), self._pixmap.height()
        self._scale = min(avail_w / max(1, pw), avail_h / max(1, ph))
        dw, dh = pw * self._scale, ph * self._scale
        ox = (self.width() - dw) * 0.5
        oy = (self.height() - dh) * 0.5
        self._img_rect = QRectF(ox, oy, dw, dh)

    def _img_to_widget(self, pt: np.ndarray) -> QPointF:
        return QPointF(self._img_rect.left() + pt[0] * self._scale, self._img_rect.top() + pt[1] * self._scale)

    def _widget_to_img(self, pt: QPointF) -> np.ndarray:
        if self._bgr is None or self._scale <= 0:
            return np.array([0.0, 0.0], dtype=np.float32)
        h, w = self._bgr.shape[:2]
        ix = np.clip((pt.x() - self._img_rect.left()) / self._scale, 0.0, float(w - 1))
        iy = np.clip((pt.y() - self._img_rect.top()) / self._scale, 0.0, float(h - 1))
        return np.array([ix, iy], dtype=np.float32)

    def _handle_widget_points(self) -> list[QPointF]:
        pts = [self._img_to_widget(self._corners[i]) for i in range(4)]
        mids = [
            QPointF((pts[i].x() + pts[(i + 1) % 4].x()) * 0.5, (pts[i].y() + pts[(i + 1) % 4].y()) * 0.5)
            for i in range(4)
        ]
        return pts + mids

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._pixmap is not None:
            self._compute_layout()
            pos = event.position()
            handles = self._handle_widget_points()
            best_idx = -1
            best_dist = 20.0
            for idx, hp in enumerate(handles):
                d = ((hp.x() - pos.x()) ** 2 + (hp.y() - pos.y()) ** 2) ** 0.5
                if d < best_dist:
                    best_dist = d
                    best_idx = idx
            self._active_handle = best_idx
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._active_handle >= 0 and self._bgr is not None:
            new_img_pt = self._widget_to_img(event.position())
            h, w = self._bgr.shape[:2]
            if self._active_handle < 4:
                self._corners[self._active_handle] = new_img_pt
            else:
                e = self._active_handle - 4
                i1, i2 = e, (e + 1) % 4
                old_mid = (self._corners[i1] + self._corners[i2]) * 0.5
                delta = new_img_pt - old_mid
                self._corners[i1] = np.clip(self._corners[i1] + delta, [0, 0], [w - 1, h - 1])
                self._corners[i2] = np.clip(self._corners[i2] + delta, [0, 0], [w - 1, h - 1])
            self.update()
            self.corners_changed.emit()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._active_handle >= 0:
            self._corners = order_quad_points(self._corners)
            self._active_handle = -1
            self.update()
            self.corners_changed.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#1D2128"))

        if self._pixmap is None or self._pixmap.isNull():
            return

        self._compute_layout()
        p.drawPixmap(self._img_rect, self._pixmap, QRectF(self._pixmap.rect()))

        w_pts = [self._img_to_widget(self._corners[i]) for i in range(4)]
        poly = QPolygonF(w_pts)

        # Dim outside region (CamScanner look)
        outer = QPainterPath()
        outer.addRect(self._img_rect)
        inner = QPainterPath()
        inner.addPolygon(poly)
        p.fillPath(outer.subtracted(inner), QColor(0, 0, 0, 115))

        # Crisp blue quad border
        p.setPen(QPen(QColor("#0A84FF"), 2.4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(poly)

        # Subtle cm tick ruler along top and left edges of paper quad
        p.setPen(QPen(QColor(255, 255, 255, 160), 1.1))
        n_cm_w = max(2, int(round(self._paper_w_mm / 10.0)))
        for cm in range(1, n_cm_w):
            t = cm / float(n_cm_w)
            pt_edge = w_pts[0] * (1.0 - t) + w_pts[1] * t
            tick_len = 7.0 if cm % 5 == 0 else 4.0
            p.drawLine(pt_edge, QPointF(pt_edge.x(), pt_edge.y() + tick_len))
        n_cm_h = max(2, int(round(self._paper_h_mm / 10.0)))
        for cm in range(1, n_cm_h):
            t = cm / float(n_cm_h)
            pt_edge = w_pts[0] * (1.0 - t) + w_pts[3] * t
            tick_len = 7.0 if cm % 5 == 0 else 4.0
            p.drawLine(pt_edge, QPointF(pt_edge.x() + tick_len, pt_edge.y()))

        # Subtle rule-of-thirds alignment lines inside quad
        p.setPen(QPen(QColor(255, 255, 255, 65), 1.0, Qt.PenStyle.DashLine))
        for t in (1 / 3, 2 / 3):
            top = w_pts[0] * (1 - t) + w_pts[1] * t
            bot = w_pts[3] * (1 - t) + w_pts[2] * t
            p.drawLine(top, bot)
            left = w_pts[0] * (1 - t) + w_pts[3] * t
            right = w_pts[1] * (1 - t) + w_pts[2] * t
            p.drawLine(left, right)

        # Draw 4 circular corner handles + 4 mid-edge pill handles
        all_handles = self._handle_widget_points()
        for idx, hp in enumerate(all_handles):
            is_corner = idx < 4
            is_active = idx == self._active_handle
            radius = 9.0 if is_corner else 5.5
            p.setPen(QPen(QColor("#0A84FF"), 2.4 if is_active else 2.0))
            p.setBrush(QBrush(QColor("#0A84FF") if is_active else QColor("#FFFFFF")))
            p.drawEllipse(hp, radius, radius)

        # Draw CamScanner circular Magnifying Loupe while dragging a corner
        if 0 <= self._active_handle < 4 and self._bgr is not None:
            img_pt = self._corners[self._active_handle]
            w_pt = w_pts[self._active_handle]
            loupe_r = 56
            cx = 76 if w_pt.x() > self.width() * 0.45 else self.width() - 76
            cy = 76
            loupe_rect = QRectF(cx - loupe_r, cy - loupe_r, loupe_r * 2, loupe_r * 2)

            src_half = 32.0 / max(0.25, min(1.0, self._scale))
            src_rect = QRectF(img_pt[0] - src_half, img_pt[1] - src_half, src_half * 2, src_half * 2)

            p.save()
            clip = QPainterPath()
            clip.addEllipse(loupe_rect)
            p.setClipPath(clip)
            p.fillRect(loupe_rect, QColor("#111318"))
            p.drawPixmap(loupe_rect, self._pixmap, src_rect)
            p.setPen(QPen(QColor("#0A84FF"), 1.6))
            p.drawLine(QPointF(cx - 14, cy), QPointF(cx + 14, cy))
            p.drawLine(QPointF(cx, cy - 14), QPointF(cx, cy + 14))
            p.restore()

            p.setPen(QPen(QColor("#FFFFFF"), 3.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(loupe_rect)


class PerspectivePreviewDialog(QDialog):
    """Pre-import modal dialog allowing 4-point paper corner straightening AND physical paper size calibration."""

    def __init__(
        self,
        bgr_image: np.ndarray,
        i18n: I18nManager,
        always_show: bool = True,
        initial_paper_spec: str = "Auto",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.i18n = i18n
        self._raw_bgr = bgr_image.copy()
        self._selected_preset = "white_paper"
        self.result_bgr: Optional[np.ndarray] = None
        self.selected_preset: str = "original"
        self.selected_paper_spec: str = initial_paper_spec or "Auto"
        self.selected_orientation: str = "auto"
        self.custom_size_mm: Optional[tuple[float, float]] = None
        self.always_show_setting: bool = always_show

        self.setWindowTitle(i18n.t("persp_title"))
        self.resize(880, 680)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        lbl_hint = QLabel(f"📐 {i18n.t('persp_hint')}")
        lbl_hint.setStyleSheet("color: #4B5563; font-size: 12px;")
        root.addWidget(lbl_hint)

        # ---- Physical Paper Size & Orientation Calibration Bar ----
        paper_frame = QFrame()
        paper_frame.setStyleSheet("QFrame { border: 1px solid #E2E5EE; border-radius: 10px; padding: 2px; }")
        pf_lay = QVBoxLayout(paper_frame)
        pf_lay.setContentsMargins(10, 6, 10, 6)
        pf_lay.setSpacing(5)

        p_row = QHBoxLayout()
        p_row.setSpacing(8)
        lbl_ps = QLabel("📏 Paper Size:")
        lbl_ps.setStyleSheet("font-weight: 600; border: none;")

        self.combo_paper = QComboBox()
        for key, display in PAPER_CHOICES:
            self.combo_paper.addItem(display, key)
        idx_p = self.combo_paper.findData(self.selected_paper_spec)
        self.combo_paper.setCurrentIndex(idx_p if idx_p >= 0 else 0)
        self.combo_paper.currentIndexChanged.connect(self._on_paper_changed)

        lbl_ori = QLabel("Orientation:")
        lbl_ori.setStyleSheet("font-weight: 600; border: none;")
        self.combo_ori = QComboBox()
        self.combo_ori.addItem("Auto", "auto")
        self.combo_ori.addItem("Portrait", "portrait")
        self.combo_ori.addItem("Landscape", "landscape")
        self.combo_ori.currentIndexChanged.connect(self._update_scale_preview)

        # Custom mm spinboxes (hidden unless "Custom" is selected)
        self.custom_box = QWidget()
        cb_lay = QHBoxLayout(self.custom_box)
        cb_lay.setContentsMargins(0, 0, 0, 0)
        cb_lay.setSpacing(4)
        self.spin_w_mm = QDoubleSpinBox()
        self.spin_w_mm.setRange(30.0, 1200.0)
        self.spin_w_mm.setValue(210.0)
        self.spin_w_mm.setSuffix(" mm")
        self.spin_w_mm.valueChanged.connect(self._update_scale_preview)
        self.spin_h_mm = QDoubleSpinBox()
        self.spin_h_mm.setRange(30.0, 1600.0)
        self.spin_h_mm.setValue(297.0)
        self.spin_h_mm.setSuffix(" mm")
        self.spin_h_mm.valueChanged.connect(self._update_scale_preview)
        cb_lay.addWidget(QLabel("W:"))
        cb_lay.addWidget(self.spin_w_mm)
        cb_lay.addWidget(QLabel("× H:"))
        cb_lay.addWidget(self.spin_h_mm)
        self.custom_box.hide()

        p_row.addWidget(lbl_ps)
        p_row.addWidget(self.combo_paper, 1)
        p_row.addWidget(lbl_ori)
        p_row.addWidget(self.combo_ori)
        p_row.addWidget(self.custom_box)
        pf_lay.addLayout(p_row)

        self.lbl_scale_info = QLabel()
        self.lbl_scale_info.setStyleSheet("font-size: 11px; color: #0052D9; font-weight: 600; border: none;")
        pf_lay.addWidget(self.lbl_scale_info)
        root.addWidget(paper_frame)

        # ---- 4-Point Interactive Corner Editor ----
        self.editor = _PerspectiveEditorWidget(self)
        self.editor.corners_changed.connect(self._update_scale_preview)
        corners = detect_document_corners(self._raw_bgr)
        self.editor.set_image_and_corners(self._raw_bgr, corners)
        root.addWidget(self.editor, 1)

        # Quick tools + enhancement preset bar
        tool_row = QHBoxLayout()
        tool_row.setSpacing(6)
        btn_auto = QPushButton(f"✨ {i18n.t('persp_auto')}")
        btn_full = QPushButton(f"⛶ {i18n.t('persp_full')}")
        btn_rot = QPushButton(f"↻ {i18n.t('persp_rotate')}")
        btn_auto.clicked.connect(self.editor.auto_detect)
        btn_full.clicked.connect(self.editor.set_full_corners)
        btn_rot.clicked.connect(self._rotate_90)
        tool_row.addWidget(btn_auto)
        tool_row.addWidget(btn_full)
        tool_row.addWidget(btn_rot)
        tool_row.addStretch(1)

        self._preset_btns: dict[str, QPushButton] = {}
        for key, label_key in [
            ("original", "preset_original"),
            ("white_paper", "preset_white_paper"),
            ("magic_color", "preset_magic"),
            ("bw", "preset_bw"),
        ]:
            b = QPushButton(i18n.t(label_key))
            b.setObjectName("PresetChip")
            b.setProperty("active", key == self._selected_preset)
            b.clicked.connect(lambda checked=False, k=key: self._set_preset(k))
            self._preset_btns[key] = b
            tool_row.addWidget(b)
        root.addLayout(tool_row)

        # Footer row
        foot = QHBoxLayout()
        self.chk_always = QCheckBox(i18n.t("persp_always"))
        self.chk_always.setChecked(always_show)
        foot.addWidget(self.chk_always)
        foot.addStretch(1)

        btn_skip = QPushButton(i18n.t("persp_skip"))
        btn_apply = QPushButton(f"✓ {i18n.t('persp_apply')}")
        btn_apply.setObjectName("PrimaryBtn")
        btn_skip.clicked.connect(self._on_skip)
        btn_apply.clicked.connect(self._on_apply)
        foot.addWidget(btn_skip)
        foot.addWidget(btn_apply)
        root.addLayout(foot)

        self._on_paper_changed()

    def _on_paper_changed(self) -> None:
        spec = str(self.combo_paper.currentData() or "Auto")
        self.custom_box.setVisible(spec == "Custom")
        self._update_scale_preview()

    def _current_custom_mm(self) -> Optional[tuple[float, float]]:
        if str(self.combo_paper.currentData() or "Auto") == "Custom":
            return (float(self.spin_w_mm.value()), float(self.spin_h_mm.value()))
        return None

    def _update_scale_preview(self) -> None:
        spec = str(self.combo_paper.currentData() or "Auto")
        ori = str(self.combo_ori.currentData() or "auto")
        qw, qh = self.editor.get_quad_pixel_dims()
        sc = resolve_page_scale(qw, qh, paper_spec=spec, orientation=ori, custom_mm=self._current_custom_mm())
        self.editor.set_paper_dims_mm(sc.width_mm, sc.height_mm)
        ori_txt = "Landscape" if sc.is_landscape else "Portrait"
        auto_tag = "Auto → " if spec == "Auto" else ""
        self.lbl_scale_info.setText(
            f"Scale Calibrated: {auto_tag}{sc.paper_size} {ori_txt} ({sc.width_mm:.0f} × {sc.height_mm:.0f} mm)  •  "
            f"Effective: {sc.dpi:.0f} DPI ({sc.px_per_mm:.1f} px/mm)  •  12 pt font ≈ {sc.ref_12pt_px} px"
        )

    def _set_preset(self, preset: str) -> None:
        self._selected_preset = preset
        for k, b in self._preset_btns.items():
            b.setProperty("active", k == preset)
            b.style().unpolish(b)
            b.style().polish(b)

    def _rotate_90(self) -> None:
        self._raw_bgr = rotate_image(self._raw_bgr, 90)
        corners = detect_document_corners(self._raw_bgr)
        self.editor.set_image_and_corners(self._raw_bgr, corners)

    def _save_paper_selection(self) -> None:
        self.selected_paper_spec = str(self.combo_paper.currentData() or "Auto")
        self.selected_orientation = str(self.combo_ori.currentData() or "auto")
        self.custom_size_mm = self._current_custom_mm()

    def _on_skip(self) -> None:
        self.always_show_setting = self.chk_always.isChecked()
        self._save_paper_selection()
        self.result_bgr = self._raw_bgr.copy()
        self.selected_preset = "original"
        self.accept()

    def _on_apply(self) -> None:
        self.always_show_setting = self.chk_always.isChecked()
        self._save_paper_selection()
        qw, qh = self.editor.get_quad_pixel_dims()
        target_ar = get_target_aspect_wh(
            qw, qh, paper_spec=self.selected_paper_spec, orientation=self.selected_orientation, custom_mm=self.custom_size_mm
        )
        self.result_bgr = warp_perspective_4pt(self._raw_bgr, self.editor.get_corners(), target_aspect_wh=target_ar)
        self.selected_preset = self._selected_preset
        self.accept()
