"""Table & Rule Reconstructor: handles crisp printed tables, hand-drawn wobbly attendance tables, borderless tables, spans, shading, and signature cells."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import cv2
import numpy as np

from paper_scanner.core.layout_model import (
    RuleBlock,
    StructuredTableBlock,
    StructuredTableCell,
    TextRun,
    encode_png_b64,
)
from paper_scanner.core.page_scale import PageScale
from paper_scanner.core.region_segmenter import remove_background_with_strength


def _cluster_coords(values: list[float], tol: float) -> list[float]:
    if not values:
        return []
    vals = sorted(values)
    groups: list[list[float]] = [[vals[0]]]
    for v in vals[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.mean(g)) for g in groups]


def _make_transparent_png(bgr: np.ndarray) -> np.ndarray:
    """Convert white paper background in a crop to transparent alpha (BGRA)."""
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Near-white low-saturation pixels become transparent
    white_mask = (hsv[:, :, 1] < 28) & (hsv[:, :, 2] > 228)
    bgra[white_mask, 3] = 0
    return bgra


def _detect_lines_morph_and_hough(
    gray: np.ndarray,
) -> tuple[list[tuple[int, int, int, int, float]], list[tuple[int, int, int, int, float]], bool, np.ndarray, np.ndarray]:
    """
    Detect horizontal and vertical line segments using CLAHE illumination normalization +
    morphological extraction (with small gap-closing for thin/broken borders) + HoughLinesP
    (tolerant to hand-drawn wobbly attendance table lines).
    Returns (h_lines, v_lines, is_hand_drawn, h_mask, v_mask).
    """
    h, w = gray.shape[:2]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    inv = cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11)

    # 1. Morphological extraction for crisp printed tables & letterhead rules
    h_len = max(30, int(w * 0.065))
    v_len = max(28, int(h * 0.05))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    h_mask = cv2.morphologyEx(inv, cv2.MORPH_OPEN, h_kernel, iterations=1)
    v_mask = cv2.morphologyEx(inv, cv2.MORPH_OPEN, v_kernel, iterations=1)
    # Close tiny 3-5px breaks in thin or faded table borders
    h_mask = cv2.morphologyEx(h_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)), iterations=1)
    v_mask = cv2.morphologyEx(v_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)), iterations=1)

    h_segs: list[tuple[int, int, int, int, float]] = []
    v_segs: list[tuple[int, int, int, int, float]] = []

    for cnt in cv2.findContours(h_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw >= h_len and bh <= max(14, int(h * 0.025)):
            h_segs.append((x, y + bh // 2, x + bw, y + bh // 2, float(max(1, bh))))

    for cnt in cv2.findContours(v_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh >= v_len and bw <= max(14, int(w * 0.025)):
            v_segs.append((x + bw // 2, y, x + bw // 2, y + bh, float(max(1, bw))))

    # 2. HoughLinesP fallback / augmentation ONLY when morphological lines are sparse (e.g. hand-drawn wobbly tables!)
    is_hand_drawn = False
    if len(h_segs) < 3 or len(v_segs) < 2:
        raw_lines = cv2.HoughLinesP(
            inv,
            rho=1,
            theta=math.pi / 180.0,
            threshold=max(55, int(min(w, h) * 0.09)),
            minLineLength=max(50, int(min(w, h) * 0.10)),
            maxLineGap=max(10, int(min(w, h) * 0.02)),
        )
        wobble_angles: list[float] = []
        if raw_lines is not None:
            for ln in np.asarray(raw_lines).reshape(-1, 4):
                x1, y1, x2, y2 = int(ln[0]), int(ln[1]), int(ln[2]), int(ln[3])
                dx, dy = x2 - x1, y2 - y1
                length = math.hypot(dx, dy)
                if length < max(45, int(min(w, h) * 0.09)):
                    continue
                ang = abs(math.degrees(math.atan2(dy, dx)))
                if ang <= 7.0 or ang >= 173.0:
                    ym = (y1 + y2) // 2
                    h_segs.append((min(x1, x2), ym, max(x1, x2), ym, 1.5))
                    err = min(ang, abs(180.0 - ang))
                    if err >= 1.2:
                        wobble_angles.append(err)
                elif 83.0 <= ang <= 97.0:
                    xm = (x1 + x2) // 2
                    v_segs.append((xm, min(y1, y2), xm, max(y1, y2), 1.5))
                    err = abs(90.0 - ang)
                    if err >= 1.2:
                        wobble_angles.append(err)

        if len(wobble_angles) >= 3:
            is_hand_drawn = True

    return h_segs, v_segs, is_hand_drawn, h_mask, v_mask


def _merge_collinear_h(segs: list[tuple[int, int, int, int, float]], y_tol: int, gap_tol: int) -> list[tuple[int, int, int, int, float]]:
    if not segs:
        return []
    segs_sorted = sorted(segs, key=lambda s: (s[1], s[0]))
    merged: list[tuple[int, int, int, int, float]] = []
    for x1, y1, x2, y2, th in segs_sorted:
        placed = False
        for i, (mx1, my1, mx2, my2, mth) in enumerate(merged):
            if abs(y1 - my1) <= y_tol and x1 <= mx2 + gap_tol and x2 >= mx1 - gap_tol:
                ny = int(round((my1 + y1) * 0.5))
                merged[i] = (min(mx1, x1), ny, max(mx2, x2), ny, max(mth, th))
                placed = True
                break
        if not placed:
            merged.append((x1, y1, x2, y2, th))
    return merged


def _merge_collinear_v(segs: list[tuple[int, int, int, int, float]], x_tol: int, gap_tol: int) -> list[tuple[int, int, int, int, float]]:
    if not segs:
        return []
    segs_sorted = sorted(segs, key=lambda s: (s[0], s[1]))
    merged: list[tuple[int, int, int, int, float]] = []
    for x1, y1, x2, y2, th in segs_sorted:
        placed = False
        for i, (mx1, my1, mx2, my2, mth) in enumerate(merged):
            if abs(x1 - mx1) <= x_tol and y1 <= my2 + gap_tol and y2 >= my1 - gap_tol:
                nx = int(round((mx1 + x1) * 0.5))
                merged[i] = (nx, min(my1, y1), nx, max(my2, y2), max(mth, th))
                placed = True
                break
        if not placed:
            merged.append((x1, y1, x2, y2, th))
    return merged


def detect_rules_and_bordered_tables(
    page_bgr: np.ndarray,
    scale: PageScale,
    cell_ocr_fn: Optional[Callable[[np.ndarray], tuple[str, float]]] = None,
    bg_remove_strength: int = 60,
) -> tuple[list[RuleBlock], list[StructuredTableBlock]]:
    """
    Detect standalone horizontal separator rules (e.g. letterhead double/single rules)
    AND bordered tables (both crisp printed & hand-drawn wobbly attendance tables!).
    """
    h, w = page_bgr.shape[:2]
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY) if page_bgr.ndim == 3 else page_bgr
    inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11)

    h_raw, v_raw, is_hand_drawn, h_mask, v_mask = _detect_lines_morph_and_hough(gray)
    tol = max(10, int(min(w, h) * 0.015))
    h_lines = _merge_collinear_h(h_raw, y_tol=tol, gap_tol=tol * 2)
    v_lines = _merge_collinear_v(v_raw, x_tol=tol, gap_tol=tol * 2)

    sx = scale.width_pt / max(1.0, float(w))
    sy = scale.height_pt / max(1.0, float(h))

    # Find intersecting clusters of H & V lines (with corner-extension tolerance for hand-drawn tables!)
    ext = max(14, int(min(w, h) * 0.025))
    h_used = [False] * len(h_lines)
    v_used = [False] * len(v_lines)

    # Adjacency between H lines and V lines
    h_to_v: list[set[int]] = [set() for _ in h_lines]
    v_to_h: list[set[int]] = [set() for _ in v_lines]
    for hi, (hx1, hy, hx2, _, _) in enumerate(h_lines):
        for vi, (vx, vy1, _, vy2, _) in enumerate(v_lines):
            if (hx1 - ext) <= vx <= (hx2 + ext) and (vy1 - ext) <= hy <= (vy2 + ext):
                h_to_v[hi].add(vi)
                v_to_h[vi].add(hi)

    tables: list[StructuredTableBlock] = []
    visited_h: set[int] = set()
    visited_v: set[int] = set()

    for hi in range(len(h_lines)):
        if hi in visited_h or not h_to_v[hi]:
            continue
        # BFS connected component of intersecting H and V lines
        comp_h: set[int] = set()
        comp_v: set[int] = set()
        queue_h = [hi]
        while queue_h:
            ch = queue_h.pop()
            if ch in comp_h:
                continue
            comp_h.add(ch)
            for cv_i in h_to_v[ch]:
                if cv_i not in comp_v:
                    comp_v.add(cv_i)
                    for nh in v_to_h[cv_i]:
                        if nh not in comp_h:
                            queue_h.append(nh)
        visited_h.update(comp_h)
        visited_v.update(comp_v)

        ys = _cluster_coords([float(h_lines[i][1]) for i in comp_h], tol=max(12.0, h * 0.015))
        xs = _cluster_coords([float(v_lines[i][0]) for i in comp_v], tol=max(12.0, w * 0.015))
        if len(ys) < 2 or len(xs) < 2:
            continue

        # Ensure outer table bounds include full span of lines (close open outer corners)
        min_x = min(xs[0], min(h_lines[i][0] for i in comp_h))
        max_x = max(xs[-1], max(h_lines[i][2] for i in comp_h))
        min_y = min(ys[0], min(v_lines[i][1] for i in comp_v))
        max_y = max(ys[-1], max(v_lines[i][3] for i in comp_v))
        if xs[0] - min_x > max(18, w * 0.03):
            xs.insert(0, float(min_x))
        if max_x - xs[-1] > max(18, w * 0.03):
            xs.append(float(max_x))
        if ys[0] - min_y > max(18, h * 0.02):
            ys.insert(0, float(min_y))
        if max_y - ys[-1] > max(18, h * 0.02):
            ys.append(float(max_y))

        num_rows = len(ys) - 1
        num_cols = len(xs) - 1
        if num_rows < 1 or num_cols < 2 or (num_rows == 1 and num_cols < 2):
            continue
        # Reject tiny accidental boxes
        if (xs[-1] - xs[0]) < w * 0.12 or (ys[-1] - ys[0]) < h * 0.04:
            continue

        for i in comp_h:
            h_used[i] = True
        for i in comp_v:
            v_used[i] = True

        avg_th = float(np.mean([h_lines[i][4] for i in comp_h] + [v_lines[i][4] for i in comp_v]))
        border_pt = round(max(0.5, min(3.0, avg_th * sy)), 2)

        # Check internal edge presence for rowspan/colspan reconstruction (using line masks + inv fallback)
        def _has_v_edge(r_idx: int, c_idx: int) -> bool:
            cx = int(round(xs[c_idx]))
            ry1 = int(round(ys[r_idx])) + 3
            ry2 = int(round(ys[r_idx + 1])) - 3
            if ry2 <= ry1:
                return True
            x_lo, x_hi = max(0, cx - 5), min(w, cx + 6)
            y_lo, y_hi = max(0, ry1), min(h, ry2)
            strip_m = v_mask[y_lo:y_hi, x_lo:x_hi]
            if strip_m.size > 0 and (strip_m.max(axis=1) > 0).mean() >= 0.42:
                return True
            strip = inv[y_lo:y_hi, x_lo:x_hi]
            return bool(strip.size > 0 and (strip.max(axis=1) > 0).mean() >= 0.52)

        def _has_h_edge(r_idx: int, c_idx: int) -> bool:
            cy = int(round(ys[r_idx]))
            cx1 = int(round(xs[c_idx])) + 3
            cx2 = int(round(xs[c_idx + 1])) - 3
            if cx2 <= cx1:
                return True
            y_lo, y_hi = max(0, cy - 5), min(h, cy + 6)
            x_lo, x_hi = max(0, cx1), min(w, cx2)
            strip_m = h_mask[y_lo:y_hi, x_lo:x_hi]
            if strip_m.size > 0 and (strip_m.max(axis=0) > 0).mean() >= 0.42:
                return True
            strip = inv[y_lo:y_hi, x_lo:x_hi]
            return bool(strip.size > 0 and (strip.max(axis=0) > 0).mean() >= 0.52)

        covered = [[False] * num_cols for _ in range(num_rows)]
        cells: list[StructuredTableCell] = []

        for r in range(num_rows):
            for c in range(num_cols):
                if covered[r][c]:
                    continue
                # Expand colspan while right vertical border is missing
                cspan = 1
                while (c + cspan) < num_cols and not covered[r][c + cspan] and not _has_v_edge(r, c + cspan):
                    cspan += 1
                # Expand rowspan while bottom horizontal border across entire colspan is missing
                rspan = 1
                while (r + rspan) < num_rows:
                    can_merge = True
                    for cc in range(c, c + cspan):
                        if covered[r + rspan][cc] or _has_h_edge(r + rspan, cc):
                            can_merge = False
                            break
                    if not can_merge:
                        break
                    rspan += 1

                for rr in range(r, r + rspan):
                    for cc in range(c, c + cspan):
                        covered[rr][cc] = True

                cx1 = int(round(xs[c]))
                cy1 = int(round(ys[r]))
                cx2 = int(round(xs[c + cspan]))
                cy2 = int(round(ys[r + rspan]))
                cw = max(4, cx2 - cx1)
                ch = max(4, cy2 - cy1)

                # Sample cell interior background shading (inset by 4px to avoid border ink)
                pad = min(5, cw // 5, ch // 5)
                inner = page_bgr[min(h - 1, cy1 + pad) : max(cy1 + pad + 1, cy2 - pad), min(w - 1, cx1 + pad) : max(cx1 + pad + 1, cx2 - pad)]
                bg_hex = ""
                if inner.size > 0:
                    med_bgr = np.median(inner.reshape(-1, 3), axis=0)
                    if float(med_bgr.mean()) < 236.0 and float(med_bgr.mean()) > 95.0:
                        bg_hex = f"#{int(med_bgr[2]):02X}{int(med_bgr[1]):02X}{int(med_bgr[0]):02X}"

                cell_text = ""
                is_sig = False
                sig_b64 = ""
                raw_sig_b64 = ""
                needs_rev = False

                if inner.size > 0:
                    igray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
                    _, iinv = cv2.threshold(igray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                    ink_ratio = float((iinv > 0).mean())
                    if ink_ratio > 0.008 and cell_ocr_fn is not None:
                        ocr_t, ocr_c = cell_ocr_fn(inner)
                        cell_text = ocr_t.strip()
                        # Detect freehand signature/paraf inside cell (ink present, OCR unreadable/very low conf)
                        if (not cell_text or (ocr_c < 0.42 and len(cell_text) <= 2)) and ink_ratio > 0.015:
                            is_sig = True
                            raw_sig_b64 = encode_png_b64(inner)
                            sig_b64 = encode_png_b64(remove_background_with_strength(inner, strength=bg_remove_strength))
                            needs_rev = True
                        elif ocr_c < 0.65:
                            needs_rev = True

                cell_align = "center" if (r == 0 or cspan > 1) else "left"
                if inner.size > 0 and cell_align == "left":
                    # Check if cell text is horizontally centered or right-aligned inside cell
                    ig2 = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
                    _, ii2 = cv2.threshold(ig2, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                    nz_c = np.where((ii2 > 0).sum(axis=0) > 0)[0]
                    if len(nz_c) >= 4 and inner.shape[1] > 20:
                        l_gap = float(nz_c[0])
                        r_gap = float(inner.shape[1] - 1 - nz_c[-1])
                        span_w = float(nz_c[-1] - nz_c[0] + 1)
                        if span_w < inner.shape[1] * 0.75:
                            if abs(l_gap - r_gap) <= max(6.0, inner.shape[1] * 0.08) and l_gap >= 8.0:
                                cell_align = "center"
                            elif r_gap <= 8.0 and l_gap >= inner.shape[1] * 0.25:
                                cell_align = "right"

                b_spec = {"width_pt": border_pt, "color": "#000000", "style": "single"}
                cells.append(
                    StructuredTableCell(
                        row=r,
                        col=c,
                        rowspan=rspan,
                        colspan=cspan,
                        bbox_px=[cx1, cy1, cw, ch],
                        x_pt=round(cx1 * sx, 2),
                        y_pt=round(cy1 * sy, 2),
                        w_pt=round(cw * sx, 2),
                        h_pt=round(ch * sy, 2),
                        text=cell_text,
                        alignment=cell_align,
                        bg_color_hex=bg_hex,
                        borders={"top": b_spec, "bottom": b_spec, "left": b_spec, "right": b_spec},
                        is_signature_image=is_sig,
                        image_png_b64=sig_b64,
                        raw_image_png_b64=raw_sig_b64,
                        bg_remove_strength=int(bg_remove_strength),
                        needs_review=needs_rev,
                    )
                )

        # Header row heuristic: row 0 has attendance/table keywords or shaded fill
        row0_txt = " ".join(c.text.lower() for c in cells if c.row == 0)
        header_detected = any(k in row0_txt for k in ("no", "nama", "nim", "tanggal", "tanda", "paraf", "item", "jumlah", "keterangan")) or any(
            bool(c.bg_color_hex) for c in cells if c.row == 0
        )

        col_widths_pt = [round((xs[i + 1] - xs[i]) * sx, 2) for i in range(num_cols)]
        row_heights_pt = [round((ys[i + 1] - ys[i]) * sy, 2) for i in range(num_rows)]
        tx1, ty1, tx2, ty2 = int(round(xs[0])), int(round(ys[0])), int(round(xs[-1])), int(round(ys[-1]))

        tables.append(
            StructuredTableBlock(
                bbox_px=[tx1, ty1, max(4, tx2 - tx1), max(4, ty2 - ty1)],
                x_pt=round(tx1 * sx, 2),
                y_pt=round(ty1 * sy, 2),
                w_pt=round((tx2 - tx1) * sx, 2),
                h_pt=round((ty2 - ty1) * sy, 2),
                num_rows=num_rows,
                num_cols=num_cols,
                col_widths_pt=col_widths_pt,
                row_heights_pt=row_heights_pt,
                cells=cells,
                has_visible_borders=True,
                is_hand_drawn=is_hand_drawn,
                header_row_detected=header_detected,
            )
        )

    # Standalone horizontal rules: MUST come from continuous solid horizontal ink lines (not Hough letter bridges!)
    rules: list[RuleBlock] = []
    unused_h = [
        h_lines[i]
        for i in range(len(h_lines))
        if not h_used[i]
        and (h_lines[i][2] - h_lines[i][0]) >= w * 0.25
        and float((inv[max(0, h_lines[i][1] - 2) : min(h, h_lines[i][1] + 3), max(0, h_lines[i][0]) : min(w, h_lines[i][2])].max(axis=0) > 0).mean()) >= 0.78
    ]
    unused_h.sort(key=lambda s: s[1])
    skip_next = False
    for idx, (x1, y1, x2, y2, th) in enumerate(unused_h):
        if skip_next:
            skip_next = False
            continue
        style = "single"
        # Detect letterhead double-rule: either 2 closely spaced unused lines OR 2 ink peaks separated by a white gap!
        if idx + 1 < len(unused_h):
            nx1, ny1, nx2, _, nth = unused_h[idx + 1]
            if abs(ny1 - y1) <= max(14, int(h * 0.015)) and abs(nx1 - x1) <= w * 0.08 and abs(nx2 - x2) <= w * 0.08:
                style = "double"
                th = max(th, nth)
                skip_next = True
        if style == "single":
            band_y1 = max(0, y1 - 14)
            band_y2 = min(h, y1 + 15)
            band = inv[band_y1:band_y2, max(0, x1) : min(w, x2)]
            if band.size > 0:
                row_fill = (band > 0).mean(axis=1) >= 0.45
                # Count separate runs of True (ink bars) separated by at least 1 False (white gap)
                transitions = sum(1 for k in range(len(row_fill)) if row_fill[k] and (k == 0 or not row_fill[k - 1]))
                if transitions >= 2:
                    style = "double"
        rules.append(
            RuleBlock(
                bbox_px=[x1, max(0, y1 - int(th)), max(4, x2 - x1), max(2, int(th * 2))],
                x1_pt=round(x1 * sx, 2),
                y1_pt=round(y1 * sy, 2),
                x2_pt=round(x2 * sx, 2),
                y2_pt=round(y2 * sy, 2),
                thickness_pt=round(max(0.75, min(4.0, th * sy)), 2),
                style=style,
                color_hex="#000000",
            )
        )

    return rules, tables
