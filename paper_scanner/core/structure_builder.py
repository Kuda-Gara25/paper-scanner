"""Document Structure Builder: converts raw OCR + tables + rules + figures into a faithful StructuredPage."""

from __future__ import annotations

import re
from typing import Any, Callable, Optional

import numpy as np

from paper_scanner.core.layout_model import (
    DocLine,
    FigureBlock,
    ParagraphBlock,
    RuleBlock,
    StructuredPage,
    StructuredTableBlock,
    StructuredTableCell,
    TextRun,
)
from paper_scanner.core.page_scale import PageScale, estimate_margins_pt, estimate_page_scale
from paper_scanner.core.region_segmenter import extract_non_text_figures
from paper_scanner.core.table_reconstructor import detect_rules_and_bordered_tables
from paper_scanner.core.text_attributes import compute_page_stroke_baseline, estimate_run_attributes

_LIST_RE = re.compile(r"^([•\-\*–—]|(\d{1,3}|[a-zA-Z]|[ivxIVX]{1,4})[.)])\s+")


def _box_inside_any(bbox: list[int], containers: list[list[int]], min_ratio: float = 0.55) -> bool:
    ax1, ay1, aw, ah = bbox
    area = max(1.0, float(aw * ah))
    for bx1, by1, bw, bh in containers:
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax1 + aw, bx1 + bw)
        iy2 = min(ay1 + ah, by1 + bh)
        if ix2 > ix1 and iy2 > iy1:
            if ((ix2 - ix1) * (iy2 - iy1)) / area >= min_ratio:
                return True
    return False


def _detect_alignment(
    lines: list[DocLine],
    content_left_pt: float,
    content_right_pt: float,
    page_w_pt: float,
) -> str:
    """Classify paragraph alignment: left, center, right, or justify."""
    if not lines:
        return "left"
    content_w = max(40.0, content_right_pt - content_left_pt)
    page_mid = page_w_pt * 0.5
    content_mid = (content_left_pt + content_right_pt) * 0.5

    left_gaps = [ln.x_pt - content_left_pt for ln in lines]
    right_gaps = [content_right_pt - (ln.x_pt + ln.w_pt) for ln in lines]
    centers = [ln.x_pt + ln.w_pt * 0.5 for ln in lines]

    # Single-line or multi-line centered (balanced left/right gaps around content_mid or page_mid)
    centered_lines = sum(
        1
        for i, ln in enumerate(lines)
        if ln.w_pt < content_w * 0.88
        and (abs(centers[i] - content_mid) <= 15.0 or abs(centers[i] - page_mid) <= 15.0)
        and abs(left_gaps[i] - right_gaps[i]) <= max(26.0, content_w * 0.14)
        and left_gaps[i] > 12.0
        and right_gaps[i] > 12.0
    )
    if centered_lines == len(lines):
        return "center"

    # Right-aligned (e.g. date / signature city at top-right or bottom-right)
    right_aligned_lines = sum(
        1
        for i, ln in enumerate(lines)
        if ln.w_pt < content_w * 0.72 and right_gaps[i] <= 18.0 and left_gaps[i] > content_w * 0.20
    )
    if right_aligned_lines == len(lines):
        return "right"

    # Justified (multi-line paragraph where non-last lines touch both left & right margins!)
    if len(lines) >= 2:
        non_last = lines[:-1]
        both_edges = sum(
            1
            for i in range(len(non_last))
            if abs(left_gaps[i]) <= 16.0 and abs(right_gaps[i]) <= 16.0 and non_last[i].w_pt >= content_w * 0.84
        )
        if both_edges >= max(1, len(non_last) - 1) and len(non_last) >= 1:
            return "justify"

    return "left"


def _detect_borderless_tables(
    row_groups: list[list[Any]],
    scale: PageScale,
) -> tuple[list[StructuredTableBlock], set[int]]:
    """Detect borderless aligned multi-column tables from horizontal line groups."""
    sx = scale.width_pt / max(1.0, float(scale.width_px))
    sy = scale.height_pt / max(1.0, float(scale.height_px))

    tables: list[StructuredTableBlock] = []
    used_group_indices: set[int] = set()

    run_start: Optional[int] = None
    for idx, grp in enumerate(row_groups):
        if len(grp) >= 2:
            if run_start is None:
                run_start = idx
        else:
            if run_start is not None and (idx - run_start) >= 3:
                tables.append(_build_borderless_table(row_groups[run_start:idx], sx, sy))
                used_group_indices.update(range(run_start, idx))
            run_start = None
    if run_start is not None and (len(row_groups) - run_start) >= 3:
        tables.append(_build_borderless_table(row_groups[run_start:], sx, sy))
        used_group_indices.update(range(run_start, len(row_groups)))

    return tables, used_group_indices


def _build_borderless_table(groups: list[list[Any]], sx: float, sy: float) -> StructuredTableBlock:
    """Reconstruct a borderless/whitespace-aligned table using X-column gutter clustering (DeepSplits / X-Y Cut)."""
    num_rows = len(groups)
    all_items = [ln for g in groups for ln in g]
    xs = [ln.bbox[0] for ln in all_items]
    ys = [ln.bbox[1] for ln in all_items]
    x2s = [ln.bbox[0] + ln.bbox[2] for ln in all_items]
    y2s = [ln.bbox[1] + ln.bbox[3] for ln in all_items]
    tx1, ty1, tx2, ty2 = min(xs), min(ys), max(x2s), max(y2s)
    tw_px = max(10, tx2 - tx1)
    tw_pt = tw_px * sx
    th_pt = (ty2 - ty1) * sy

    # Cluster column start X positions across all rows to find true column count & column X boundaries
    x_starts = sorted(ln.bbox[0] for ln in all_items)
    col_tol = max(18.0, tw_px * 0.06)
    col_clusters: list[list[int]] = [[x_starts[0]]]
    for xv in x_starts[1:]:
        if xv - float(np.mean(col_clusters[-1])) <= col_tol:
            col_clusters[-1].append(xv)
        else:
            col_clusters.append([xv])
    col_anchors = [float(np.mean(cl)) for cl in col_clusters]
    num_cols = max(2, len(col_anchors))

    # Derive proportional column widths from column anchors
    col_bounds_px: list[float] = [float(tx1)]
    for i in range(1, num_cols):
        col_bounds_px.append((col_anchors[i - 1] + col_anchors[i]) * 0.5)
    col_bounds_px.append(float(tx2))
    col_w = [round(max(18.0, (col_bounds_px[i + 1] - col_bounds_px[i]) * sx), 2) for i in range(num_cols)]

    row_h: list[float] = []
    for g in groups:
        rh = max(ln.bbox[3] for ln in g) * sy if g else 16.0
        row_h.append(round(max(14.0, rh + 4.0), 2))

    no_b = {"width_pt": 0.0, "color": "#FFFFFF", "style": "none"}
    cells: list[StructuredTableCell] = []
    for r, g in enumerate(groups):
        row_map: dict[int, list[Any]] = {c: [] for c in range(num_cols)}
        for ln in g:
            cx_start = float(ln.bbox[0])
            best_c = min(range(num_cols), key=lambda c_i: abs(cx_start - col_anchors[c_i]))
            row_map[best_c].append(ln)

        ry_pt = round(min(ln.bbox[1] for ln in g) * sy, 2) if g else round(ty1 * sy, 2)
        for c in range(num_cols):
            items_in_cell = row_map[c]
            txt = " ".join(it.text for it in items_in_cell).strip()
            bb = items_in_cell[0].bbox if items_in_cell else [int(col_bounds_px[c]), int(ry_pt / max(1e-5, sy)), 10, 10]
            cells.append(
                StructuredTableCell(
                    row=r,
                    col=c,
                    bbox_px=bb,
                    x_pt=round(col_bounds_px[c] * sx, 2),
                    y_pt=ry_pt,
                    w_pt=col_w[c],
                    h_pt=row_h[r],
                    text=txt,
                    borders={"top": no_b, "bottom": no_b, "left": no_b, "right": no_b},
                )
            )
    return StructuredTableBlock(
        bbox_px=[tx1, ty1, max(4, tx2 - tx1), max(4, ty2 - ty1)],
        x_pt=round(tx1 * sx, 2),
        y_pt=round(ty1 * sy, 2),
        w_pt=round(tw_pt, 2),
        h_pt=round(th_pt, 2),
        num_rows=num_rows,
        num_cols=num_cols,
        col_widths_pt=col_w,
        row_heights_pt=row_h,
        cells=cells,
        has_visible_borders=False,
        is_hand_drawn=False,
    )


def build_structured_page(
    page_bgr: np.ndarray,
    ocr_lines: list[Any],  # list[LineBox]
    page_idx: int = 0,
    cell_ocr_fn: Optional[Callable[[np.ndarray], tuple[str, float]]] = None,
    paper_spec: str = "Auto",
    orientation: str = "auto",
    custom_mm: Optional[tuple[float, float]] = None,
    bg_remove_strength: int = 60,
) -> StructuredPage:
    """Reconstruct complete StructuredPage (paragraphs, font attrs, tables, rules, figures) in physical points."""
    h, w = page_bgr.shape[:2]
    scale = estimate_page_scale(w, h, paper_spec=paper_spec, orientation=orientation, custom_mm=custom_mm)
    sx = scale.pt_per_px_x
    sy = scale.pt_per_px_y

    # 1. Detect standalone rules & bordered tables (printed + hand-drawn wobbly attendance tables!)
    rules, bordered_tables = detect_rules_and_bordered_tables(
        page_bgr, scale, cell_ocr_fn=cell_ocr_fn, bg_remove_strength=bg_remove_strength
    )

    # 2. Extract non-text figures (logos, stamps, signatures, photos) and absorb any text inside logos
    line_bboxes = [ln.bbox for ln in ocr_lines]
    figures, absorbed_line_idxs = extract_non_text_figures(
        page_bgr, scale, line_bboxes, bordered_tables, rules, bg_remove_strength=bg_remove_strength
    )

    table_boxes = [t.bbox_px for t in bordered_tables]

    # Populate bordered table cells from OCR lines if cell_ocr_fn was not provided or cell was empty
    for tbl in bordered_tables:
        for cell in tbl.cells:
            if not cell.text and not cell.is_signature_image:
                inside_txts = [
                    ln.text
                    for idx, ln in enumerate(ocr_lines)
                    if idx not in absorbed_line_idxs and _box_inside_any(ln.bbox, [cell.bbox_px], min_ratio=0.45)
                ]
                if inside_txts:
                    cell.text = " ".join(inside_txts).strip()
            if cell.text:
                # Use matching OCR line bbox inside cell (never measure cell border as text height/underline!)
                inside_lns = [
                    ln.bbox
                    for idx, ln in enumerate(ocr_lines)
                    if idx not in absorbed_line_idxs and _box_inside_any(ln.bbox, [cell.bbox_px], min_ratio=0.45)
                ]
                if inside_lns:
                    attr_bb = [
                        min(b[0] for b in inside_lns),
                        min(b[1] for b in inside_lns),
                        max(b[0] + b[2] for b in inside_lns) - min(b[0] for b in inside_lns),
                        max(b[1] + b[3] for b in inside_lns) - min(b[1] for b in inside_lns),
                    ]
                else:
                    cx, cy, cw, ch = cell.bbox_px
                    pad = min(6, cw // 5, ch // 5)
                    attr_bb = [cx + pad, cy + pad, max(4, cw - 2 * pad), max(4, ch - 2 * pad)]
                st = estimate_run_attributes(page_bgr, attr_bb, cell.text, scale)
                cell.runs = [
                    TextRun(
                        text=cell.text,
                        bbox_px=cell.bbox_px,
                        x_pt=cell.x_pt,
                        y_pt=cell.y_pt,
                        w_pt=cell.w_pt,
                        h_pt=cell.h_pt,
                        font_family=st.font_family,
                        font_size_pt=st.font_size_pt,
                        bold=st.bold or (cell.row == 0 and tbl.header_row_detected),
                        italic=st.italic,
                        underline=st.underline,
                        color_hex=st.color_hex,
                        font_match_score=st.font_match_score,
                    )
                ]

    # 3. Remaining text lines (outside bordered tables & outside absorbed logos)
    free_lines = [
        ln
        for idx, ln in enumerate(ocr_lines)
        if idx not in absorbed_line_idxs and not _box_inside_any(ln.bbox, table_boxes, min_ratio=0.50)
    ]

    # Group horizontally aligned lines (for tab stops & borderless table detection)
    sorted_y = sorted(free_lines, key=lambda l: (l.bbox[1], l.bbox[0]))
    row_groups: list[list[Any]] = []
    for ln in sorted_y:
        cy = ln.bbox[1] + ln.bbox[3] * 0.5
        placed = False
        for grp in row_groups:
            ref = grp[0]
            ref_cy = ref.bbox[1] + ref.bbox[3] * 0.5
            tol = max(10.0, min(ref.bbox[3], ln.bbox[3]) * 0.55)
            if abs(cy - ref_cy) <= tol:
                grp.append(ln)
                placed = True
                break
        if not placed:
            row_groups.append([ln])
    for grp in row_groups:
        grp.sort(key=lambda l: l.bbox[0])

    borderless_tables, tbl_group_idxs = _detect_borderless_tables(row_groups, scale)

    # Estimate page margins from all content bounds
    all_content_boxes = (
        [ln.bbox for ln in free_lines]
        + [t.bbox_px for t in bordered_tables]
        + [t.bbox_px for t in borderless_tables]
        + [r.bbox_px for r in rules]
        + [f.bbox_px for f in figures]
    )
    m_top, m_bot, m_left, m_right = estimate_margins_pt(all_content_boxes, scale)
    content_left_pt = m_left
    content_right_pt = scale.width_pt - m_right

    # Compute page-relative normal-text stroke baseline to eliminate Bold Mimicry
    page_stroke_base = compute_page_stroke_baseline(page_bgr, [ln.bbox for ln in ocr_lines])

    # 4. Build DocLines with full font/style attributes + tab stops
    doc_lines: list[DocLine] = []
    for g_idx, grp in enumerate(row_groups):
        if g_idx in tbl_group_idxs:
            continue
        runs: list[TextRun] = []
        tab_stops: list[float] = []
        prev_x2_pt: Optional[float] = None
        for ln in grp:
            is_hw = getattr(ln, "engine_used", "") == "trocr-onnx"
            st = estimate_run_attributes(
                page_bgr, ln.bbox, ln.text, scale, is_handwritten=is_hw, page_stroke_baseline=page_stroke_base
            )
            rx_pt = round(ln.bbox[0] * sx, 2)
            ry_pt = round(ln.bbox[1] * sy, 2)
            rw_pt = round(ln.bbox[2] * sx, 2)
            rh_pt = round(ln.bbox[3] * sy, 2)
            tab_before = False
            if prev_x2_pt is not None and (rx_pt - prev_x2_pt) > max(14.0, st.font_size_pt * 1.6):
                tab_before = True
                tab_stops.append(rx_pt)
            runs.append(
                TextRun(
                    text=ln.text,
                    bbox_px=ln.bbox,
                    x_pt=rx_pt,
                    y_pt=ry_pt,
                    w_pt=rw_pt,
                    h_pt=rh_pt,
                    font_family=st.font_family,
                    font_size_pt=st.font_size_pt,
                    bold=st.bold,
                    italic=st.italic,
                    underline=st.underline,
                    strikethrough=st.strikethrough,
                    color_hex=st.color_hex,
                    is_handwritten=is_hw,
                    font_match_score=st.font_match_score,
                    confidence=ln.confidence,
                    tab_before=tab_before,
                )
            )
            prev_x2_pt = rx_pt + rw_pt

        if not runs:
            continue
        lx1 = min(r.bbox_px[0] for r in runs)
        ly1 = min(r.bbox_px[1] for r in runs)
        lx2 = max(r.bbox_px[0] + r.bbox_px[2] for r in runs)
        ly2 = max(r.bbox_px[1] + r.bbox_px[3] for r in runs)
        doc_lines.append(
            DocLine(
                runs=runs,
                bbox_px=[lx1, ly1, max(4, lx2 - lx1), max(4, ly2 - ly1)],
                x_pt=round(lx1 * sx, 2),
                y_pt=round(ly1 * sy, 2),
                w_pt=round((lx2 - lx1) * sx, 2),
                h_pt=round((ly2 - ly1) * sy, 2),
                baseline_pt=round((ly1 + (ly2 - ly1) * 0.82) * sy, 2),
                tab_stops_pt=tab_stops,
            )
        )

    # 5. Group DocLines into ParagraphBlocks with alignment, indentation, list markers, spacing & header/footer
    paragraphs: list[ParagraphBlock] = []
    cur_lines: list[DocLine] = []

    def _flush_paragraph() -> None:
        if not cur_lines:
            return
        px1 = min(l.bbox_px[0] for l in cur_lines)
        py1 = min(l.bbox_px[1] for l in cur_lines)
        px2 = max(l.bbox_px[0] + l.bbox_px[2] for l in cur_lines)
        py2 = max(l.bbox_px[1] + l.bbox_px[3] for l in cur_lines)
        align = _detect_alignment(cur_lines, content_left_pt, content_right_pt, scale.width_pt)

        # Indentation
        first_x = cur_lines[0].x_pt
        body_x = min(l.x_pt for l in cur_lines[1:]) if len(cur_lines) > 1 else first_x
        left_indent = max(0.0, round(body_x - content_left_pt, 1)) if align == "left" else 0.0
        first_indent = round(first_x - body_x, 1) if (align in ("left", "justify") and abs(first_x - body_x) >= 6.0) else 0.0

        # Line spacing multiplier snapped to standard Word steps (1.0, 1.15, 1.5, 2.0)
        if len(cur_lines) >= 2:
            diffs = [cur_lines[i + 1].y_pt - cur_lines[i].y_pt for i in range(len(cur_lines) - 1)]
            avg_font = float(np.mean([r.font_size_pt for l in cur_lines for r in l.runs]))
            raw_mult = float(np.clip(float(np.median(diffs)) / max(8.0, avg_font * 1.18), 1.0, 2.2))
            mult = min((1.0, 1.15, 1.5, 2.0), key=lambda s: abs(s - raw_mult))
        else:
            mult = 1.15

        # List marker detection
        m_list = _LIST_RE.match(cur_lines[0].text.strip())
        list_marker = m_list.group(1) if m_list else ""
        list_level = int(left_indent // 18.0) if list_marker else 0

        # Header / footer zone detection (top/bottom 8.5% of page)
        py_pt = py1 * sy
        is_header = py_pt < scale.height_pt * 0.075 and len(cur_lines) <= 2
        is_footer = (py2 * sy) > scale.height_pt * 0.925 and len(cur_lines) <= 2

        paragraphs.append(
            ParagraphBlock(
                bbox_px=[px1, py1, max(4, px2 - px1), max(4, py2 - py1)],
                x_pt=round(px1 * sx, 2),
                y_pt=round(py1 * sy, 2),
                w_pt=round((px2 - px1) * sx, 2),
                h_pt=round((py2 - py1) * sy, 2),
                lines=list(cur_lines),
                alignment=align,
                left_indent_pt=left_indent,
                first_line_indent_pt=first_indent,
                line_spacing_mult=round(mult, 2),
                list_marker=list_marker,
                list_level=list_level,
                is_header=is_header,
                is_footer=is_footer,
            )
        )
        cur_lines.clear()

    # Compute typical intra-paragraph vertical gap so 1.5x / 2.0x spaced paragraphs stay intact
    all_vgaps = [
        doc_lines[i].y_pt - (doc_lines[i - 1].y_pt + doc_lines[i - 1].h_pt)
        for i in range(1, len(doc_lines))
        if 0.0 <= (doc_lines[i].y_pt - (doc_lines[i - 1].y_pt + doc_lines[i - 1].h_pt)) <= 36.0
    ]
    typical_v_gap = float(np.median(all_vgaps)) if all_vgaps else 12.0

    for ln in doc_lines:
        if not cur_lines:
            cur_lines.append(ln)
            continue
        prev = cur_lines[-1]
        v_gap = ln.y_pt - (prev.y_pt + prev.h_pt)
        prev_font = prev.runs[0].font_size_pt if prev.runs else 11.0
        cur_font = ln.runs[0].font_size_pt if ln.runs else 11.0
        # Split paragraph on genuine paragraph-break vertical gap, font size jump, list marker, tab stops, or rule between lines
        has_rule_between = any(prev.y_pt < r.y1_pt < ln.y_pt for r in rules)
        starts_list = bool(_LIST_RE.match(ln.text.strip()))
        prev_centered = abs((prev.x_pt + prev.w_pt * 0.5) - scale.width_pt * 0.5) <= 14.0 and prev.w_pt < (content_right_pt - content_left_pt) * 0.80
        cur_centered = abs((ln.x_pt + ln.w_pt * 0.5) - scale.width_pt * 0.5) <= 14.0 and ln.w_pt < (content_right_pt - content_left_pt) * 0.80

        font_jump = (abs(cur_font - prev_font) >= 3.5) and (abs(ln.h_pt - prev.h_pt) >= 2.8)
        if (
            v_gap > max(12.0, prev_font * 1.95, typical_v_gap * 1.45)
            or font_jump
            or starts_list
            or bool(ln.tab_stops_pt)
            or bool(prev.tab_stops_pt)
            or has_rule_between
            or (prev_centered != cur_centered)
        ):
            _flush_paragraph()
        cur_lines.append(ln)
    _flush_paragraph()

    # Harmonize minor font-size jitter & enforce single majority font family per paragraph (F3-2)
    for para in paragraphs:
        p_runs = [r for l in para.lines for r in l.runs if r.text.strip()]
        if len(p_runs) >= 2:
            sizes = [r.font_size_pt for r in p_runs]
            med_sz = float(np.median(sizes))
            # Snap runs within ±1.2 pt of paragraph median to consistent clean paragraph size
            for r in p_runs:
                if abs(r.font_size_pt - med_sz) <= 1.2:
                    r.font_size_pt = med_sz
            # Majority vote for paragraph font family
            fam_counts: dict[str, int] = {}
            for r in p_runs:
                fam_counts[r.font_family] = fam_counts.get(r.font_family, 0) + len(r.text)
            maj_fam = max(fam_counts.items(), key=lambda kv: kv[1])[0]
            for r in p_runs:
                r.font_family = maj_fam

    # Compute exact space_before_pt between consecutive blocks (capped to prevent vertical inflation)
    all_blocks: list[Any] = paragraphs + rules + bordered_tables + borderless_tables + figures
    all_blocks.sort(key=lambda b: (getattr(b, "y_pt", 0.0), getattr(b, "x_pt", 0.0)))

    prev_bottom_pt = m_top
    for blk in all_blocks:
        if isinstance(blk, ParagraphBlock):
            gap = max(0.0, blk.y_pt - prev_bottom_pt)
            blk.space_before_pt = round(min(22.0, gap * 0.75), 1)
            blk.space_after_pt = 2.0
            prev_bottom_pt = blk.y_pt + blk.h_pt
        elif isinstance(blk, StructuredTableBlock):
            prev_bottom_pt = blk.y_pt + blk.h_pt
        elif isinstance(blk, RuleBlock):
            prev_bottom_pt = max(prev_bottom_pt, blk.y2_pt + blk.thickness_pt)

    # Re-render vertical height validation: ensure reconstructed content fits the physical page budget
    printable_h = max(120.0, scale.height_pt - m_top - m_bot)
    est_h = 0.0
    for blk in all_blocks:
        if isinstance(blk, ParagraphBlock):
            if blk.is_header or blk.is_footer:
                continue
            avg_fs = float(np.mean([r.font_size_pt for l in blk.lines for r in l.runs])) if blk.lines else 11.0
            est_h += blk.space_before_pt + blk.space_after_pt + len(blk.lines) * avg_fs * blk.line_spacing_mult * 1.15
        elif isinstance(blk, StructuredTableBlock):
            est_h += blk.h_pt + 4.0
        elif isinstance(blk, RuleBlock):
            est_h += 6.0
        elif isinstance(blk, FigureBlock):
            est_h += blk.h_pt * 0.5 + 4.0
    if est_h > printable_h * 0.96:
        for blk in all_blocks:
            if isinstance(blk, ParagraphBlock):
                blk.space_before_pt = round(blk.space_before_pt * 0.4, 1)
                blk.space_after_pt = 1.0

    raw_text = "\n\n".join(b.text for b in all_blocks if isinstance(b, ParagraphBlock) and b.text.strip())
    return StructuredPage(
        page_idx=page_idx,
        width_px=w,
        height_px=h,
        dpi=round(scale.dpi, 1),
        paper_size=scale.paper_size,
        width_mm=scale.width_mm,
        height_mm=scale.height_mm,
        width_pt=round(scale.width_pt, 2),
        height_pt=round(scale.height_pt, 2),
        margin_top_pt=m_top,
        margin_bottom_pt=m_bot,
        margin_left_pt=m_left,
        margin_right_pt=m_right,
        blocks=all_blocks,
        raw_text=raw_text,
    )
