"""Document Text Attribute Estimation & Font Matcher (Size, Bold, Italic, Underline, Color, Nearest Word Font)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import ImageFont

from paper_scanner.core.page_scale import PageScale, snap_to_word_font_pt

# Standard Windows font files for width-fit refinement (Section 9.3)
_CANDIDATE_FONT_FILES: dict[str, list[str]] = {
    "Times New Roman": [r"C:\Windows\Fonts\times.ttf", r"C:\Windows\Fonts\georgia.ttf"],
    "Arial": [r"C:\Windows\Fonts\arial.ttf"],
    "Calibri": [r"C:\Windows\Fonts\calibri.ttf", r"C:\Windows\Fonts\segoeui.ttf"],
    "Courier New": [r"C:\Windows\Fonts\cour.ttf", r"C:\Windows\Fonts\consola.ttf"],
}

# Fallback average character width ratios (width / font_size_pt) if a TTF is absent
_FALLBACK_CHAR_WIDTH_RATIO: dict[str, float] = {
    "Times New Roman": 0.455,
    "Calibri": 0.465,
    "Arial": 0.515,
    "Courier New": 0.600,
}

_FONT_CACHE: dict[tuple[str, int], Optional[ImageFont.FreeTypeFont]] = {}


def _get_pil_font(family: str, size_px: int) -> Optional[ImageFont.FreeTypeFont]:
    key = (family, max(8, size_px))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    for path_str in _CANDIDATE_FONT_FILES.get(family, []):
        p = Path(path_str)
        if p.exists():
            try:
                f = ImageFont.truetype(str(p), key[1])
                _FONT_CACHE[key] = f
                return f
            except Exception:
                continue
    _FONT_CACHE[key] = None
    return None


@dataclass
class EstimatedTextStyle:
    font_family: str = "Times New Roman"
    font_size_pt: float = 11.0
    bold: bool = False
    italic: bool = False
    underline: bool = False
    strikethrough: bool = False
    color_hex: str = "#000000"
    font_match_score: float = 0.85


def _measure_candidate_width_px(family: str, text: str, font_size_pt: float, dpi: float) -> float:
    size_px = max(8, int(round(font_size_pt * dpi / 72.0)))
    f = _get_pil_font(family, size_px)
    if f is not None:
        try:
            bbox = f.getbbox(text)
            if bbox:
                return float(max(1, bbox[2] - bbox[0]))
        except Exception:
            pass
    return len(text) * font_size_pt * _FALLBACK_CHAR_WIDTH_RATIO.get(family, 0.48) * (dpi / 72.0)


def compute_page_stroke_baseline(page_bgr: np.ndarray, bboxes_px: list[list[int]]) -> float:
    """Estimate the page's median normal-text stroke ratio to prevent Bold Mimicry under ink bleed/noise (F4-3)."""
    if not bboxes_px:
        return 0.105
    ih, iw = page_bgr.shape[:2]
    ratios: list[float] = []
    step = max(1, len(bboxes_px) // 20)
    for x, y, bw, bh in bboxes_px[::step][:20]:
        if bw < 8 or bh < 10:
            continue
        crop = page_bgr[max(0, y) : min(ih, y + bh), max(0, x) : min(iw, x + bw)]
        if crop.size == 0:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if (inv > 0).sum() < 12:
            continue
        dist = cv2.distanceTransform((inv > 0).astype(np.uint8), cv2.DIST_L2, 3)
        nz = dist[dist > 0]
        if len(nz) > 8:
            sw = float(np.percentile(nz, 85)) * 2.0
            ratios.append(sw / max(6.0, float(bh) * 0.78))
    if not ratios:
        return 0.105
    # Lower 40th percentile represents regular (non-bold) body text on this page
    return float(np.clip(np.percentile(ratios, 40), 0.08, 0.15))


def estimate_run_attributes(
    page_bgr: np.ndarray,
    bbox_px: list[int],
    text: str,
    scale: PageScale,
    is_handwritten: bool = False,
    default_family: str = "Times New Roman",
    page_stroke_baseline: float = 0.105,
) -> EstimatedTextStyle:
    """Estimate font size, bold, italic, underline, strikethrough, color, and closest Word font family."""
    ih, iw = page_bgr.shape[:2]
    x, y, bw, bh = bbox_px
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(iw, x + max(1, bw))
    y2 = min(ih, y + max(1, bh))
    crop = page_bgr[y1:y2, x1:x2]
    if crop.size == 0 or bw < 4 or bh < 4:
        return EstimatedTextStyle(font_family=default_family)

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    # Local contrast normalization before Otsu (prevents shadow-induced Bold Mimicry)
    if float(gray.std()) < 38.0 and gray.shape[0] >= 8 and gray.shape[1] >= 8:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    # Otsu ink mask (1 where ink is present)
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_pixels = inv > 0
    ink_count = int(ink_pixels.sum())

    # 1. Color estimation from ink pixels
    color_hex = "#000000"
    if crop.ndim == 3 and ink_count >= 6:
        # Use darkest 60% of ink pixels to avoid anti-aliasing bleed
        ink_bgr = crop[ink_pixels]
        lum = 0.114 * ink_bgr[:, 0] + 0.587 * ink_bgr[:, 1] + 0.299 * ink_bgr[:, 2]
        cutoff = np.percentile(lum, 60)
        core = ink_bgr[lum <= cutoff]
        if len(core) > 0:
            b, g, r = np.median(core, axis=0)
            if max(r, g, b) < 62 and (max(r, g, b) - min(r, g, b)) < 28:
                color_hex = "#000000"
            else:
                color_hex = f"#{int(r):02X}{int(g):02X}{int(b):02X}"

    # 2. Underline detection (look inside bottom 18% of box + 4px below box)
    underline = False
    u_y1 = max(0, y2 - max(3, int(bh * 0.20)))
    u_y2 = min(ih, y2 + max(3, int(bh * 0.18)))
    if u_y2 > u_y1 and x2 > x1:
        u_strip = cv2.cvtColor(page_bgr[u_y1:u_y2, x1:x2], cv2.COLOR_BGR2GRAY)
        _, u_inv = cv2.threshold(u_strip, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        row_fill = (u_inv > 0).mean(axis=1)
        if len(row_fill) > 0 and float(row_fill.max()) >= 0.72:
            # Verify underline is thin (not a tall dark block)
            thick_rows = int((row_fill >= 0.65).sum())
            if 1 <= thick_rows <= max(3, int(bh * 0.22)):
                underline = True

    # 3. Strikethrough detection (thin continuous horizontal bar across vertical middle 38..62%)
    strikethrough = False
    mid_y1 = int(bh * 0.38)
    mid_y2 = max(mid_y1 + 2, int(bh * 0.62))
    if mid_y2 <= inv.shape[0]:
        mid_fill = (inv[mid_y1:mid_y2, :] > 0).mean(axis=1)
        if len(mid_fill) > 0 and float(mid_fill.max()) >= 0.78:
            strikethrough = True

    # 4. Accurate Font Size (pt) from sub-pixel vertical ink span directly scaled by physical paper pt_per_px_y
    ink_for_h = inv[: max(4, int(bh * 0.85)), :] if underline else inv
    row_proj = (ink_for_h > 0).sum(axis=1)
    nz_rows = np.where(row_proj > max(1, int(bw * 0.012)))[0]
    if len(nz_rows) >= 3:
        ink_h_px = float(nz_rows[-1] - nz_rows[0] + 1)
    else:
        ink_h_px = float(bh) * 0.74

    # Separate cap-height / x-height / ascender+descender typographic ratios from physical scale
    has_tall = any(c.isupper() or c.isdigit() or c in "bdfhklt" for c in text)
    has_desc = any(c in "gjpqy" for c in text)
    if has_tall and has_desc:
        denom = 0.92
    elif has_tall:
        denom = 0.70
    else:
        denom = 0.49
    raw_pt = (ink_h_px * scale.pt_per_px_y) / denom

    # Width-fit guard: prevent oversized font when box height has extra padding
    col_proj_pre = (ink_for_h > 0).sum(axis=0)
    nz_cols_pre = np.where(col_proj_pre > 0)[0]
    actual_w_px_pre = float(nz_cols_pre[-1] - nz_cols_pre[0] + 1) if len(nz_cols_pre) >= 3 else float(bw)
    if len(text.strip()) >= 6 and actual_w_px_pre > 12:
        pred_w_pre = _measure_candidate_width_px(default_family, text.strip(), raw_pt, scale.dpi)
        if pred_w_pre > actual_w_px_pre * 1.28:
            raw_pt = raw_pt * (actual_w_px_pre * 1.12 / max(1.0, pred_w_pre))

    font_size_pt = snap_to_word_font_pt(raw_pt)

    if is_handwritten:
        return EstimatedTextStyle(
            font_family=default_family,
            font_size_pt=font_size_pt,
            bold=False,
            italic=False,
            underline=underline,
            strikethrough=strikethrough,
            color_hex=color_hex,
            font_match_score=0.70,
        )

    # 5. Bold detection via distance transform stroke width relative to page baseline (mitigates Bold Mimicry!)
    bold = False
    if ink_count >= 12 and ink_h_px >= 8:
        dist = cv2.distanceTransform((ink_for_h > 0).astype(np.uint8), cv2.DIST_L2, 3)
        nz_dist = dist[dist > 0]
        if len(nz_dist) > 8:
            # Peak stroke half-width (85th percentile approximates skeleton radius)
            stroke_width_px = float(np.percentile(nz_dist, 85)) * 2.0
            stroke_ratio = stroke_width_px / max(6.0, ink_h_px)
            ink_density = float((ink_for_h > 0).mean())
            dyn_thresh = max(0.135, page_stroke_baseline * 1.24)
            if stroke_ratio >= dyn_thresh or (stroke_ratio >= max(0.118, page_stroke_baseline * 1.12) and ink_density >= 0.34):
                bold = True

    # 6. Italic detection via horizontal slant of vertical strokes (Sobel angle / shear moments)
    italic = False
    if ink_count >= 25 and len(text.strip()) >= 3 and ink_h_px >= 10:
        # Compute connected components' average shear (mu11 / mu02)
        num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats((ink_for_h > 0).astype(np.uint8))
        shears: list[float] = []
        for lbl in range(1, min(num_lbl, 30)):
            cw = stats[lbl, cv2.CC_STAT_WIDTH]
            ch = stats[lbl, cv2.CC_STAT_HEIGHT]
            area = stats[lbl, cv2.CC_STAT_AREA]
            if ch < max(7, int(ink_h_px * 0.45)) or area < 12 or cw > ch * 2.2:
                continue
            ys, xs = np.where(labels == lbl)
            ym = ys - ys.mean()
            xm = xs - xs.mean()
            mu02 = float(np.sum(ym * ym))
            if mu02 > 10.0:
                # Positive slant to the right means top pixels (smaller y) have larger x -> -mu11 / mu02 > 0
                shears.append(-float(np.sum(xm * ym)) / mu02)
        if len(shears) >= 2:
            med_shear = float(np.median(shears))
            if 0.14 <= med_shear <= 0.48:
                italic = True

    # 7. Font family classification + width-fit refinement (Section 9.3)
    # Check stroke thickness variance (serif has higher contrast) + width fit against candidates
    candidates = ["Times New Roman", "Arial", "Calibri", "Courier New"]
    # Measure actual horizontal ink span of the text
    col_proj = (ink_for_h > 0).sum(axis=0)
    nz_cols = np.where(col_proj > 0)[0]
    actual_w_px = float(nz_cols[-1] - nz_cols[0] + 1) if len(nz_cols) >= 3 else float(bw)

    best_family = default_family
    best_score = -1.0
    if len(text.strip()) >= 4:
        for fam in candidates:
            pred_w = _measure_candidate_width_px(fam, text.strip(), font_size_pt, scale.dpi)
            rel_err = abs(pred_w - actual_w_px) / max(10.0, actual_w_px)
            score = max(0.0, 1.0 - rel_err)
            # Slight prior for Times New Roman / Arial in formal Indonesian office/university docs
            if fam == "Times New Roman":
                score += 0.02
            elif fam == "Arial":
                score += 0.01
            if score > best_score:
                best_score = score
                best_family = fam
    else:
        best_score = 0.80

    return EstimatedTextStyle(
        font_family=best_family,
        font_size_pt=font_size_pt,
        bold=bold,
        italic=italic,
        underline=underline,
        strikethrough=strikethrough,
        color_hex=color_hex,
        font_match_score=round(float(np.clip(best_score, 0.0, 1.0)), 3),
    )
