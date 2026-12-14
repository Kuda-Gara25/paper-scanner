"""Non-Text Region Segmenter: extracts logos, stamps, signatures & photos with 6-level Background Removal (0%, 20%, 40%, 60%, 80%, 100%)."""

from __future__ import annotations

import cv2
import numpy as np

from paper_scanner.core.layout_model import FigureBlock, RuleBlock, StructuredTableBlock, decode_png_b64, encode_png_b64
from paper_scanner.core.page_scale import PageScale

BG_REMOVE_LEVELS: tuple[int, ...] = (0, 20, 40, 60, 80, 100)


def remove_background_with_strength(bgr: np.ndarray, strength: int = 60) -> np.ndarray:
    """
    Remove paper background from an unrecognized image/logo/stamp/signature crop at 6 user-selectable levels:
    0% (no removal), 20% (very gentle), 40% (soft), 60% (balanced default), 80% (strong), 100% (maximum aggressive).
    Higher strength strictly increases background removal aggressiveness while preserving vivid ink & logo colors.
    """
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    elif bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)

    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    s_level = int(np.clip(strength, 0, 100))
    if s_level <= 0:
        bgra[:, :, 3] = 255
        return bgra

    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Estimate local paper background color from the crop's outer border ring
    border_pixels = np.concatenate(
        [
            lab[0, :, :],
            lab[h - 1, :, :],
            lab[:, 0, :],
            lab[:, w - 1, :],
        ],
        axis=0,
    )
    # Use the brightest 60% of border pixels as the local paper reference color
    bright_cut = float(np.percentile(border_pixels[:, 0], 40))
    paper_samples = border_pixels[border_pixels[:, 0] >= bright_cut]
    paper_lab = np.median(paper_samples, axis=0) if len(paper_samples) > 0 else np.array([245.0, 128.0, 128.0], dtype=np.float32)

    # Color distance in perceptual LAB space from local paper background
    d_lab = np.linalg.norm(lab - paper_lab[None, None, :], axis=2)

    # Monotonic thresholds tuned for the 5 active levels (20, 40, 60, 80, 100%)
    # (v_min, s_max, lab_dist_max, erode_px)
    level_params = {
        20: (242, 18, 6.0, 0),
        40: (226, 28, 14.0, 0),
        60: (208, 38, 24.0, 0),
        80: (184, 52, 38.0, 0),
        100: (156, 68, 54.0, 1),
    }
    nearest = min(level_params.keys(), key=lambda k: abs(k - s_level))
    v_min, s_max, lab_max, erode_px = level_params[nearest]

    # Pixel is background if bright low-saturation paper OR close to border paper tone (and not deeply dark ink)
    is_bright_paper = (hsv[:, :, 2] >= v_min) & (hsv[:, :, 1] <= s_max)
    is_near_border_paper = (d_lab <= lab_max) & (hsv[:, :, 2] >= max(110, v_min - 35))
    bg_mask = is_bright_paper | is_near_border_paper

    alpha = np.where(bg_mask, 0, 255).astype(np.uint8)

    # At 100% strength, also erode 1px paper halo fringe around foreground edges for ultra-clean cutout
    if erode_px > 0 and min(h, w) >= 12:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        alpha = cv2.erode(alpha, k, iterations=erode_px)

    bgra[:, :, 3] = alpha
    return bgra


def reprocess_figure_background(raw_image_png_b64: str, strength: int) -> str:
    """Re-apply background removal at a new strength level (0..100%) from the preserved lossless raw crop."""
    raw = decode_png_b64(raw_image_png_b64)
    if raw is None or raw.size == 0:
        return raw_image_png_b64
    out_bgra = remove_background_with_strength(raw, strength=strength)
    return encode_png_b64(out_bgra)


def _bbox_overlap_ratio(a: list[int], b: list[int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax1 + aw, bx1 + bw)
    iy2 = min(ay1 + ah, by1 + bh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    return inter / max(1.0, float(aw * ah))


def extract_non_text_figures(
    page_bgr: np.ndarray,
    scale: PageScale,
    text_line_bboxes: list[list[int]],
    tables: list[StructuredTableBlock],
    rules: list[RuleBlock],
    bg_remove_strength: int = 60,
) -> tuple[list[FigureBlock], set[int]]:
    """
    Detect non-text regions (logos, colored stamps, signatures, embedded photos) outside text & tables.
    Computes exact physical dimensions (x_pt, y_pt, w_pt, h_pt) directly from paper scale and preserves
    both raw crop & background-removed PNG so users can adjust removal strength (0%-100%) anytime.
    """
    h, w = page_bgr.shape[:2]
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY) if page_bgr.ndim == 3 else page_bgr
    hsv = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2HSV) if page_bgr.ndim == 3 else None

    inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11)
    if hsv is not None:
        color_mask = ((hsv[:, :, 1] > 48) & (hsv[:, :, 2] < 245)).astype(np.uint8) * 255
        inv = cv2.bitwise_or(inv, color_mask)

    for tbl in tables:
        x, y, bw, bh = tbl.bbox_px
        cv2.rectangle(inv, (max(0, x - 4), max(0, y - 4)), (min(w, x + bw + 4), min(h, y + bh + 4)), 0, -1)
    for rl in rules:
        x, y, bw, bh = rl.bbox_px
        cv2.rectangle(inv, (max(0, x - 4), max(0, y - 4)), (min(w, x + bw + 4), min(h, y + bh + 4)), 0, -1)

    masked_lines = set()
    for idx, (x, y, bw, bh) in enumerate(text_line_bboxes):
        crop_hsv = hsv[max(0, y) : min(h, y + bh), max(0, x) : min(w, x + bw)] if hsv is not None else None
        is_colored_graphic = bool(crop_hsv is not None and crop_hsv.size > 0 and (crop_hsv[:, :, 1] > 60).mean() > 0.18)
        if not is_colored_graphic:
            cv2.rectangle(inv, (max(0, x - 2), max(0, y - 2)), (min(w, x + bw + 2), min(h, y + bh + 2)), 0, -1)
            masked_lines.add(idx)

    k = max(9, int(min(w, h) * 0.014))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    grouped = cv2.dilate(inv, kernel, iterations=2)

    figures: list[FigureBlock] = []
    absorbed_lines: set[int] = set()

    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if bw < max(28, int(w * 0.035)) or bh < max(24, int(h * 0.025)):
            continue
        if area > (w * h) * 0.45:
            continue
        aspect = max(bw / max(1.0, float(bh)), bh / max(1.0, float(bw)))
        if aspect > 9.5:
            continue

        crop = page_bgr[y : y + bh, x : x + bw].copy()
        c_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if float((c_gray < 220).mean()) < 0.03:
            continue

        c_hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        sat_ratio = float((c_hsv[:, :, 1] > 55).mean())
        if y < h * 0.28 and bw < w * 0.30 and bh < h * 0.25:
            kind = "logo"
        elif sat_ratio > 0.14 and abs(bw - bh) < max(bw, bh) * 0.45:
            kind = "stamp"
        elif y > h * 0.55 and bw > bh * 1.1:
            kind = "signature"
        else:
            kind = "photo"

        fig_bbox = [x, y, bw, bh]
        for idx, tb in enumerate(text_line_bboxes):
            if idx not in masked_lines and _bbox_overlap_ratio(tb, fig_bbox) >= 0.45:
                absorbed_lines.add(idx)

        raw_b64 = encode_png_b64(crop)
        processed_b64 = encode_png_b64(remove_background_with_strength(crop, strength=bg_remove_strength))
        figures.append(
            FigureBlock(
                bbox_px=fig_bbox,
                x_pt=round(x * scale.pt_per_px_x, 2),
                y_pt=round(y * scale.pt_per_px_y, 2),
                w_pt=round(bw * scale.pt_per_px_x, 2),
                h_pt=round(bh * scale.pt_per_px_y, 2),
                kind=kind,
                image_png_b64=processed_b64,
                raw_image_png_b64=raw_b64,
                bg_remove_strength=int(bg_remove_strength),
            )
        )

    return figures, absorbed_lines
