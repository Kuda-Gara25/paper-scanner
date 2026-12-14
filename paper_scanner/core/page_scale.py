"""Physical paper size catalog (Auto with A4 majority priority, A4, F4, Letter, Legal, A5, B5, A3, Receipt, Custom mm), DPI & scale mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

PT_PER_MM = 72.0 / 25.4  # 1 mm = 2.83464567 pt

# Standard portrait paper sizes in millimeters (width_mm, height_mm)
PAPER_SIZES_MM: dict[str, tuple[float, float]] = {
    "A4": (210.0, 297.0),
    "F4": (215.0, 330.0),         # Indonesian Folio / HVS F4
    "Letter": (215.9, 279.4),
    "Legal": (215.9, 355.6),
    "A5": (148.0, 210.0),
    "B5": (176.0, 250.0),
    "A3": (297.0, 420.0),
    "Receipt": (80.0, 200.0),     # Kuitansi / Thermal Receipt
}

PAPER_SIZES_PT: dict[str, tuple[float, float]] = {
    k: (round(w * PT_PER_MM, 2), round(h * PT_PER_MM, 2))
    for k, (w, h) in PAPER_SIZES_MM.items()
}

# Ordered choices for UI dropdowns (Auto at the very top per user specification)
PAPER_CHOICES: list[tuple[str, str]] = [
    ("Auto", "Auto (Smart Detect — Prefer A4)"),
    ("A4", "A4 (210 × 297 mm)"),
    ("F4", "F4 / Folio (215 × 330 mm)"),
    ("Letter", "Letter (215.9 × 279.4 mm)"),
    ("Legal", "Legal (215.9 × 355.6 mm)"),
    ("A5", "A5 (148 × 210 mm)"),
    ("B5", "B5 (176 × 250 mm)"),
    ("A3", "A3 (297 × 420 mm)"),
    ("Receipt", "Receipt / Kuitansi (80 × 200 mm)"),
    ("Custom", "Custom Size (mm)"),
]

STANDARD_WORD_FONT_PTS = [
    7.0, 8.0, 9.0, 10.0, 10.5, 11.0, 12.0, 13.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 28.0, 32.0, 36.0, 44.0
]


def snap_to_word_font_pt(raw_pt: float) -> float:
    """Snap a measured font size to the closest clean MS Word font size step."""
    clamped = max(6.5, min(48.0, float(raw_pt)))
    best = min(STANDARD_WORD_FONT_PTS, key=lambda s: abs(s - clamped))
    if abs(best - clamped) <= 0.75:
        return best
    return round(clamped * 2.0) / 2.0


@dataclass
class PageScale:
    paper_size: str
    width_mm: float
    height_mm: float
    width_pt: float
    height_pt: float
    width_px: int
    height_px: int
    dpi: float
    px_per_mm: float
    pt_per_px_x: float
    pt_per_px_y: float
    ref_12pt_px: int
    is_landscape: bool


def _auto_detect_paper_name(aspect_long_over_short: float) -> tuple[str, float]:
    """
    Weigh candidate paper ratios and strongly favor A4 (210x297, ratio 1.414) whenever
    detection is close, uncertain, or ambiguous (per user requirement).
    """
    a4_r = 297.0 / 210.0  # 1.4142
    # If within ±6.5% of A4 ratio, immediately choose A4
    if abs(aspect_long_over_short - a4_r) <= 0.09:
        return "A4", abs(aspect_long_over_short - a4_r)

    candidates = [
        ("A4", 297.0 / 210.0, 0.040),      # Strong A4 majority preference
        ("F4", 330.0 / 215.0, 0.008),      # 1.535
        ("Letter", 279.4 / 215.9, 0.005),  # 1.294
        ("Legal", 355.6 / 215.9, 0.0),     # 1.647
        ("Receipt", 200.0 / 80.0, 0.0),    # 2.500
    ]
    best_name = "A4"
    best_score = 999.0
    raw_diff_best = 999.0
    for name, std_r, bonus in candidates:
        raw_diff = abs(aspect_long_over_short - std_r)
        adj = raw_diff - bonus
        if adj < best_score:
            best_score = adj
            best_name = name
            raw_diff_best = raw_diff

    # If the aspect ratio is unusual/ambiguous, fall back to A4 as majority paper standard
    if raw_diff_best > 0.16 and best_name != "Receipt":
        return "A4", raw_diff_best
    return best_name, raw_diff_best


def resolve_page_scale(
    width_px: int,
    height_px: int,
    paper_spec: str = "Auto",
    orientation: str = "auto",  # "auto" | "portrait" | "landscape"
    custom_mm: Optional[tuple[float, float]] = None,
) -> PageScale:
    """
    Resolve physical page dimensions (mm & pt) and exact DPI/pt_per_px from user paper selection
    (or smart A4-prioritized Auto detection).
    """
    w = max(1, int(width_px))
    h = max(1, int(height_px))

    if orientation == "landscape":
        is_landscape = True
    elif orientation == "portrait":
        is_landscape = False
    else:
        is_landscape = w > h * 1.06

    ratio = (h / w) if not is_landscape else (w / h)
    spec = (paper_spec or "Auto").strip()

    if spec == "Custom" and custom_mm is not None:
        base_w_mm = max(30.0, float(custom_mm[0]))
        base_h_mm = max(30.0, float(custom_mm[1]))
        chosen_name = "Custom"
        if is_landscape and base_w_mm < base_h_mm:
            w_mm, h_mm = base_h_mm, base_w_mm
        elif (not is_landscape) and base_w_mm > base_h_mm:
            w_mm, h_mm = base_h_mm, base_w_mm
        else:
            w_mm, h_mm = base_w_mm, base_h_mm
    elif spec in PAPER_SIZES_MM:
        chosen_name = spec
        bw_mm, bh_mm = PAPER_SIZES_MM[spec]
        w_mm, h_mm = (bh_mm, bw_mm) if is_landscape else (bw_mm, bh_mm)
    else:
        chosen_name, raw_diff = _auto_detect_paper_name(ratio)
        bw_mm, bh_mm = PAPER_SIZES_MM[chosen_name]
        w_mm, h_mm = (bh_mm, bw_mm) if is_landscape else (bw_mm, bh_mm)
        if chosen_name == "Receipt":
            # Thermal receipt rolls have a fixed 80 mm width and variable length
            if is_landscape:
                h_mm = 80.0
                w_mm = max(80.0, 80.0 * ratio)
            else:
                w_mm = 80.0
                h_mm = max(80.0, 80.0 * ratio)
        elif raw_diff > 0.28:
            # Cropped partial snippet: anchor width to A4 (210mm) so font/object scale stays physically realistic
            w_mm = 297.0 if is_landscape else 210.0
            h_mm = max(40.0, w_mm * (h / w))
            chosen_name = "A4"

    width_pt = round(w_mm * PT_PER_MM, 2)
    height_pt = round(h_mm * PT_PER_MM, 2)
    px_per_mm = float(w) / max(1.0, w_mm)
    dpi = px_per_mm * 25.4
    pt_per_px_x = width_pt / float(w)
    pt_per_px_y = height_pt / float(h)
    ref_12pt_px = max(6, int(round(12.0 * 0.70 / max(1e-5, pt_per_px_y))))

    return PageScale(
        paper_size=chosen_name,
        width_mm=round(w_mm, 1),
        height_mm=round(h_mm, 1),
        width_pt=width_pt,
        height_pt=height_pt,
        width_px=w,
        height_px=h,
        dpi=round(dpi, 1),
        px_per_mm=round(px_per_mm, 2),
        pt_per_px_x=pt_per_px_x,
        pt_per_px_y=pt_per_px_y,
        ref_12pt_px=ref_12pt_px,
        is_landscape=is_landscape,
    )


def estimate_page_scale(
    width_px: int,
    height_px: int,
    paper_spec: str = "Auto",
    orientation: str = "auto",
    custom_mm: Optional[tuple[float, float]] = None,
) -> PageScale:
    """Backward-compatible wrapper around resolve_page_scale."""
    return resolve_page_scale(width_px, height_px, paper_spec=paper_spec, orientation=orientation, custom_mm=custom_mm)


def get_target_aspect_wh(
    raw_w: float,
    raw_h: float,
    paper_spec: str = "Auto",
    orientation: str = "auto",
    custom_mm: Optional[tuple[float, float]] = None,
) -> Optional[float]:
    """Return physical width/height ratio when an explicit standard/custom paper size is selected for perspective warp."""
    spec = (paper_spec or "Auto").strip()
    if spec == "Auto":
        return None
    scale = resolve_page_scale(
        max(1, int(round(raw_w))),
        max(1, int(round(raw_h))),
        paper_spec=spec,
        orientation=orientation,
        custom_mm=custom_mm,
    )
    return scale.width_mm / max(1.0, scale.height_mm)


def estimate_margins_pt(
    boxes_px: list[list[int]],
    scale: PageScale,
) -> tuple[float, float, float, float]:
    """Return (margin_top_pt, margin_bottom_pt, margin_left_pt, margin_right_pt) from outer content bounds."""
    if not boxes_px:
        return 56.7, 56.7, 56.7, 56.7
    min_x = min(b[0] for b in boxes_px)
    min_y = min(b[1] for b in boxes_px)
    max_x = max(b[0] + b[2] for b in boxes_px)
    max_y = max(b[1] + b[3] for b in boxes_px)

    m_left = max(18.0, min(144.0, min_x * scale.pt_per_px_x))
    m_right = max(18.0, min(144.0, (scale.width_px - max_x) * scale.pt_per_px_x))
    m_top = max(18.0, min(144.0, min_y * scale.pt_per_px_y))
    m_bottom = max(18.0, min(144.0, (scale.height_px - max_y) * scale.pt_per_px_y))
    return round(m_top, 1), round(m_bottom, 1), round(m_left, 1), round(m_right, 1)
