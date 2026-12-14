"""Fidelity Check: render reconstructed StructuredPage back to bitmap, generate overlay/side-by-side comparisons, and measure accuracy metrics."""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np
import pymupdf

from paper_scanner.core.exporters import _draw_vector_structured_page
from paper_scanner.core.layout_model import ParagraphBlock, StructuredPage, StructuredTableBlock


def render_structured_page_to_bgr(sp: StructuredPage, target_size: Optional[tuple[int, int]] = None) -> np.ndarray:
    """Render a reconstructed StructuredPage via vector PDF back to a BGR numpy image."""
    doc = pymupdf.open()
    try:
        _draw_vector_structured_page(doc, sp)
        page = doc[0]
        if target_size is not None:
            tw, th = target_size
            mat = pymupdf.Matrix(tw / max(1.0, sp.width_pt), th / max(1.0, sp.height_pt))
        else:
            zoom = sp.dpi / 72.0
            mat = pymupdf.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if target_size is not None and (bgr.shape[1] != target_size[0] or bgr.shape[0] != target_size[1]):
            bgr = cv2.resize(bgr, target_size, interpolation=cv2.INTER_AREA)
        return bgr
    finally:
        doc.close()


def make_overlay_comparison(orig_bgr: np.ndarray, recon_bgr: np.ndarray) -> np.ndarray:
    """Create a visual fidelity overlay: original ink in blue, reconstructed ink in red, matched overlap in dark purple."""
    h, w = orig_bgr.shape[:2]
    recon_r = cv2.resize(recon_bgr, (w, h), interpolation=cv2.INTER_AREA) if recon_bgr.shape[:2] != (h, w) else recon_bgr

    og = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    rg = cv2.cvtColor(recon_r, cv2.COLOR_BGR2GRAY)
    _, o_ink = cv2.threshold(og, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, r_ink = cv2.threshold(rg, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    out = np.full((h, w, 3), 255, dtype=np.uint8)
    # Original-only ink -> soft blue (BGR: 230, 120, 40)
    out[o_ink > 0] = (230, 125, 45)
    # Reconstructed-only ink -> soft red (BGR: 60, 70, 230)
    out[(r_ink > 0) & (o_ink == 0)] = (65, 75, 235)
    # Matched overlap -> deep crisp charcoal-violet (BGR: 75, 35, 75)
    out[(o_ink > 0) & (r_ink > 0)] = (65, 35, 75)
    return out


def make_side_by_side(orig_bgr: np.ndarray, recon_bgr: np.ndarray) -> np.ndarray:
    h, w = orig_bgr.shape[:2]
    recon_r = cv2.resize(recon_bgr, (w, h), interpolation=cv2.INTER_AREA) if recon_bgr.shape[:2] != (h, w) else recon_bgr
    sep = np.full((h, 6, 3), (210, 215, 224), dtype=np.uint8)
    return np.hstack([orig_bgr, sep, recon_r])


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def compute_fidelity_report(
    orig_bgr: np.ndarray,
    recon_page: StructuredPage,
    gt_page: Optional[StructuredPage] = None,
) -> dict[str, Any]:
    """Compute visual similarity score (0..100%) and optional ground-truth structural accuracy metrics."""
    h, w = orig_bgr.shape[:2]
    recon_bgr = render_structured_page_to_bgr(recon_page, target_size=(w, h))

    # Downscale to 320px width & blur slightly to measure ink layout overlap robustly (tolerant to 1-2px font differences)
    scale = min(1.0, 320.0 / max(1, w))
    sw, sh = max(16, int(w * scale)), max(16, int(h * scale))
    og = cv2.cvtColor(cv2.resize(orig_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    rg = cv2.cvtColor(cv2.resize(recon_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    o_inv = cv2.GaussianBlur((255 - og).astype(np.float32), (5, 5), 1.2)
    r_inv = cv2.GaussianBlur((255 - rg).astype(np.float32), (5, 5), 1.2)

    o_norm = float(np.linalg.norm(o_inv))
    r_norm = float(np.linalg.norm(r_inv))
    visual_sim = float(np.sum(o_inv * r_inv) / (o_norm * r_norm)) if (o_norm > 1e-5 and r_norm > 1e-5) else 0.0
    visual_score_pct = round(float(np.clip(visual_sim * 100.0, 0.0, 100.0)), 1)

    report: dict[str, Any] = {
        "visual_score_pct": visual_score_pct,
        "paper_size": recon_page.paper_size,
        "dpi": recon_page.dpi,
        "paragraphs": sum(1 for b in recon_page.blocks if isinstance(b, ParagraphBlock)),
        "tables": sum(1 for b in recon_page.blocks if isinstance(b, StructuredTableBlock)),
        "rules": sum(1 for b in recon_page.blocks if b.block_type == "rule"),
        "figures": sum(1 for b in recon_page.blocks if b.block_type == "figure"),
        "recon_bgr": recon_bgr,
    }

    if gt_page is not None:
        gt_paras = [b for b in gt_page.blocks if isinstance(b, ParagraphBlock)]
        rc_paras = [b for b in recon_page.blocks if isinstance(b, ParagraphBlock)]
        gt_txt = " ".join(p.text.split())
        rc_txt = " ".join(p.text.split())
        cer = _levenshtein(gt_txt, rc_txt) / max(1, len(gt_txt))

        # Match GT lines to closest reconstructed lines by vertical position
        gt_lines = [ln for p in gt_paras for ln in p.lines]
        rc_lines = [ln for p in rc_paras for ln in p.lines]
        y_errs_mm: list[float] = []
        size_errs_pt: list[float] = []
        for gl in gt_lines:
            if not rc_lines:
                continue
            best = min(rc_lines, key=lambda rl: abs(rl.y_pt - gl.y_pt))
            y_errs_mm.append(abs(best.y_pt - gl.y_pt) * 25.4 / 72.0)
            if gl.runs and best.runs:
                size_errs_pt.append(abs(best.runs[0].font_size_pt - gl.runs[0].font_size_pt))

        align_matches = 0
        for gp in gt_paras:
            if not rc_paras:
                continue
            best_p = min(rc_paras, key=lambda rp: abs(rp.y_pt - gp.y_pt))
            if best_p.alignment == gp.alignment:
                align_matches += 1

        gt_tbls = [b for b in gt_page.blocks if isinstance(b, StructuredTableBlock)]
        rc_tbls = [b for b in recon_page.blocks if isinstance(b, StructuredTableBlock)]
        tbl_f1 = 1.0 if (not gt_tbls and not rc_tbls) else 0.0
        if gt_tbls and rc_tbls:
            gt_t = gt_tbls[0]
            rc_t = rc_tbls[0]
            row_acc = 1.0 - abs(rc_t.num_rows - gt_t.num_rows) / max(1, gt_t.num_rows)
            col_acc = 1.0 - abs(rc_t.num_cols - gt_t.num_cols) / max(1, gt_t.num_cols)
            tbl_f1 = max(0.0, round((row_acc + col_acc) * 0.5, 3))

        report.update(
            {
                "cer": round(cer, 4),
                "mean_line_y_err_mm": round(float(np.mean(y_errs_mm)), 2) if y_errs_mm else 0.0,
                "mean_font_err_pt": round(float(np.mean(size_errs_pt)), 2) if size_errs_pt else 0.0,
                "alignment_acc": round(100.0 * align_matches / max(1, len(gt_paras)), 1),
                "table_grid_f1": tbl_f1,
            }
        )

    return report
