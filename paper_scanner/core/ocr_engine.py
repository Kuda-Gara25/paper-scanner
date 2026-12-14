"""Hybrid Offline OCR Engine (RapidOCR ONNX + TrOCR ONNX) with Layout Analysis & Adaptive Memory."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from paper_scanner.core.adaptive_memory import AdaptiveMemoryStore
from paper_scanner.core.layout_model import StructuredPage
from paper_scanner.core.structure_builder import build_structured_page
from paper_scanner.core.trocr_onnx import TrOCROnnxEngine


@dataclass
class CharBox:
    char: str
    bbox: list[int]  # [x, y, w, h]
    confidence: float
    raw_char: str = ""
    adapted_by_memory: bool = False
    memory_id: int = -1
    memory_reason: str = ""
    line_idx: int = 0
    word_idx: int = 0
    char_idx: int = 0


@dataclass
class WordBox:
    text: str
    bbox: list[int]  # [x, y, w, h]
    confidence: float
    raw_text: str = ""
    adapted_by_memory: bool = False
    memory_id: int = -1
    memory_reason: str = ""
    chars: list[CharBox] = field(default_factory=list)
    line_idx: int = 0
    word_idx: int = 0
    text_start: int = 0  # offset inside full_text for Sync Highlight
    text_end: int = 0


@dataclass
class LineBox:
    text: str
    bbox: list[int]  # [x, y, w, h]
    polygon: list[list[int]]
    confidence: float
    engine_used: str = "rapidocr"
    words: list[WordBox] = field(default_factory=list)
    column_idx: int = 0


@dataclass
class MemoryDiffItem:
    word_idx_global: int
    original_text: str
    adapted_text: str
    memory_id: int
    reason: str
    bbox: list[int]
    text_start: int = 0
    text_end: int = 0
    undone: bool = False


@dataclass
class TableBlock:
    rows: list[list[str]]
    bbox: list[int]


@dataclass
class OCRResult:
    full_text: str = ""
    lines: list[LineBox] = field(default_factory=list)
    words: list[WordBox] = field(default_factory=list)
    chars: list[CharBox] = field(default_factory=list)
    memory_diffs: list[MemoryDiffItem] = field(default_factory=list)
    tables: list[TableBlock] = field(default_factory=list)
    elapsed_ms: float = 0.0
    engine_summary: str = ""
    logs: list[str] = field(default_factory=list)
    low_conf_count: int = 0
    enqueued_review_count: int = 0
    structured_page: Optional[StructuredPage] = None


def clean_ocr_text(text: str) -> str:
    """Smart 1-click post-processing: join hyphenated words, merge broken lines, trim artifacts."""
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove isolated page numbers like "- 12 -" or standalone single-line digits at top/bottom
    lines = [ln.rstrip() for ln in s.split("\n")]
    cleaned_lines: list[str] = []
    for ln in lines:
        stripped = ln.strip()
        if re.fullmatch(r"[-–—]?\s*\d{1,4}\s*[-–—]?", stripped):
            continue
        cleaned_lines.append(ln)
    s = "\n".join(cleaned_lines)
    # Join words hyphenated across line breaks
    s = re.sub(r"([A-Za-zÀ-ÿ])-\n([A-Za-zÀ-ÿ])", r"\1\2", s)
    # Merge single line breaks inside paragraphs (keep double line breaks as paragraph breaks)
    s = re.sub(r"(?<![.!?:;\n])\n(?=[a-zà-ÿ0-9])", " ", s)
    # Collapse repeated horizontal spaces
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _clamp_crop(img: np.ndarray, bbox: list[int], pad: int = 0) -> np.ndarray:
    h, w = img.shape[:2]
    x, y, bw, bh = bbox
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + bw + pad)
    y2 = min(h, y + bh + pad)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((8, 8, 3), dtype=np.uint8)
    return img[y1:y2, x1:x2].copy()


def _detect_handwriting_lines_fallback(bgr: np.ndarray) -> list[list[int]]:
    """Fallback horizontal-projection line detector for cursive handwriting when RapidOCR finds 0 boxes."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape[:2]
    inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11)
    # Remove tiny dust
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    inv = cv2.morphologyEx(inv, cv2.MORPH_OPEN, kernel)
    row_proj = inv.sum(axis=1)
    thresh = max(255 * 3, float(row_proj.max()) * 0.04) if row_proj.max() > 0 else 1e9

    boxes: list[list[int]] = []
    in_line = False
    y0 = 0
    for y in range(h):
        if row_proj[y] >= thresh and not in_line:
            in_line = True
            y0 = y
        elif row_proj[y] < thresh and in_line:
            in_line = False
            if y - y0 >= max(10, int(h * 0.015)):
                strip = inv[y0:y, :]
                xs = np.where(strip.sum(axis=0) > 0)[0]
                if len(xs) > 4:
                    x1 = max(0, int(xs.min()) - 6)
                    x2 = min(w, int(xs.max()) + 6)
                    boxes.append([x1, max(0, y0 - 4), x2 - x1, min(h - max(0, y0 - 4), (y - y0) + 8)])
    if in_line and h - y0 >= 10:
        strip = inv[y0:h, :]
        xs = np.where(strip.sum(axis=0) > 0)[0]
        if len(xs) > 4:
            x1 = max(0, int(xs.min()) - 6)
            x2 = min(w, int(xs.max()) + 6)
            boxes.append([x1, max(0, y0 - 4), x2 - x1, min(h - max(0, y0 - 4), (h - y0) + 4)])
    return boxes


def _subdivide_line_to_words_and_chars(
    bgr: np.ndarray,
    line_text: str,
    line_bbox: list[int],
    line_conf: float,
    line_idx: int,
) -> list[WordBox]:
    """Split a line box into word boxes and character boxes aligned with ink density."""
    lx, ly, lw, lh = line_bbox
    tokens = [m for m in re.finditer(r"\S+", line_text)]
    if not tokens:
        return []
    total_len = max(1, len(line_text))
    words: list[WordBox] = []

    for w_idx, match in enumerate(tokens):
        w_text = match.group(0)
        s_pos, e_pos = match.start(), match.end()
        wx = lx + int(round(lw * (s_pos / total_len)))
        wx2 = lx + int(round(lw * (e_pos / total_len)))
        ww = max(6, wx2 - wx)
        wbbox = [wx, ly, ww, max(8, lh)]

        # Refine character boundaries inside word using vertical ink projection valleys
        n_chars = len(w_text)
        char_boxes: list[CharBox] = []
        if n_chars == 1:
            char_boxes.append(
                CharBox(
                    char=w_text,
                    raw_char=w_text,
                    bbox=wbbox.copy(),
                    confidence=line_conf,
                    line_idx=line_idx,
                    word_idx=w_idx,
                    char_idx=0,
                )
            )
        else:
            w_crop = _clamp_crop(bgr, wbbox)
            gray = cv2.cvtColor(w_crop, cv2.COLOR_BGR2GRAY) if w_crop.ndim == 3 else w_crop
            inv = 255 - gray
            col_proj = inv.mean(axis=0) if inv.size > 0 else np.ones((ww,), dtype=np.float32)

            cuts = [0]
            for ci in range(1, n_chars):
                est = int(round(ww * (ci / n_chars)))
                search_r = max(1, int(round(ww / (n_chars * 3.0))))
                lo = max(cuts[-1] + 1, est - search_r)
                hi = min(ww - (n_chars - ci), est + search_r)
                if hi > lo and len(col_proj) >= hi:
                    best_cut = lo + int(np.argmin(col_proj[lo:hi]))
                else:
                    best_cut = max(cuts[-1] + 1, min(ww - 1, est))
                cuts.append(best_cut)
            cuts.append(ww)

            for ci, ch in enumerate(w_text):
                cx1 = wx + cuts[ci]
                cx2 = wx + cuts[ci + 1]
                cw = max(3, cx2 - cx1)
                char_boxes.append(
                    CharBox(
                        char=ch,
                        raw_char=ch,
                        bbox=[cx1, ly, cw, max(8, lh)],
                        confidence=line_conf,
                        line_idx=line_idx,
                        word_idx=w_idx,
                        char_idx=ci,
                    )
                )

        words.append(
            WordBox(
                text=w_text,
                raw_text=w_text,
                bbox=wbbox,
                confidence=line_conf,
                chars=char_boxes,
                line_idx=line_idx,
                word_idx=w_idx,
            )
        )
    return words


def _sort_lines_with_layout(lines: list[LineBox], page_w: int) -> tuple[list[LineBox], list[TableBlock]]:
    """Detect 2-column layouts and simple tables, returning reading-ordered lines & TableBlocks."""
    if not lines:
        return [], []

    # Detect multi-column split (clear vertical gutter around middle of page)
    mid = page_w * 0.5
    left_lines = [ln for ln in lines if (ln.bbox[0] + ln.bbox[2]) < mid * 1.04 and ln.bbox[2] < page_w * 0.48]
    right_lines = [ln for ln in lines if ln.bbox[0] > mid * 0.96 and ln.bbox[2] < page_w * 0.48]
    crossing = [ln for ln in lines if ln.bbox[0] < mid * 0.92 and (ln.bbox[0] + ln.bbox[2]) > mid * 1.08]

    is_two_col = len(left_lines) >= 4 and len(right_lines) >= 4 and len(crossing) <= max(2, len(lines) // 6)

    if is_two_col:
        headers = sorted([ln for ln in crossing if ln.bbox[1] < min(l.bbox[1] for l in left_lines)], key=lambda l: l.bbox[1])
        rest_cross = [ln for ln in crossing if ln not in headers]
        for ln in left_lines:
            ln.column_idx = 0
        for ln in right_lines:
            ln.column_idx = 1
        ordered = (
            headers
            + sorted(left_lines, key=lambda l: (l.bbox[1], l.bbox[0]))
            + sorted(right_lines, key=lambda l: (l.bbox[1], l.bbox[0]))
            + sorted(rest_cross, key=lambda l: (l.bbox[1], l.bbox[0]))
        )
        return ordered, []

    # Group lines by Y proximity to detect simple tables (rows having >= 2 horizontally separated cells)
    sorted_y = sorted(lines, key=lambda l: (l.bbox[1], l.bbox[0]))
    row_groups: list[list[LineBox]] = []
    for ln in sorted_y:
        cy = ln.bbox[1] + ln.bbox[3] * 0.5
        placed = False
        for grp in row_groups:
            ref = grp[0]
            ref_cy = ref.bbox[1] + ref.bbox[3] * 0.5
            tol = max(12.0, min(ref.bbox[3], ln.bbox[3]) * 0.65)
            if abs(cy - ref_cy) <= tol:
                grp.append(ln)
                placed = True
                break
        if not placed:
            row_groups.append([ln])

    for grp in row_groups:
        grp.sort(key=lambda l: l.bbox[0])

    tables: list[TableBlock] = []
    cur_tbl_rows: list[list[LineBox]] = []
    for grp in row_groups:
        if len(grp) >= 2:
            cur_tbl_rows.append(grp)
        else:
            if len(cur_tbl_rows) >= 2:
                tables.append(_build_table_block(cur_tbl_rows))
            cur_tbl_rows = []
    if len(cur_tbl_rows) >= 2:
        tables.append(_build_table_block(cur_tbl_rows))

    ordered = [ln for grp in row_groups for ln in grp]
    return ordered, tables


def _build_table_block(row_groups: list[list[LineBox]]) -> TableBlock:
    xs = [ln.bbox[0] for grp in row_groups for ln in grp]
    ys = [ln.bbox[1] for grp in row_groups for ln in grp]
    x2s = [ln.bbox[0] + ln.bbox[2] for grp in row_groups for ln in grp]
    y2s = [ln.bbox[1] + ln.bbox[3] for grp in row_groups for ln in grp]
    max_cols = max(len(g) for g in row_groups)
    rows_text = [[ln.text for ln in grp] + [""] * (max_cols - len(grp)) for grp in row_groups]
    return TableBlock(
        rows=rows_text,
        bbox=[min(xs), min(ys), max(x2s) - min(xs), max(y2s) - min(ys)],
    )


class HybridOCREngine:
    """Combines RapidOCR ONNX (printed & detection), TrOCR ONNX (handwriting), and Adaptive Memory."""

    def __init__(
        self,
        memory_store: Optional[AdaptiveMemoryStore] = None,
        custom_det_model: str = "",
        custom_rec_model: str = "",
        custom_cls_model: str = "",
        custom_trocr_dir: str = "",
    ) -> None:
        self.memory = memory_store
        self.custom_det_model = custom_det_model
        self.custom_rec_model = custom_rec_model
        self.custom_cls_model = custom_cls_model
        self.custom_trocr_dir = custom_trocr_dir
        self._rapid: Optional[RapidOCR] = None
        self._trocr: Optional[TrOCROnnxEngine] = None

    def reload_models(
        self,
        det_model: str = "",
        rec_model: str = "",
        cls_model: str = "",
        trocr_dir: str = "",
    ) -> None:
        """Hot-swap custom ONNX models at runtime."""
        self.custom_det_model = det_model
        self.custom_rec_model = rec_model
        self.custom_cls_model = cls_model
        self.custom_trocr_dir = trocr_dir
        self._rapid = None
        self._trocr = None

    def _get_rapid(self) -> RapidOCR:
        if self._rapid is None:
            kwargs: dict[str, Any] = {}
            if self.custom_det_model and Path(self.custom_det_model).exists():
                kwargs["det_model_path"] = self.custom_det_model
            if self.custom_rec_model and Path(self.custom_rec_model).exists():
                kwargs["rec_model_path"] = self.custom_rec_model
            if self.custom_cls_model and Path(self.custom_cls_model).exists():
                kwargs["cls_model_path"] = self.custom_cls_model
            self._rapid = RapidOCR(**kwargs)
        return self._rapid

    def _get_trocr(self) -> TrOCROnnxEngine:
        if self._trocr is None:
            self._trocr = TrOCROnnxEngine(self.custom_trocr_dir or None)
        return self._trocr

    def scan_image(
        self,
        bgr: np.ndarray,
        mode: str = "hybrid",  # "printed" | "handwriting" | "hybrid"
        use_adaptive_memory: bool = True,
        profile: str = "Default",
        capture_threshold: float = 0.72,
        enqueue_low_conf: bool = True,
        doc_name: str = "Untitled",
        page_idx: int = 0,
        paper_spec: str = "Auto",
        orientation: str = "auto",
        custom_mm: Optional[tuple[float, float]] = None,
        bg_remove_strength: int = 60,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> OCRResult:
        def _emit(pct: int, msg: str) -> None:
            if progress_cb is not None:
                try:
                    progress_cb(int(np.clip(pct, 0, 100)), msg)
                except Exception:
                    pass

        t0 = time.perf_counter()
        logs: list[str] = []
        h, w = bgr.shape[:2]
        _emit(5, "Calibrating paper scale & preparing OCR...")
        logs.append(f"[Start] Image {w}x{h} | Mode={mode} | Paper={paper_spec} | Profile={profile} | AdaptiveMemory={use_adaptive_memory}")

        rapid = self._get_rapid()
        trocr = self._get_trocr()
        trocr_ready = trocr.is_available()
        logs.append(f"[Models] RapidOCR ready | TrOCR ONNX available={trocr_ready}")

        _emit(15, "Detecting lines & printed text (RapidOCR)...")
        t_det = time.perf_counter()
        raw_res, _ = rapid(bgr)
        logs.append(f"[RapidOCR] Inference {(time.perf_counter() - t_det) * 1000:.1f} ms | Detected={len(raw_res) if raw_res else 0} lines")
        _emit(34, f"Detected {len(raw_res) if raw_res else 0} text lines...")

        lines: list[LineBox] = []
        trocr_used_count = 0

        if raw_res:
            total_raw = max(1, len(raw_res))
            for idx_raw, item in enumerate(raw_res):
                poly_raw, text, conf_raw = item[0], str(item[1]), float(item[2])
                poly = [[int(round(p[0])), int(round(p[1]))] for p in poly_raw]
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                bbox = [max(0, min(xs)), max(0, min(ys)), max(4, max(xs) - min(xs)), max(4, max(ys) - min(ys))]
                engine_used = "rapidocr"

                # Use TrOCR ONNX for handwriting mode or uncertain hybrid lines
                if trocr_ready and (mode == "handwriting" or (mode == "hybrid" and conf_raw < 0.78)):
                    pct_now = 35 + int(28.0 * (idx_raw + 1) / total_raw)
                    _emit(pct_now, f"Handwriting TrOCR line {idx_raw + 1}/{total_raw}...")
                    crop = _clamp_crop(bgr, bbox, pad=4)
                    htext, hconf = trocr.recognize_line(crop)
                    if htext and (mode == "handwriting" or hconf > conf_raw + 0.03 or not text.strip()):
                        text = htext
                        conf_raw = max(hconf, 0.35)
                        engine_used = "trocr-onnx"
                        trocr_used_count += 1

                if text.strip():
                    lines.append(
                        LineBox(
                            text=text.strip(),
                            bbox=bbox,
                            polygon=poly,
                            confidence=float(np.clip(conf_raw, 0.0, 1.0)),
                            engine_used=engine_used,
                        )
                    )
        elif trocr_ready and mode in ("handwriting", "hybrid"):
            fb_boxes = _detect_handwriting_lines_fallback(bgr)
            logs.append(f"[Handwriting Fallback] Segmented {len(fb_boxes)} line strips for TrOCR ONNX")
            total_fb = max(1, len(fb_boxes))
            for idx_fb, bbox in enumerate(fb_boxes):
                _emit(35 + int(28.0 * (idx_fb + 1) / total_fb), f"Handwriting TrOCR strip {idx_fb + 1}/{total_fb}...")
                crop = _clamp_crop(bgr, bbox, pad=4)
                htext, hconf = trocr.recognize_line(crop)
                if htext:
                    x, y, bw, bh = bbox
                    lines.append(
                        LineBox(
                            text=htext,
                            bbox=bbox,
                            polygon=[[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]],
                            confidence=hconf,
                            engine_used="trocr-onnx",
                        )
                    )
                    trocr_used_count += 1

        _emit(66, "Matching Adaptive Memory & character boxes...")

        # Layout analysis (multi-column reading order + table detection)
        ordered_lines, tables = _sort_lines_with_layout(lines, w)
        if tables:
            logs.append(f"[Layout] Detected {len(tables)} table block(s)")

        all_words: list[WordBox] = []
        all_chars: list[CharBox] = []
        memory_diffs: list[MemoryDiffItem] = []
        low_conf_count = 0
        enqueued_count = 0

        for l_idx, ln in enumerate(ordered_lines):
            ln.words = _subdivide_line_to_words_and_chars(bgr, ln.text, ln.bbox, ln.confidence, l_idx)
            new_word_texts: list[str] = []

            for wb in ln.words:
                orig_word = wb.text
                word_adapted = False
                word_mem_id = -1
                word_reason = ""

                # 1. Word-level adaptive memory check
                if use_adaptive_memory and self.memory is not None:
                    w_rule = self.memory.match_word_rule(wb.text, profile=profile)
                    if w_rule and w_rule[0] != wb.text:
                        wb.text = w_rule[0]
                        wb.adapted_by_memory = True
                        wb.memory_id = w_rule[1]
                        wb.memory_reason = "word_rule"
                        word_adapted = True
                        word_mem_id = w_rule[1]
                        word_reason = "word_rule"

                    # 2. Word-level visual glyph match (e.g. taught handwritten word or High-Confidence Misread)
                    if not word_adapted:
                        w_patch = _clamp_crop(bgr, wb.bbox, pad=2)
                        wm = self.memory.match_glyph(
                            w_patch,
                            wb.text,
                            wb.confidence,
                            profile=profile,
                            low_conf_threshold=capture_threshold,
                        )
                        if wm.matched:
                            if wm.is_noise:
                                wb.text = ""
                            else:
                                wb.text = wm.correct_text
                            wb.adapted_by_memory = True
                            wb.memory_id = wm.memory_id
                            wb.memory_reason = wm.reason
                            word_adapted = True
                            word_mem_id = wm.memory_id
                            word_reason = wm.reason

                # 3. Character-level visual adaptive memory check + low-confidence capture
                if not word_adapted and wb.chars:
                    rebuilt_chars: list[str] = []
                    any_char_adapted = False
                    for ch in wb.chars:
                        c_patch = _clamp_crop(bgr, ch.bbox, pad=2)
                        if use_adaptive_memory and self.memory is not None:
                            cm = self.memory.match_glyph(
                                c_patch,
                                ch.char,
                                ch.confidence,
                                profile=profile,
                                low_conf_threshold=capture_threshold,
                            )
                            if cm.matched:
                                ch.char = "" if cm.is_noise else cm.correct_text
                                ch.adapted_by_memory = True
                                ch.memory_id = cm.memory_id
                                ch.memory_reason = cm.reason
                                any_char_adapted = True
                                word_mem_id = cm.memory_id
                                word_reason = cm.reason
                        rebuilt_chars.append(ch.char)
                    if any_char_adapted:
                        wb.text = "".join(rebuilt_chars)
                        wb.adapted_by_memory = True
                        wb.memory_id = word_mem_id
                        wb.memory_reason = word_reason
                        word_adapted = True

                # Count & auto-capture low-confidence items for Author Mode review queue
                if wb.confidence < capture_threshold and not word_adapted:
                    low_conf_count += 1
                    if enqueue_low_conf and self.memory is not None and enqueued_count < 40:
                        w_patch = _clamp_crop(bgr, wb.bbox, pad=3)
                        ctx_patch = _clamp_crop(bgr, ln.bbox, pad=4)
                        self.memory.enqueue_review(
                            patch_bgr=w_patch,
                            ocr_guess=wb.text,
                            ocr_confidence=wb.confidence,
                            bbox=wb.bbox,
                            doc_name=doc_name,
                            page_idx=page_idx,
                            context_bgr=ctx_patch,
                            context_text=ln.text,
                            is_manual=False,
                        )
                        enqueued_count += 1

                if word_adapted and wb.text != orig_word:
                    memory_diffs.append(
                        MemoryDiffItem(
                            word_idx_global=len(all_words),
                            original_text=orig_word,
                            adapted_text=wb.text,
                            memory_id=word_mem_id,
                            reason=word_reason,
                            bbox=wb.bbox.copy(),
                        )
                    )

                if wb.text:
                    new_word_texts.append(wb.text)
                all_words.append(wb)
                all_chars.extend(wb.chars)

            ln.text = " ".join(new_word_texts)

        # Build full_text with exact character offsets per word (for Sync Highlight & Memory Diff!)
        parts: list[str] = []
        cursor = 0
        for l_idx, ln in enumerate(ordered_lines):
            if l_idx > 0:
                parts.append("\n")
                cursor += 1
            first_in_line = True
            for wb in ln.words:
                if not wb.text:
                    wb.text_start = cursor
                    wb.text_end = cursor
                    continue
                if not first_in_line:
                    parts.append(" ")
                    cursor += 1
                wb.text_start = cursor
                parts.append(wb.text)
                cursor += len(wb.text)
                wb.text_end = cursor
                first_in_line = False

        full_text = "".join(parts)

        # Sync offsets onto memory_diffs
        for diff in memory_diffs:
            if 0 <= diff.word_idx_global < len(all_words):
                wb = all_words[diff.word_idx_global]
                diff.text_start = wb.text_start
                diff.text_end = wb.text_end

        # Build full StructuredPage (.psdoc Document Model: paragraphs, font attrs, tables, rules, figures)
        def _cell_ocr(cell_bgr: np.ndarray) -> tuple[str, float]:
            c_res, _ = rapid(cell_bgr)
            if c_res:
                c_txt = " ".join(str(x[1]).strip() for x in c_res if str(x[1]).strip())
                c_conf = float(np.mean([float(x[2]) for x in c_res]))
                if trocr_ready and (mode == "handwriting" or (mode == "hybrid" and c_conf < 0.72)):
                    ht, hc = trocr.recognize_line(cell_bgr)
                    if ht and (mode == "handwriting" or hc > c_conf + 0.04):
                        return ht, hc
                return c_txt, c_conf
            if trocr_ready and mode in ("handwriting", "hybrid"):
                return trocr.recognize_line(cell_bgr)
            return "", 0.0

        _emit(82, "Reconstructing document structure, fonts & tables...")
        structured_page = build_structured_page(
            bgr,
            ordered_lines,
            page_idx=page_idx,
            cell_ocr_fn=_cell_ocr,
            paper_spec=paper_spec,
            orientation=orientation,
            custom_mm=custom_mm,
            bg_remove_strength=bg_remove_strength,
        )
        p_cnt = sum(1 for b in structured_page.blocks if b.block_type == "paragraph")
        t_cnt = sum(1 for b in structured_page.blocks if b.block_type == "table")
        r_cnt = sum(1 for b in structured_page.blocks if b.block_type == "rule")
        f_cnt = sum(1 for b in structured_page.blocks if b.block_type == "figure")
        logs.append(
            f"[Structure] Paper={structured_page.paper_size} ({structured_page.width_mm:.0f}x{structured_page.height_mm:.0f}mm, {structured_page.dpi:.0f} DPI) | "
            f"Paragraphs={p_cnt} | Tables={t_cnt} | Rules={r_cnt} | Figures={f_cnt}"
        )
        _emit(100, "Scan complete")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        summary = f"RapidOCR ({len(ordered_lines) - trocr_used_count}) + TrOCR ({trocr_used_count})" if trocr_used_count else f"RapidOCR ({len(ordered_lines)} lines)"
        logs.append(
            f"[Done] {elapsed_ms:.1f} ms | Lines={len(ordered_lines)} | Words={len(all_words)} | Chars={len(all_chars)} | MemoryDiffs={len(memory_diffs)} | LowConf={low_conf_count}"
        )

        return OCRResult(
            full_text=full_text,
            lines=ordered_lines,
            words=all_words,
            chars=all_chars,
            memory_diffs=memory_diffs,
            tables=tables,
            elapsed_ms=elapsed_ms,
            engine_summary=summary,
            logs=logs,
            low_conf_count=low_conf_count,
            enqueued_review_count=enqueued_count,
            structured_page=structured_page,
        )
