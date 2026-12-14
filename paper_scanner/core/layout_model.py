"""Structured Document Model (.psdoc) capturing full Word/PDF layout attributes in physical points (pt)."""

from __future__ import annotations

import base64
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np


def encode_png_b64(img_bgra_or_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgra_or_bgr)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_png_b64(b64_str: str) -> Optional[np.ndarray]:
    if not b64_str:
        return None
    raw = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)


@dataclass
class TextRun:
    text: str
    bbox_px: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    x_pt: float = 0.0
    y_pt: float = 0.0
    w_pt: float = 0.0
    h_pt: float = 0.0
    font_family: str = "Times New Roman"
    font_size_pt: float = 11.0
    bold: bool = False
    italic: bool = False
    underline: bool = False
    strikethrough: bool = False
    color_hex: str = "#000000"
    is_handwritten: bool = False
    font_match_score: float = 0.85
    confidence: float = 1.0
    tab_before: bool = False


@dataclass
class DocLine:
    runs: list[TextRun] = field(default_factory=list)
    bbox_px: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    x_pt: float = 0.0
    y_pt: float = 0.0
    w_pt: float = 0.0
    h_pt: float = 0.0
    baseline_pt: float = 0.0
    line_spacing_pt: float = 0.0
    tab_stops_pt: list[float] = field(default_factory=list)

    @property
    def text(self) -> str:
        parts: list[str] = []
        for idx, r in enumerate(self.runs):
            if idx > 0 and r.tab_before:
                parts.append("\t")
            elif idx > 0:
                parts.append(" ")
            parts.append(r.text)
        return "".join(parts)


@dataclass
class ParagraphBlock:
    block_type: str = "paragraph"
    bbox_px: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    x_pt: float = 0.0
    y_pt: float = 0.0
    w_pt: float = 0.0
    h_pt: float = 0.0
    lines: list[DocLine] = field(default_factory=list)
    alignment: str = "left"  # "left" | "center" | "right" | "justify"
    left_indent_pt: float = 0.0
    first_line_indent_pt: float = 0.0
    space_before_pt: float = 0.0
    space_after_pt: float = 4.0
    line_spacing_mult: float = 1.15
    list_marker: str = ""
    list_level: int = 0
    is_header: bool = False
    is_footer: bool = False
    use_abs_frame: bool = False

    @property
    def text(self) -> str:
        return "\n".join(ln.text for ln in self.lines)


@dataclass
class RuleBlock:
    block_type: str = "rule"
    bbox_px: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    x1_pt: float = 0.0
    y1_pt: float = 0.0
    x2_pt: float = 0.0
    y2_pt: float = 0.0
    thickness_pt: float = 1.0
    style: str = "single"  # "single" | "double" | "dashed"
    color_hex: str = "#000000"

    @property
    def y_pt(self) -> float:
        return min(self.y1_pt, self.y2_pt)


@dataclass
class StructuredTableCell:
    row: int
    col: int
    rowspan: int = 1
    colspan: int = 1
    bbox_px: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    x_pt: float = 0.0
    y_pt: float = 0.0
    w_pt: float = 0.0
    h_pt: float = 0.0
    text: str = ""
    runs: list[TextRun] = field(default_factory=list)
    alignment: str = "left"
    bg_color_hex: str = ""
    borders: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {
            "top": {"width_pt": 0.75, "color": "#000000", "style": "single"},
            "bottom": {"width_pt": 0.75, "color": "#000000", "style": "single"},
            "left": {"width_pt": 0.75, "color": "#000000", "style": "single"},
            "right": {"width_pt": 0.75, "color": "#000000", "style": "single"},
        }
    )
    is_signature_image: bool = False
    image_png_b64: str = ""
    raw_image_png_b64: str = ""
    bg_remove_strength: int = 60
    needs_review: bool = False


@dataclass
class StructuredTableBlock:
    block_type: str = "table"
    bbox_px: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    x_pt: float = 0.0
    y_pt: float = 0.0
    w_pt: float = 0.0
    h_pt: float = 0.0
    num_rows: int = 0
    num_cols: int = 0
    col_widths_pt: list[float] = field(default_factory=list)
    row_heights_pt: list[float] = field(default_factory=list)
    cells: list[StructuredTableCell] = field(default_factory=list)
    has_visible_borders: bool = True
    is_hand_drawn: bool = False
    header_row_detected: bool = False


@dataclass
class FigureBlock:
    block_type: str = "figure"
    bbox_px: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    x_pt: float = 0.0
    y_pt: float = 0.0
    w_pt: float = 0.0
    h_pt: float = 0.0
    kind: str = "logo"  # "logo" | "stamp" | "signature" | "photo"
    image_png_b64: str = ""
    raw_image_png_b64: str = ""
    bg_remove_strength: int = 60


@dataclass
class StructuredPage:
    page_idx: int = 0
    width_px: int = 0
    height_px: int = 0
    dpi: float = 150.0
    paper_size: str = "A4"  # "A4" | "F4" | "Letter" | "Legal" | "A5" | "B5" | "A3" | "Receipt" | "Custom"
    width_mm: float = 210.0
    height_mm: float = 297.0
    width_pt: float = 595.28
    height_pt: float = 841.89
    margin_top_pt: float = 56.7
    margin_bottom_pt: float = 56.7
    margin_left_pt: float = 56.7
    margin_right_pt: float = 56.7
    blocks: list[Any] = field(default_factory=list)
    raw_text: str = ""

    def px_to_pt_x(self, px: float) -> float:
        return (px / max(1.0, float(self.width_px))) * self.width_pt

    def px_to_pt_y(self, py: float) -> float:
        return (py / max(1.0, float(self.height_px))) * self.height_pt


@dataclass
class StructuredDocument:
    pages: list[StructuredPage] = field(default_factory=list)
    version: str = "1.1"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    def save_psdoc(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(), encoding="utf-8")
        return p

    @classmethod
    def from_json(cls, raw_json: str) -> "StructuredDocument":
        data = json.loads(raw_json)
        pages: list[StructuredPage] = []
        for pd in data.get("pages", []):
            blocks: list[Any] = []
            for bd in pd.get("blocks", []):
                bt = bd.get("block_type")
                if bt == "paragraph":
                    lines = []
                    for ld in bd.get("lines", []):
                        runs = [TextRun(**rd) for rd in ld.get("runs", [])]
                        ld_copy = dict(ld)
                        ld_copy["runs"] = runs
                        lines.append(DocLine(**ld_copy))
                    bd_copy = dict(bd)
                    bd_copy["lines"] = lines
                    blocks.append(ParagraphBlock(**bd_copy))
                elif bt == "rule":
                    blocks.append(RuleBlock(**bd))
                elif bt == "table":
                    cells = []
                    for cd in bd.get("cells", []):
                        runs = [TextRun(**rd) for rd in cd.get("runs", [])]
                        cd_copy = dict(cd)
                        cd_copy["runs"] = runs
                        cells.append(StructuredTableCell(**cd_copy))
                    bd_copy = dict(bd)
                    bd_copy["cells"] = cells
                    blocks.append(StructuredTableBlock(**bd_copy))
                elif bt == "figure":
                    blocks.append(FigureBlock(**bd))
            pd_copy = dict(pd)
            pd_copy["blocks"] = blocks
            pages.append(StructuredPage(**pd_copy))
        return cls(pages=pages, version=data.get("version", "1.1"))
