"""Comprehensive automated tests for Paper Scanner Core Engine, Hybrid OCR, Adaptive Memory, and Exporters."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf
from docx import Document

from paper_scanner.core.adaptive_memory import AdaptiveMemoryStore
from paper_scanner.core.exporters import export_tables_csv, export_to_pdf, export_to_txt, export_to_word
from paper_scanner.core.image_ops import (
    EnhancementParams,
    build_debug_stages,
    detect_document_corners,
    enhance_document,
    load_pdf_pages_bgr,
    warp_perspective_4pt,
)
from paper_scanner.core.ocr_engine import HybridOCREngine, LineBox, _sort_lines_with_layout, clean_ocr_text
from paper_scanner.core.storage import AutoSaveManager, HistoryStore


def _make_sample_paper(lines: list[str], w: int = 820, h: int = 440, add_shadow: bool = False) -> np.ndarray:
    img = np.full((h, w, 3), 242, dtype=np.uint8)
    if add_shadow:
        # Simulate uneven smartphone shadow across white paper
        grad = np.linspace(0.58, 1.0, w, dtype=np.float32)[None, :, None]
        img = np.clip(img.astype(np.float32) * grad, 0, 255).astype(np.uint8)
    y = 110
    for text in lines:
        cv2.putText(img, text, (45, y), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (22, 22, 22), 3, cv2.LINE_AA)
        y += 95
    return img


def test_perspective_auto_detect_and_warp():
    canvas = np.full((700, 900, 3), 35, dtype=np.uint8)
    paper = _make_sample_paper(["Paper Scanner", "CamScanner Crop"], w=560, h=400)
    canvas[150:550, 170:730] = paper
    corners = detect_document_corners(canvas)
    assert corners.shape == (4, 2)
    warped = warp_perspective_4pt(canvas, corners)
    assert 500 <= warped.shape[1] <= 600
    assert 350 <= warped.shape[0] <= 440


def test_white_paper_clarification_presets_and_sliders():
    shadowed = _make_sample_paper(["White Paper Test", "Clear Text 123"], add_shadow=True)
    left_before = float(shadowed[:, :150].mean())

    for preset in ("original", "white_paper", "magic_color", "grayscale", "bw"):
        p = EnhancementParams(preset=preset, brightness=5, contrast=10, sharpen=30, shadow_removal=25, white_point=20)
        out = enhance_document(shadowed, p)
        assert out.shape == shadowed.shape
        if preset in ("white_paper", "magic_color"):
            # Shadowed left region should become noticeably brighter white paper
            assert float(out[:, :150].mean()) > left_before + 30.0

    stages = build_debug_stages(shadowed, EnhancementParams(preset="white_paper"))
    assert set(stages.keys()) == {"Original", "Grayscale", "Deskew", "Denoise", "Binarized", "Final OCR Input"}


def test_hybrid_ocr_printed_and_handwriting_trocr_offline(tmp_path: Path):
    mem = AdaptiveMemoryStore(tmp_path / "mem")
    engine = HybridOCREngine(memory_store=mem)
    paper = _make_sample_paper(["Paper Scanner", "Offline OCR 2026"])

    res_printed = engine.scan_image(paper, mode="printed", use_adaptive_memory=False)
    assert "Paper" in res_printed.full_text
    assert "Scanner" in res_printed.full_text
    assert len(res_printed.words) >= 4
    assert len(res_printed.chars) >= 20

    res_hw = engine.scan_image(paper, mode="handwriting", use_adaptive_memory=False)
    assert "trocr-onnx" in res_hw.engine_summary.lower() or "trocr" in res_hw.engine_summary.lower()
    assert "Paper" in res_hw.full_text
    assert "2026" in res_hw.full_text


def test_progressive_adaptive_memory_high_conf_misread_and_backup(tmp_path: Path):
    mem = AdaptiveMemoryStore(tmp_path / "mem1")
    engine = HybridOCREngine(memory_store=mem)
    paper = _make_sample_paper(["Adaptive 0CR Test"])

    # Initial raw scan sees "0CR"
    res1 = engine.scan_image(paper, mode="printed", use_adaptive_memory=True, profile="My Handwriting")
    target_word = next((w for w in res1.words if "0CR" in w.text or "OCR" in w.text), res1.words[1])
    x, y, bw, bh = target_word.bbox
    patch = paper[y : y + bh, x : x + bw].copy()

    # Author right-clicks the word (even though OCR had high confidence!) and teaches "OCR"
    mem.teach_glyph(
        patch_bgr=patch,
        correct_text="OCR",
        ocr_guess=target_word.raw_text,
        ocr_confidence=0.95,
        profile="My Handwriting",
        level="word",
        source_doc="test_doc.png",
    )

    # Scan a slightly brightness-shifted future photo -> Adaptive Memory should auto-recognize "OCR"!
    future_paper = cv2.convertScaleAbs(paper, alpha=0.96, beta=6)
    res2 = engine.scan_image(future_paper, mode="printed", use_adaptive_memory=True, profile="My Handwriting")
    assert "OCR" in res2.full_text

    # Regression benchmark & fine-tune dataset export
    bench = mem.run_regression_benchmark(profile="All")
    assert bench["total"] >= 1
    assert bench["after_acc"] >= bench["before_acc"]

    ds_dir, ds_count = mem.export_finetune_dataset(tmp_path / "dataset")
    assert ds_count >= 1
    assert (ds_dir / "train_list.txt").exists()
    assert (ds_dir / "manifest.json").exists()

    # Backup (.ocrmem) & restore into fresh portable store
    bak = mem.export_backup(tmp_path / "backup.ocrmem")
    mem2 = AdaptiveMemoryStore(tmp_path / "mem2")
    imported = mem2.import_backup(bak)
    assert imported >= 1
    assert mem2.get_stats()["glyph_count"] >= 1


def test_smart_pdf_export_quality_and_max_size_cap(tmp_path: Path):
    mem = AdaptiveMemoryStore(tmp_path / "mem")
    engine = HybridOCREngine(memory_store=mem)
    paper = _make_sample_paper(["Searchable PDF Layer", "Paper Scanner Export"])
    res = engine.scan_image(paper, mode="printed", use_adaptive_memory=False)

    # High-entropy photo pages to stress-test PDF compression & target size cap
    rng = np.random.default_rng(42)
    heavy_page = rng.integers(0, 255, size=(1800, 1300, 3), dtype=np.uint8)
    heavy_page[100:540, 100:920] = paper

    max_info = export_to_pdf(tmp_path / "max.pdf", [heavy_page, heavy_page], [res, res], pdf_type="searchable", quality_preset="maximum")
    small_info = export_to_pdf(tmp_path / "small.pdf", [heavy_page, heavy_page], [res, res], pdf_type="searchable", quality_preset="small")
    assert small_info["bytes"] < max_info["bytes"]

    # Optional max size limit: <= 450 KB (stricter than 1 MB to prove iterative optimizer works!)
    cap_bytes = 450 * 1024
    cap_info = export_to_pdf(
        tmp_path / "capped.pdf",
        [heavy_page, heavy_page],
        [res, res],
        pdf_type="searchable",
        quality_preset="maximum",
        max_size_bytes=cap_bytes,
    )
    assert cap_info["within_target"] is True
    assert cap_info["bytes"] <= cap_bytes

    # Verify invisible searchable OCR text layer actually exists inside PDF!
    with pymupdf.open(str(tmp_path / "max.pdf")) as doc:
        assert len(doc) == 2
        extracted = doc[0].get_text("text")
        assert "Searchable" in extracted or "Paper" in extracted

    # Verify PDF round-trip loader works
    reloaded = load_pdf_pages_bgr(tmp_path / "small.pdf", dpi=100)
    assert len(reloaded) == 2


def test_word_txt_csv_exporters_and_layout(tmp_path: Path):
    paper = _make_sample_paper(["Hello Word Export"])
    # Synthesize a 2x2 table layout
    lines = [
        LineBox("Item", [20, 20, 100, 30], [[20, 20], [120, 20], [120, 50], [20, 50]], 0.99),
        LineBox("Price", [220, 20, 100, 30], [[220, 20], [320, 20], [320, 50], [220, 50]], 0.99),
        LineBox("Book", [20, 70, 100, 30], [[20, 70], [120, 70], [120, 100], [20, 100]], 0.99),
        LineBox("$10", [220, 70, 100, 30], [[220, 70], [320, 70], [320, 100], [220, 100]], 0.99),
    ]
    ordered, tables = _sort_lines_with_layout(lines, page_w=600)
    assert len(ordered) == 4
    assert len(tables) == 1
    assert tables[0].rows == [["Item", "Price"], ["Book", "$10"]]

    from paper_scanner.core.ocr_engine import OCRResult

    res = OCRResult("Item Price\nBook $10", ordered, [], [], [], tables, 5.0, "test", [])
    for mode in ("text", "images", "combined"):
        out_docx = tmp_path / f"out_{mode}.docx"
        info = export_to_word(out_docx, [paper], [res], mode=mode)
        assert info["bytes"] > 1000
        d = Document(str(out_docx))
        if mode in ("text", "combined"):
            assert len(d.tables) == 1
            assert d.tables[0].cell(0, 0).text == "Item"

    export_to_txt(tmp_path / "out.txt", "Hello")
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "Hello"
    export_tables_csv(tmp_path / "tbl.csv", tables)
    assert "Item,Price" in (tmp_path / "tbl.csv").read_text(encoding="utf-8-sig")

    # Smart post-processing text cleanup
    cleaned = clean_ocr_text("Pem-\nbelajaran\nberlanjut\n\n- 12 -\nParagraf   baru")
    assert "Pembelajaran berlanjut" in cleaned
    assert "- 12 -" not in cleaned
    assert "Paragraf baru" in cleaned


def test_history_and_autosave(tmp_path: Path):
    hist = HistoryStore(tmp_path / "hist")
    img = _make_sample_paper(["History Item"])
    eid = hist.add_entry("Receipt 1", "Total 50000", preview_bgr=img, page_count=1)
    entries = hist.list_entries(search="50000")
    assert len(entries) == 1 and entries[0].id == eid
    assert hist.resolve_preview(entries[0].preview_path) is not None

    auto = AutoSaveManager(tmp_path / "auto")
    auto.save_session("DraftDoc", "Unsaved draft text", [img])
    rec = auto.load_session()
    assert rec is not None
    assert rec["doc_name"] == "DraftDoc"
    assert rec["text"] == "Unsaved draft text"
    assert len(rec["pages_bgr"]) == 1


def test_import_backup_blocks_zip_slip(tmp_path: Path) -> None:
    import zipfile
    import pytest

    mem = AdaptiveMemoryStore(tmp_path / "mem_sec")
    bad_zip = tmp_path / "malicious.ocrmem"
    with zipfile.ZipFile(str(bad_zip), "w") as zf:
        zf.writestr("../../escaped.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe path|Path traversal"):
        mem.import_backup(bad_zip)
    assert not (tmp_path / "escaped.txt").exists()
