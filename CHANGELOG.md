# Changelog

All notable changes to **Paper Scanner** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0/).

## [1.0.0] — 2026-12-14

### Initial Foundation Release
- **100% Offline Hybrid OCR Engine:** Bundled RapidOCR (PP-OCRv4 ONNX) for printed text and TrOCR ONNX (CPU-only, zero PyTorch) for handwriting, plus Hybrid mode.
- **4-Point Perspective Straightening & Paper Scale Calibration:** Interactive corner editor with loupe magnifier, automatic paper detection (`Auto` preferring A4, plus `A4`, `F4/Folio`, `Letter`, `Legal`, `A5`, `B5`, `A3`, `Receipt`, `Custom mm`), live DPI & 12 pt scale preview for every imported image and PDF page.
- **Dual Scan Modes (`Scan OCR` & `Scan Picture`):**
  - `Scan OCR`: Structured document reconstruction with physical-scale font size, font family, bold/italic/underline/strikethrough/color, alignment (`left`/`center`/`right`/`justify`), indentation, line spacing, tab stops, letterhead rules, transparent graphics, and bordered/wobbly/borderless tables (`rowspan`/`colspan`).
  - `Scan Picture`: Pure high-resolution paper scan without OCR, featuring 5 real-time sliders (`Brightness`, `Sharpness`, `Contrast`, `Shadow Removal`, `White Point`) + Reset and PNG/JPG/PDF/Word export.
- **Lightweight Word-Style Ribbon (`Home` & `Layout`):** Built directly above the `Scan Result` / `Hasil Scan` editor with cursor-synced formatting controls.
- **6-Level Background Removal (`0%–100%`):** Right-click any non-OCR logo, stamp, or signature inside `Scan Result` / `Hasil Scan` to adjust transparency strength live.
- **Faithful Multi-Format Exporters:** Vector PDF, Searchable PDF, Image PDF (with optional file size cap), Structured Word `.docx` (1 source page stays 1 page), plain TXT, CSV, and PNG/JPG.
- **Unified Multi-Page Session History & Always-Fresh Startup:** Scrollable sidebar `History Files` with `New File`, `Open File`, `Rename File`, and `Delete File`, plus live bottom-left progress bar (`0%–100%`).
- **Author Mode & Progressive Adaptive Memory Bank:** Right-click any scanned character/word box to correct & teach the offline AI, inspect pipeline stages, run regression benchmarks, and export `.ocrmem` backups.
- **Modern Bilingual Desktop UI:** macOS Finder-inspired Light & Dark modes with real-time theme & language switching (`English` / `Bahasa Indonesia`), 2-second hover info cards, Windows 11 rounded corners & snap, and bottom-right custom resize grip.
- **Windows Installer (`Inno Setup 6`):** Custom install directory support for Windows 8 / 8.1 / 10 / 11 (64-bit) with SHA-256 checksum verification.
