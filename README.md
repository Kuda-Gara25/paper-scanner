# Paper Scanner

[![Release](https://img.shields.io/badge/release-v1.0.0-0A66FF?style=flat-square)](https://github.com/Kuda-Gara25/paper-scanner/releases/tag/v1.0.0)
[![Platform](https://img.shields.io/badge/Windows-8%20%7C%2010%20%7C%2011%20(64--bit)-0078D6?style=flat-square&logo=windows)](https://github.com/Kuda-Gara25/paper-scanner/releases)
[![Offline](https://img.shields.io/badge/Offline-100%25%20Local%20AI-16A34A?style=flat-square)](#key-features)
[![License](https://img.shields.io/badge/License-MIT-6B7280?style=flat-square)](LICENSE)

**Paper Scanner** is a 100% offline Windows desktop application for scanning paper documents, straightening perspective, reconstructing physical-scale layouts (tables, typography, alignment, indentation, logos), and exporting directly to **Word (`.docx`)**, **Vector/Searchable PDF**, or high-clarity **Scanned Images** — powered locally by **RapidOCR ONNX** and **TrOCR ONNX (Handwriting)** with zero cloud dependency.

---

## Key Features

- **100% Offline Hybrid OCR Engine:** Printed text (`RapidOCR PP-OCRv4 ONNX`), handwriting (`TrOCR ONNX` on CPU, no PyTorch required), and Hybrid mode.
- **4-Point Perspective Straightening & Paper Scale Calibration:** CamScanner-style 4-corner adjustment with magnifier loupe and physical paper size calibration (`Auto — Prefer A4`, `A4`, `F4/Folio`, `Letter`, `Legal`, `A5`, `B5`, `A3`, `Receipt`, `Custom mm`) for every imported image or PDF page.
- **Dual Scan Modes:**
  - **`Scan OCR`:** Reconstructs paragraphs, font size & family, bold/italic/underline/strikethrough/color, alignment (`left`/`center`/`right`/`justify`), indentation, line spacing, tab stops, letterhead double rules, and tables (full-border, broken-border, hand-drawn wobbly, and borderless with `rowspan`/`colspan`).
  - **`Scan Picture`:** Keeps the entire paper as a crisp image without OCR, tunable with 5 real-time sliders (`Brightness`, `Sharpness`, `Contrast`, `Shadow Removal`, `White Point`) + Reset.
- **Lightweight Word-Style Ribbon (`Home` & `Layout`):** Built directly above `Scan Result` / `Hasil Scan` for quick font, paragraph, style, page setup, and editing adjustments.
- **6-Level Background Removal (`0%–100%`):** Right-click any embedded logo, stamp, or signature in `Scan Result` / `Hasil Scan` to adjust transparency strength live.
- **Faithful Word & Smart PDF Export:** Vector PDF, Searchable PDF, Image PDF (with optional file size cap), Structured Word `.docx` (calibrated so 1 source page stays 1 page), TXT, CSV, and PNG/JPG.
- **Author Mode & Progressive Adaptive Memory Bank:** Inspect bounding boxes, right-click any character/word to correct and teach the local AI, and back up learned profiles (`.ocrmem`).
- **Modern Bilingual UI:** Real-time **Light / Dark** theme switching, real-time **English / Bahasa Indonesia** switching, scrollable multi-page `History Files`, live `0%–100%` progress bar, and 2-second hover info cards.

---

## System Requirements

| Requirement | Specification |
| --- | --- |
| **Operating System** | Windows 11, Windows 10, Windows 8.1 / 8 (**64-bit `x86_64`**) |
| **Processor** | Intel / AMD 64-bit CPU (multi-core recommended) |
| **RAM** | Minimum 4 GB (8 GB+ recommended) |
| **Storage** | ~600 MB free disk space (includes bundled offline AI models) |
| **Internet** | **Not required** after installation (100% offline) |

---

## Download & Installation (Windows 8 / 10 / 11)

### Step 1 — Download the Installer ZIP
Go to the **[Releases (v1.0.0)](https://github.com/Kuda-Gara25/paper-scanner/releases/tag/v1.0.0)** page and download:
- `PaperScanner-v1.0.0-Windows-Installer.zip`
- `SHA256SUMS.txt` *(optional, for integrity verification)*

### Step 2 — Extract & Verify (Optional)
1. Right-click `PaperScanner-v1.0.0-Windows-Installer.zip` → **Extract All...**
2. *(Optional)* Verify the installer checksum in PowerShell:
   ```powershell
   Get-FileHash .\PaperScanner-Setup-1.0.0.exe -Algorithm SHA256
   ```
   Confirm the output matches `SHA256SUMS.txt` from the GitHub Release.

### Step 3 — Run the Setup Wizard
1. Double-click **`PaperScanner-Setup-1.0.0.exe`**.
2. Choose installation mode:
   - **Install for me only (recommended):** Installs without requiring Administrator privileges.
   - **Install for all users:** Installs into `Program Files` (requires Administrator).
3. **Choose your preferred installation folder** (e.g., `C:\Users\<You>\Programs\Paper Scanner` or `D:\Apps\Paper Scanner`).
4. Optionally check **Create a desktop shortcut**, click **Install**, and click **Finish** to launch **Paper Scanner**.

> **Note on Windows SmartScreen (Windows 8 / 10 / 11):**
> Paper Scanner v1.0.0 is an independent open-source release compiled with **Inno Setup 6** and official version metadata (`VS_VERSION_INFO`), but does not yet carry a commercial EV Code Signing certificate from a paid Certificate Authority. On a newly downloaded copy, Microsoft Defender SmartScreen may show *"Windows protected your PC / Unknown publisher"*.
>
> After verifying the `SHA256SUMS.txt` hash against this official repository, click **More info** → **Run anyway** to proceed safely. You can also audit the entire source code or build the installer yourself from source below.

### Uninstalling
Open **Windows Settings → Apps → Installed Apps** (or **Control Panel → Programs and Features** on Windows 8/10), select **Paper Scanner**, and click **Uninstall**.

---

## Building from Source (Developers)

### Prerequisites
- Python **3.12 (64-bit)**
- [Inno Setup 6](https://jrsoftware.org/isinfo.php) *(only needed to compile the Windows installer)*

### Run Locally
```powershell
git clone https://github.com/Kuda-Gara25/paper-scanner.git
cd paper-scanner
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

### Run Automated Tests
```powershell
$env:QT_QPA_PLATFORM="offscreen"
pytest tests -v
```

### Build Executable & Windows Installer
```powershell
# 1. Build standalone PaperScanner.exe + _internal/
python build_portable.py

# 2. Compile Windows Installer via Inno Setup 6
"C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer\PaperScanner.iss
```

---

## Project Structure

```text
paper-scanner/
├── main.py                      # Application entry point & --self-test runner
├── build_portable.py            # PyInstaller build script (embeds VS_VERSION_INFO & assets)
├── requirements.txt             # Python dependencies
├── assets/                      # App icons (.ico/.png) & bundled Plus Jakarta Sans fonts
├── installer/
│   ├── PaperScanner.iss         # Inno Setup 6 installer script (Windows 8/10/11)
│   ├── version_info.txt         # Windows VS_VERSION_INFO metadata resource
│   └── INSTALL_GUIDE.txt        # Plain-text installation guide included in release ZIP
├── paper_scanner/
│   ├── core/                    # OCR engine, TrOCR ONNX, table/layout/scale/exporters/storage
│   ├── ui/                      # macOS Finder-inspired Light/Dark views, Word Ribbon, dialogs
│   ├── config.py                # Persistent JSON configuration
│   ├── i18n.py                  # Bilingual EN / ID translation & 2-second hover help
│   └── paths.py                 # Portable + AppData-safe path resolver
└── tests/                       # Automated unit, layout, export, and offscreen GUI tests
```

---

## License

Released under the **MIT License**. See [LICENSE](LICENSE) for full terms.
