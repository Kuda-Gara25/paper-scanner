"""Build script producing a 100% Offline Portable Windows 11 x64 folder: dist/PaperScanner/PaperScanner.exe."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
DIST_APP = ROOT / "dist" / "PaperScanner"


def generate_app_icon() -> Path:
    """Use the Apple-style squircle icon in assets/paper_scanner.ico (generate fallback only if missing)."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    ico_path = ASSETS / "paper_scanner.ico"
    if ico_path.exists() and ico_path.stat().st_size > 20_000:
        return ico_path
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([14, 14, size - 14, size - 14], radius=54, fill=(10, 102, 255, 255))
    d.rounded_rectangle([58, 46, size - 58, size - 46], radius=16, fill=(255, 255, 255, 255))
    img.save(str(ico_path), format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    return ico_path


def main() -> int:
    ico = generate_app_icon()
    print(f"Generated icon: {ico}")

    # Clean previous build artifacts
    for folder in (ROOT / "build", ROOT / "dist"):
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)

    excludes = [
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtWebChannel",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.Qt3DInput",
        "PySide6.Qt3DLogic",
        "PySide6.Qt3DExtras",
        "PySide6.QtQuick",
        "PySide6.QtQuickWidgets",
        "PySide6.QtQuick3D",
        "PySide6.QtQml",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtPositioning",
        "PySide6.QtSensors",
        "PySide6.QtSerialPort",
        "PySide6.QtWebSockets",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
        "PySide6.QtBluetooth",
        "PySide6.QtNfc",
        "PySide6.QtLocation",
        "PySide6.QtRemoteObjects",
        "PySide6.QtScxml",
        "PySide6.QtSpatialAudio",
        "PySide6.QtStateMachine",
        "PySide6.QtTextToSpeech",
        "PySide6.QtVirtualKeyboard",
        "pytest",
        "huggingface_hub",
        "httpx2",
        "tkinter",
        "matplotlib",
    ]

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name",
        "PaperScanner",
        "--icon",
        str(ico),
        "--version-file",
        str(ROOT / "installer" / "version_info.txt"),
        "--collect-data",
        "rapidocr_onnxruntime",
        "--collect-binaries",
        "onnxruntime",
        "--collect-all",
        "tokenizers",
        "--add-data",
        f"{ASSETS};assets",
        "--hidden-import",
        "rapidocr_onnxruntime",
        "--hidden-import",
        "onnxruntime",
        "--hidden-import",
        "pymupdf",
        "--hidden-import",
        "docx",
        "--hidden-import",
        "reportlab.graphics.barcode",
    ]
    for ex in excludes:
        cmd.extend(["--exclude-module", ex])
    cmd.append(str(ROOT / "main.py"))

    print("Running PyInstaller...")
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    # Copy offline TrOCR ONNX handwriting model cleanly into portable folder: dist/PaperScanner/models/
    src_models = ROOT / "models"
    dst_models = DIST_APP / "models"
    if src_models.exists():
        print(f"Copying offline models to {dst_models} ...")
        shutil.copytree(src_models, dst_models, dirs_exist_ok=True)

    # Prepare clean portable writable directories
    (DIST_APP / "memory").mkdir(parents=True, exist_ok=True)
    (DIST_APP / "data").mkdir(parents=True, exist_ok=True)

    readme = DIST_APP / "README_PORTABLE.txt"
    readme.write_text(
        "Paper Scanner (Windows 11 x64 — 100% Offline Portable)\n"
        "======================================================\n\n"
        "1. Double-click PaperScanner.exe to launch (no installation or internet required).\n"
        "2. All offline AI OCR models (RapidOCR ONNX + TrOCR ONNX Handwriting) are bundled in ./models/.\n"
        "3. Your learned corrections & Adaptive Memory Bank are stored in ./memory/.\n"
        "4. To move to another PC, simply copy the entire PaperScanner folder onto a USB drive.\n",
        encoding="utf-8",
    )

    # Move final app (exe + _internal + README) next to main.py so it is easy to find in PaperScanner/
    for name in ("PaperScanner.exe", "_internal", "README_PORTABLE.txt"):
        dst = ROOT / name
        if dst.is_dir():
            shutil.rmtree(dst, ignore_errors=True)
        elif dst.exists():
            dst.unlink()
        shutil.move(str(DIST_APP / name), str(dst))
    shutil.rmtree(ROOT / "dist", ignore_errors=True)
    shutil.rmtree(ROOT / "build", ignore_errors=True)

    total_bytes = sum(f.stat().st_size for n in ("PaperScanner.exe", "_internal", "models") for f in ((ROOT / n).rglob("*") if (ROOT / n).is_dir() else [ROOT / n]) if f.is_file())
    print(f"BUILD COMPLETE: {ROOT / 'PaperScanner.exe'} (App + models: {total_bytes / (1024 * 1024):.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
