# Contributing to Paper Scanner

Thank you for your interest in contributing to **Paper Scanner**!

## Development Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/Kuda-Gara25/paper-scanner.git
   cd paper-scanner
   ```
2. Create a Python 3.12 (64-bit) virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   > **Note:** Always use `opencv-python-headless` (never `opencv-python`) to avoid Qt DLL conflicts with PySide6.
3. Run the automated test suite:
   ```powershell
   $env:QT_QPA_PLATFORM="offscreen"
   pytest tests -v
   ```

## Submitting Changes

1. Fork the repository and create a feature branch (`git checkout -b feat/your-feature`).
2. Keep changes focused, clean, and covered by unit/GUI tests in `tests/`.
3. Verify all existing tests pass (`pytest tests -v`) before opening a Pull Request.
4. Describe the problem, your solution, and how you tested it in your Pull Request description.
