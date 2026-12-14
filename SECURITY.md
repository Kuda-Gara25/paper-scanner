# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 1.0.x   | Yes       |

## Offline & Privacy Guarantee

Paper Scanner runs **100% offline** on your local machine:
- No documents, images, OCR text, or learned corrections are uploaded to any external server.
- All ONNX models, history databases (`SQLite`), and adaptive memory backups (`.ocrmem`) remain strictly local.

## Verifying Official Downloads

Every official Windows installer release on [GitHub Releases](https://github.com/Kuda-Gara25/paper-scanner/releases) includes a `SHA256SUMS.txt` file. Verify your download in PowerShell:

```powershell
Get-FileHash .\PaperScanner-v1.0.0-Windows-Installer.zip -Algorithm SHA256
Get-FileHash .\PaperScanner-Setup-1.0.0.exe -Algorithm SHA256
```

## Reporting a Vulnerability

If you discover a security issue, please open a private security advisory on GitHub or contact the maintainer via GitHub Issues without publicly disclosing sensitive exploit details until a fix is available.
