# BlinkMe Build Guide

## Prerequisites
- Python 3.12 managed by `uv`
- Windows: Inno Setup 6 (`JRSoftware.InnoSetup`) for optional local installer builds
- macOS (CI only): Apple Silicon runner (`macos-14`)

## Local Setup & Tests
```powershell
uv sync --extra dev
# Optional runtime dependency for FaceNet cloaking (installed with --no-deps to avoid torch pin conflict):
uv pip install facenet-pytorch --no-deps
# Optional HEIC support (excluded by default because binary wheels bundle GPLv2 x265):
# uv sync --extra heic
uv run pytest -v
```

## Build Windows One-Folder Installer (Local Only — LGPLv3 Compliant)
```powershell
uv run pyinstaller --noconfirm --clean packaging/windows/blinkme.spec
& "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe" /DBuildLabel=unsigned packaging\windows\installer.iss
Get-FileHash dist\BlinkMe-Windows-Setup-unsigned.exe -Algorithm SHA256
```
*(Do not distribute `--onefile` bundles containing `PySide6` LGPLv3 or binaries bundling GPLv2 `pillow-heif`/`x265`. This repository is source-only.)*
