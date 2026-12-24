<picture><source media="(prefers-color-scheme: light)" srcset="assets/banner-day.svg"><img src="assets/banner.svg" width="100%" alt="BlinkMe: experimental face cloaking"></picture>

# BlinkMe

**Experimental face cloaking against facial recognition and ML/AI indexing of your photos. Local, source-available desktop app that also strips hidden photo metadata.**

BlinkMe's main job is to alter a photo so that automated face recognition and AI systems that index pictures have a harder time matching your face.

> *Experimental: may reduce some matches on tested models. Does not guarantee you won't be recognised, and does not affect photos already online.*

*(Note: BlinkMe is an independent project and is not affiliated with Amazon's Blink home security camera trademark.)*

## Features
- **Experimental face cloaking (the main feature)** — runs locally on CPU (no cloud services, accounts, or telemetry), with Solid Cover as an alternative. Originals are never overwritten.
- **Remove hidden details (location, camera, date)** — ON by default and remembered across restarts. Strips EXIF, GPS, XMP, IPTC, comments, and embedded thumbnails after applying orientation and keeping sRGB colours. When OFF, keeps metadata **except** embedded thumbnails (always removed), resets the orientation tag to `1`, and shows a clear location warning.
- **Clean only mode** — cleans/sanitizes metadata without loading face detection or cloaking models.
- **Post-save verification** — reopens the saved file and displays what was removed and what remains.
- **Local scoring & 12× difference map** — optional scoring against encrypted local reference photos.
- **Settings migration** — copies legacy `FaceCloak` settings, device cache, and encrypted reference photos automatically on first run without deleting the old folder.

## Quick Start (From Source)
Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/pantropic/BlinkMe.git
cd BlinkMe
uv sync --extra dev
uv run blinkme
```

Optional extras:
- **FaceNet cloaking runtime:** `uv pip install facenet-pytorch --no-deps` *(kept separate to avoid conflicting `torch` pins).*
- **HEIC/HEIF reading (optional):** `uv sync --extra heic` *(excluded by default because `pillow-heif` binary wheels bundle GPLv2 `x265` — see [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)).*

Run tests:
```powershell
uv run pytest -v
```

See [docs/BUILD_GUIDE.md](docs/BUILD_GUIDE.md) and [docs/USER_GUIDE.md](docs/USER_GUIDE.md) for more details.

## Minimum Computer & Measured Status
- 4-core CPU (Intel Core i5 / AMD Ryzen 5), 8 GB RAM, integrated graphics, 64-bit Windows 10 or 11.
- **Not measured yet:** Intel i5, Windows 10, Apple Silicon macOS (never built; MPS untested), NVIDIA CUDA (deferred), final held-out models (`GhostFaceNetV2`, `minchul/cvlface_adaface_vit_base_kprpe_webface4m`), and clean-PC first run without PyTorch Hub's `alexnet-owt-7be5be79.pth` cache (`233.09 MB`).

## Model Downloads
Model weights are **never bundled** in this repository. Download them from upstream official sources via tab **4. Settings & Models** after reviewing their licences:
- `Light` catalog downloads: `198.63 MB`
- `Full` catalog downloads: `439.70 MB`
- First cloaking run also caches `torchvision` AlexNet (`233.09 MB`) in PyTorch Hub if absent.
- Optional scoring model (`CurricularFace IR-101`): `248.75 MB`.

## Repository Layout
- `blinkme/` — core image/metadata/device/cloaking engine, scoring, subprocess worker, and PySide6 UI
- `tests/` — pytest suite covering metadata removal, thumbnails, calibration, alignment, workers, and UI
- `packaging/` — Windows Inno Setup & one-folder PyInstaller spec, macOS `.dmg` spec
- `docs/` — user guide, build guide, and hardware test checklist
- `scripts/` — local benchmarking and evaluation scripts

## Licence
- This project's own code is **source-available** (not open source) under the **Personal Use Source-Available License 1.0** — `Copyright (c) 2026 Ak.` ([LICENSE](LICENSE)). Permission requests: `akkshay68@proton.me`.
- Third-party libraries keep their own licences ([THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)). This repository is distributed **source-only**; any local binary packaging must use **one-folder mode** to preserve LGPLv3 library replaceability for `PySide6` and must **not** distribute `--onefile` bundles or GPLv2 `pillow-heif` binary wheels.
- Models and datasets keep their own upstream terms ([MODELS.md](MODELS.md)).
