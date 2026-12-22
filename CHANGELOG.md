# Changelog

## 0.1.0 (Initial Source-Available Release — BlinkMe)
- Renamed project from `FaceCloak` to **BlinkMe** (`blinkme` package, UI, docs, build specs, CI, and `%LOCALAPPDATA%\BlinkMe` data folder with automatic non-destructive migration from legacy `FaceCloak`).
- Added **Remove hidden details (location, camera, date)** toggle (ON by default, remembered in `settings.json`).
- Added **Clean only** mode (cleans/sanitizes metadata without loading cloaking models).
- Always strips embedded EXIF thumbnails and resets Orientation tag to `1` even when keeping metadata.
- Reopens saved files to verify and display removed vs kept metadata items and GPS warning when OFF.
- Labelled cloaking `"Experimental: may reduce some matches"`; removed `"protected"`, `"safe"`, and `"anonymous"` wording from UI and docs.
- Switched project licence to **Personal Use Source-Available License 1.0** (`Copyright (c) 2026 Ak.`).
- Moved `pillow-heif` to optional `heic` extra (excluded by default because binary wheels bundle GPLv2 `x265`).
- Removed `DigiFace-1M` example images from repository (R-UDA v1.0 restricts public redistribution).
- Audited all third-party licences (`THIRD_PARTY_NOTICES.txt`), updated `MODELS.md`, and verified all arXiv links in `RESEARCH.md`.
- Kept repository source-only (noting `PySide6` LGPLv3 one-folder compliance rules for local binary builds).
