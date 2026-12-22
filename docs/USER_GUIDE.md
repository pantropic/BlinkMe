# BlinkMe User Guide

## Installing on Windows (Unsigned Build Warning)
Because BlinkMe v1 is a **source-available** build without a paid Authenticode certificate, Windows SmartScreen may show **"Windows protected your PC"**:
1. Verify the installer SHA-256 checksum matches the release checksum.
2. Click **More info** → **Run anyway**.
3. The installer runs per-user (`%LOCALAPPDATA%\Programs\BlinkMe`) and does **not** require administrator rights.
4. Existing settings, cache, and encrypted reference photos from an older `FaceCloak` install are copied automatically on first launch.

## First-Time Setup
1. Launch **BlinkMe**. On first run it benchmarks your CPU/GPU.
2. Open **4. Settings & Models** to review licences and download optional cloaking models (not needed if you only use **Clean only**).
   - **YuNet Face Detector** (`0.22 MB`)
   - **Full set** (`FaceNet + ArcFace R50 + AdaFace IR-50`, ~`440 MB`) or **Light set** (`FaceNet + AdaFace IR-18`, ~`199 MB`)
   - *(Optional)* **CurricularFace IR-101** (~`249 MB`) for local scoring reports.

## Processing a Photo
1. Open **1. Process Photo**.
2. Drag and drop a photo (JPEG, PNG, WebP; HEIC requires installing the optional `heic` extra) or click **Add Photos...**.
3. Check or uncheck **Remove hidden details (location, camera, date)** (ON by default, remembered). Embedded thumbnails are always removed and orientation is corrected even when OFF.
4. Optionally check **Clean only (remove hidden details, no cloaking)** to skip cloaking and model loading.
5. Click **Start Processing Photo**. Originals are never overwritten or modified.
6. Review **2. Results** for the side-by-side comparison, 12× difference map, verified metadata report (reopened from the saved file), optional score card, and export buttons (**Export Saved Photo...**, **Export HTML Report...**, **Export JSON Report...**).

## If Being Identified Is a Real Risk
Do not rely on experimental pixel cloaking. Check **Show Advanced Options** → **Solid Cover (real risk)** to place an opaque dark block over detected faces, or avoid posting the photo online.
