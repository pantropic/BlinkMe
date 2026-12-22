"""Resumable HTTPS model & dataset downloader with SHA-256 verification and model catalog."""

from __future__ import annotations

import hashlib
import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx

@dataclass(frozen=True)
class DownloadSpec:
    """Metadata for an approved downloadable model file."""

    key: str
    display_name: str
    role: str
    url: str
    filename: str
    expected_sha256: str | None = None
    size_mb: float = 0.0
    licence_summary: str = ""
    non_commercial: bool = True
    is_gdrive_id: str | None = None
    zip_member: str | None = None

MODEL_CATALOG: dict[str, DownloadSpec] = {
    "yunet": DownloadSpec(
        key="yunet",
        display_name="YuNet Face Detector",
        role="Detector (required)",
        url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        filename="yunet_2023mar.onnx",
        expected_sha256="8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4",
        size_mb=0.22,
        licence_summary="MIT License (OpenCV Zoo)",
        non_commercial=False,
    ),
    "facenet_vggface2": DownloadSpec(
        key="facenet_vggface2",
        display_name="FaceNet (InceptionResnetV1, VGGFace2)",
        role="Cloaking (Light & Full)",
        url="https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt",
        filename="facenet_vggface2.pt",
        expected_sha256="281CEBCA8662831ADB987A874BDCB36E73F5B1C6DC5EE5878F305E985625D99B",
        size_mb=106.71,
        licence_summary="MIT code; VGGFace2 data — non-commercial research only",
        non_commercial=True,
    ),
    "adaface_ir18_webface4m": DownloadSpec(
        key="adaface_ir18_webface4m",
        display_name="AdaFace IR-18 (WebFace4M)",
        role="Cloaking (Light)",
        url="https://huggingface.co/minchul/cvlface_adaface_ir18_webface4m/resolve/main/model.safetensors",
        filename="adaface_ir18_webface4m.safetensors",
        expected_sha256="3A416518B11ECE107B43385FC3678AAD1D4F2405FDE9F58F0BE7F530230E368B",
        size_mb=91.70,
        licence_summary="MIT code; pretrained models free for non-commercial research only (MSU commercial licence)",
        non_commercial=True,
    ),
    "arcface_w600k_r50": DownloadSpec(
        key="arcface_w600k_r50",
        display_name="ArcFace R50 (InsightFace buffalo_l)",
        role="Cloaking (Full)",
        url="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
        filename="arcface_w600k_r50.onnx",
        expected_sha256="4C06341C33C2CA1F86781DAB0E829F88AD5B64BE9FBA56E56BC9EBDEFC619E43",
        size_mb=166.31,
        licence_summary="MIT code; InsightFace weights — strictly non-commercial research only",
        non_commercial=True,
        zip_member="w600k_r50.onnx",
    ),
    "adaface_ir50_webface4m": DownloadSpec(
        key="adaface_ir50_webface4m",
        display_name="AdaFace IR-50 (WebFace4M)",
        role="Cloaking (Full)",
        url="https://huggingface.co/minchul/cvlface_adaface_ir50_webface4m/resolve/main/model.safetensors",
        filename="adaface_ir50_webface4m.safetensors",
        expected_sha256="DA82E6E1DBE98CE23AFB78283B858AD65E32484A2BAC82E9ADAE298D04FF845D",
        size_mb=166.46,
        licence_summary="MIT code; pretrained models free for non-commercial research only (MSU commercial licence)",
        non_commercial=True,
    ),
    "curricularface_ir101": DownloadSpec(
        key="curricularface_ir101",
        display_name="CurricularFace IR-101 (Scoring Model)",
        role="Scoring (optional download)",
        url="https://drive.google.com/open?id=1upOyrPzZ5OI3p6WkA5D5JFYCeiZuaPcp",
        filename="curricularface_ir101.pth",
        expected_sha256="031EA0F7BA5F46905980CC446F0BBF9539E361246BFF95F7077EFFFE2F110E04",
        size_mb=248.75,
        licence_summary="MIT code; MS1MV2 data — non-commercial research only",
        non_commercial=True,
        is_gdrive_id="1upOyrPzZ5OI3p6WkA5D5JFYCeiZuaPcp",
    ),
}

def required_models_for_set(model_set: str) -> list[str]:
    if model_set == "light":
        return ["yunet", "facenet_vggface2", "adaface_ir18_webface4m"]
    return ["yunet", "facenet_vggface2", "arcface_w600k_r50", "adaface_ir50_webface4m"]

def is_model_installed(key: str, models_dir: Path) -> bool:
    spec = MODEL_CATALOG[key]
    p = models_dir / spec.filename
    return p.exists() and p.stat().st_size > 100_000

def missing_models_for_set(model_set: str, models_dir: Path) -> list[DownloadSpec]:
    return [MODEL_CATALOG[k] for k in required_models_for_set(model_set) if not is_model_installed(k, models_dir)]

def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()

def import_manual_model(key: str, source_path: Path, models_dir: Path) -> Path:
    """Import a manually downloaded model file after verifying SHA-256."""
    spec = MODEL_CATALOG[key]
    if not source_path.exists():
        raise FileNotFoundError(f"File not found: {source_path}")
    actual = sha256_file(source_path)
    if spec.expected_sha256 and actual != spec.expected_sha256.upper():
        raise ValueError(
            f"SHA-256 mismatch for {spec.display_name}.\nExpected: {spec.expected_sha256}\nGot: {actual}"
        )
    dest = models_dir / spec.filename
    models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, dest)
    return dest

def download_model_from_catalog(
    key: str,
    models_dir: Path,
    *,
    cancel_check: Callable[[], bool] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> Path:
    """Download a catalog model from its official source with SHA-256 check."""
    spec = MODEL_CATALOG[key]
    dest = models_dir / spec.filename
    if spec.is_gdrive_id:
        return download_gdrive_file(
            spec.is_gdrive_id,
            dest,
            expected_sha256=spec.expected_sha256,
            cancel_check=cancel_check,
            progress_cb=progress_cb,
        )
    if spec.zip_member:
        tmp_zip = models_dir / f"{key}.zip"
        download_file(
            spec.url,
            tmp_zip,
            resume=True,
            cancel_check=cancel_check,
            progress_cb=progress_cb,
        )
        with zipfile.ZipFile(tmp_zip) as zf:
            with zf.open(spec.zip_member) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        tmp_zip.unlink(missing_ok=True)
        if spec.expected_sha256:
            actual = sha256_file(dest)
            if actual != spec.expected_sha256.upper():
                dest.unlink(missing_ok=True)
                raise ValueError(f"SHA-256 mismatch for extracted {spec.filename}: got {actual}")
        return dest
    return download_file(
        spec.url,
        dest,
        expected_sha256=spec.expected_sha256,
        resume=True,
        cancel_check=cancel_check,
        progress_cb=progress_cb,
    )

def download_file(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    resume: bool = True,
    cancel_check: Callable[[], bool] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    timeout: float = 60.0,
) -> Path:
    """Stream download over HTTPS/HTTP with optional resume and SHA-256 check."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_sha256:
        if sha256_file(dest) == expected_sha256.upper():
            return dest

    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if (resume and part.exists()) else 0
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        for attempt in range(2):
            headers = {"User-Agent": "BlinkMe/0.1"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code == 416 and attempt == 0:
                    existing = 0
                    part.unlink(missing_ok=True)
                    continue
                resp.raise_for_status()

                if resp.status_code == 200:
                    existing = 0
                    mode = "wb"
                    total = int(resp.headers.get("Content-Length", 0))
                else:
                    mode = "ab"
                    total = existing + int(resp.headers.get("Content-Length", 0))

                downloaded = existing
                with part.open(mode) as out:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if cancel_check and cancel_check():
                            raise InterruptedError("Download cancelled by user.")
                        out.write(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            progress_cb(downloaded, total)
                break

    if expected_sha256:
        actual = sha256_file(part)
        if actual != expected_sha256.upper():
            part.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}")

    if dest.exists():
        dest.unlink()
    part.rename(dest)
    return dest

def download_gdrive_file(
    file_id: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    timeout: float = 120.0,
) -> Path:
    """Download a public Google Drive file, handling large-file confirmation pages."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_sha256 and sha256_file(dest) == expected_sha256.upper():
        return dest

    base_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        resp = client.get(base_url, headers={"User-Agent": "BlinkMe/0.1"})
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "")
        if "text/html" in content_type:
            html = resp.text
            m_action = re.search(r'action="([^"]+)"', html)
            m_uuid = re.search(r'name="uuid"\s+value="([^"]+)"', html)
            m_confirm = re.search(r'name="confirm"\s+value="([^"]+)"', html)
            if m_action:
                dl_url = m_action.group(1)
                params = {"id": file_id, "export": "download"}
                if m_confirm:
                    params["confirm"] = m_confirm.group(1)
                if m_uuid:
                    params["uuid"] = m_uuid.group(1)
            else:
                dl_url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
                params = None
            with client.stream("GET", dl_url, params=params) as stream_resp:
                stream_resp.raise_for_status()
                total = int(stream_resp.headers.get("Content-Length", 0))
                downloaded = 0
                with dest.open("wb") as f:
                    for chunk in stream_resp.iter_bytes(chunk_size=1024 * 256):
                        if cancel_check and cancel_check():
                            dest.unlink(missing_ok=True)
                            raise InterruptedError("Download cancelled by user.")
                        f.write(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            progress_cb(downloaded, total)
        else:
            dest.write_bytes(resp.content)

    if expected_sha256:
        actual = sha256_file(dest)
        if actual != expected_sha256.upper():
            dest.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}")
    return dest
