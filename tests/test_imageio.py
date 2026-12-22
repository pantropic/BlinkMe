"""Tests for image loading, EXIF rotation, ICC conversion, formats, and metadata stripping."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms

from blinkme.core.imageio import load_image, save_image_clean

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

@pytest.mark.parametrize("fmt,ext", [("PNG", "png"), ("JPEG", "jpg"), ("WEBP", "webp"), ("HEIF", "heic")])
def test_supported_formats_roundtrip_and_originals_unchanged(tmp_path: Path, fmt: str, ext: str) -> None:
    if fmt == "HEIF":
        pytest.importorskip("pillow_heif")
    arr = (np.random.default_rng(0).integers(0, 255, size=(128, 160, 3))).astype(np.uint8)
    src = tmp_path / f"sample.{ext}"
    Image.fromarray(arr, mode="RGB").save(src, format=fmt)
    before_hash = _sha256(src)

    loaded = load_image(src)
    assert loaded.tensor_nchw.shape == (1, 3, 128, 160)
    assert loaded.width == 160
    assert loaded.height == 128

    out = tmp_path / f"out_{ext}.png"
    save_image_clean(loaded.tensor_nchw, out, fmt="png")
    assert out.exists()
    assert _sha256(src) == before_hash

def test_exif_rotation_applied_and_metadata_stripped(tmp_path: Path) -> None:
    arr = np.zeros((40, 80, 3), dtype=np.uint8)
    arr[:, :40, 0] = 255
    img = Image.fromarray(arr, mode="RGB")

    exif = img.getexif()
    exif[274] = 6
    exif[34853] = {1: "N", 2: (37.0, 0.0, 0.0)}
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

    src = tmp_path / "oriented_gps.jpg"
    img.save(src, format="JPEG", exif=exif.tobytes(), icc_profile=icc)
    before_hash = _sha256(src)

    loaded = load_image(src)
    assert loaded.had_exif_orientation is True
    assert loaded.had_icc_profile is True
    assert loaded.width == 40
    assert loaded.height == 80

    out = tmp_path / "clean.jpg"
    save_image_clean(loaded.tensor_nchw, out, fmt="jpeg", jpeg_quality=95)
    with Image.open(out) as saved:
        assert len(saved.getexif()) == 0
        assert "icc_profile" not in saved.info
        assert "exif" not in saved.info

    assert _sha256(src) == before_hash

def test_large_photo_loads_safely(tmp_path: Path) -> None:
    arr = np.full((3000, 4000, 3), 128, dtype=np.uint8)
    src = tmp_path / "large.png"
    Image.fromarray(arr, mode="RGB").save(src, format="PNG")

    loaded = load_image(src)
    assert loaded.width == 4000
    assert loaded.height == 3000
