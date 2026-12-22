"""Tests for metadata toggle, clean-only mode, thumbnail stripping, and GPS/orientation handling."""

from __future__ import annotations

import hashlib
import io
import queue
import struct
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

from blinkme.core.imageio import (
    _exif_has_embedded_thumbnail,
    clean_image_metadata_only,
    inspect_image_metadata,
)
from blinkme.settings import AppSettings, DISCLAIMER_TEXT
from blinkme.worker import _protect_photo_entry

def _build_exif_with_gps_orient_and_thumbnail(*, orientation: int = 6) -> bytes:
    """Build a valid little-endian TIFF/EXIF blob with Orientation, Make, DateTime, GPS IFD, and IFD1 JPEG thumbnail."""
    thumb_buf = io.BytesIO()
    Image.new("RGB", (16, 12), (20, 120, 220)).save(thumb_buf, format="JPEG", quality=75)
    thumb_bytes = thumb_buf.getvalue()

    n0 = 4
    ifd0_off = 8
    ifd0_size = 2 + n0 * 12 + 4
    data_off = ifd0_off + ifd0_size

    make_bytes = b"TestCam\x00"
    make_off = data_off
    data_off += len(make_bytes)

    dt_bytes = b"2026:12:20 10:20:30\x00"
    dt_off = data_off
    data_off += len(dt_bytes)

    gps_off = data_off
    gps_ifd = struct.pack("<H", 1) + struct.pack("<HHII", 0x0001, 2, 2, int.from_bytes(b"N\x00\x00\x00", "little")) + struct.pack("<I", 0)
    data_off += len(gps_ifd)

    ifd1_off = data_off
    ifd1_size = 2 + 2 * 12 + 4
    thumb_off = ifd1_off + ifd1_size
    ifd1 = (
        struct.pack("<H", 2)
        + struct.pack("<HHII", 0x0201, 4, 1, thumb_off)
        + struct.pack("<HHII", 0x0202, 4, 1, len(thumb_bytes))
        + struct.pack("<I", 0)
    )

    ifd0_entries = (
        struct.pack("<HHII", 0x010F, 2, len(make_bytes), make_off)
        + struct.pack("<HHII", 0x0112, 3, 1, orientation)
        + struct.pack("<HHII", 0x0132, 2, len(dt_bytes), dt_off)
        + struct.pack("<HHII", 0x8825, 4, 1, gps_off)
    )
    ifd0 = struct.pack("<H", n0) + ifd0_entries + struct.pack("<I", ifd1_off)

    tiff = b"II" + struct.pack("<HI", 42, ifd0_off) + ifd0 + make_bytes + dt_bytes + gps_ifd + ifd1 + thumb_bytes
    return b"Exif\x00\x00" + tiff

def _make_source_photo(path: Path, fmt: str) -> bytes:
    exif_bytes = _build_exif_with_gps_orient_and_thumbnail(orientation=6)
    xmp_bytes = b'<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/">test</x:xmpmeta>'
    img = Image.new("RGB", (60, 40), (40, 160, 90))
    if fmt == "jpeg":
        img.save(path, format="JPEG", quality=92, exif=exif_bytes, xmp=xmp_bytes, comment=b"secret-comment")
    elif fmt == "png":
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_text("Comment", "secret-comment")
        pnginfo.add_text("XML:com.adobe.xmp", xmp_bytes.decode("utf-8"))
        img.save(path, format="PNG", exif=exif_bytes, pnginfo=pnginfo)
    elif fmt == "webp":
        img.save(path, format="WEBP", quality=92, exif=exif_bytes, xmp=xmp_bytes)
    else:
        raise ValueError(fmt)
    return hashlib.sha256(path.read_bytes()).hexdigest()

@pytest.mark.parametrize("fmt,ext", [("jpeg", "jpg"), ("png", "png"), ("webp", "webp")])
def test_metadata_strip_on_and_off_with_gps_and_thumbnail(tmp_path: Path, fmt: str, ext: str) -> None:
    src = tmp_path / f"sample.{ext}"
    orig_hash = _make_source_photo(src, fmt)

    before = inspect_image_metadata(src)
    assert before.has_gps is True
    assert before.has_camera is True
    assert before.has_datetime is True
    assert before.has_thumbnail is True
    assert before.orientation_value == 6

    out_on = tmp_path / f"cleaned_on.{ext}"
    rep_on = clean_image_metadata_only(src, out_on, strip_metadata=True, fmt=fmt)  # type: ignore[arg-type]
    after_on = inspect_image_metadata(out_on)
    assert after_on.has_exif is False
    assert after_on.has_gps is False
    assert after_on.has_camera is False
    assert after_on.has_datetime is False
    assert after_on.has_thumbnail is False
    assert after_on.has_xmp is False
    assert after_on.has_comments is False
    assert rep_on.thumbnail_removed is True
    assert rep_on.orientation_applied is True
    with Image.open(out_on) as im:
        assert im.size == (40, 60)

    out_off = tmp_path / f"cleaned_off.{ext}"
    rep_off = clean_image_metadata_only(src, out_off, strip_metadata=False, fmt=fmt)  # type: ignore[arg-type]
    after_off = inspect_image_metadata(out_off)
    assert after_off.has_gps is True
    assert after_off.has_camera is True
    assert after_off.has_datetime is True
    assert after_off.has_thumbnail is False
    assert after_off.orientation_value == 1
    assert rep_off.thumbnail_removed is True
    assert rep_off.orientation_applied is True
    assert "location" in rep_off.warning.lower()
    with Image.open(out_off) as im:
        assert im.size == (40, 60)

    assert hashlib.sha256(src.read_bytes()).hexdigest() == orig_hash

def test_settings_remembers_metadata_and_clean_only(tmp_path: Path) -> None:
    s = AppSettings()
    assert s.strip_metadata is True
    assert s.clean_only is False
    s.strip_metadata = False
    s.clean_only = True
    s.save(tmp_path)
    loaded = AppSettings.load(tmp_path)
    assert loaded.strip_metadata is False
    assert loaded.clean_only is True

def test_clean_only_worker_runs_without_models(tmp_path: Path) -> None:
    src = tmp_path / "src.jpg"
    _make_source_photo(src, "jpeg")
    out = tmp_path / "out.jpg"
    data_dir = tmp_path / "appdata"
    data_dir.mkdir()
    q: queue.Queue[dict[str, object]] = queue.Queue()
    _protect_photo_entry(
        str(src),
        str(out),
        "medium",
        "balanced",
        "full",
        False,
        "cpu",
        str(data_dir),
        q,
        strip_metadata=True,
        clean_only=True,
    )
    msgs = []
    while True:
        try:
            msgs.append(q.get_nowait())
        except queue.Empty:
            break
    done = msgs[-1]
    assert done["ok"] is True
    assert done["clean_only"] is True
    assert out.exists()
    after = inspect_image_metadata(out)
    assert after.has_gps is False
    assert after.has_thumbnail is False

def test_disclaimer_has_no_false_safety_words() -> None:
    low = DISCLAIMER_TEXT.lower()
    assert "protected" not in low
    assert "safe" not in low
    assert "anonymous" not in low
    assert "experimental" in low
    assert _exif_has_embedded_thumbnail(b"Exif\x00\x00not-tiff") is False

def test_legacy_settings_migration_is_non_destructive(tmp_path: Path) -> None:
    from blinkme.settings import migrate_legacy_data_dir

    legacy = tmp_path / "FaceCloak"
    legacy.mkdir()
    (legacy / "settings.json").write_text('{"strip_metadata": false, "speed": "fast"}', encoding="utf-8")
    (legacy / "references").mkdir()
    (legacy / "references" / "index.json").write_text("[]", encoding="utf-8")

    target = tmp_path / "BlinkMe"
    assert migrate_legacy_data_dir(legacy, target) is True
    loaded = AppSettings.load(target)
    assert loaded.strip_metadata is False
    assert loaded.speed == "fast"
    assert (target / "references" / "index.json").exists()
    assert (legacy / "settings.json").exists()
