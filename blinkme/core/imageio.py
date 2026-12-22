"""Image loading, EXIF rotation, ICC-to-sRGB conversion, metadata stripping/preservation, and verification."""

from __future__ import annotations

import io
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image, ImageCms, ImageOps, IptcImagePlugin, PngImagePlugin

from blinkme.settings import to_long_path

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False

MAX_SAFE_PIXELS = 100_000_000
Image.MAX_IMAGE_PIXELS = MAX_SAFE_PIXELS

SupportedOutputFormat = Literal["png", "jpeg", "webp"]

_EXIF_PREFIX = b"Exif\x00\x00"

@dataclass(frozen=True)
class LoadedImage:
    """Loaded RGB image in float32 [0, 1] NCHW tensor plus original dimensions."""

    tensor_nchw: torch.Tensor
    width: int
    height: int
    source_format: str
    had_exif_orientation: bool
    had_icc_profile: bool

@dataclass(frozen=True)
class MetadataInspection:
    """Summary of hidden metadata found by opening a photo file directly."""

    has_exif: bool = False
    has_gps: bool = False
    has_camera: bool = False
    has_datetime: bool = False
    has_orientation_tag: bool = False
    orientation_value: int = 1
    has_thumbnail: bool = False
    has_xmp: bool = False
    has_iptc: bool = False
    has_comments: bool = False
    has_icc_profile: bool = False

    def present_labels(self) -> list[str]:
        items: list[str] = []
        if self.has_gps:
            items.append("GPS / location")
        if self.has_camera:
            items.append("Camera make/model")
        if self.has_datetime:
            items.append("Date/time")
        if self.has_exif and not (self.has_gps or self.has_camera or self.has_datetime):
            items.append("EXIF metadata")
        if self.has_orientation_tag:
            items.append(f"Orientation tag ({self.orientation_value})")
        if self.has_thumbnail:
            items.append("Embedded thumbnail")
        if self.has_xmp:
            items.append("XMP metadata")
        if self.has_iptc:
            items.append("IPTC metadata")
        if self.has_comments:
            items.append("Comments / text chunks")
        if self.has_icc_profile:
            items.append("ICC colour profile")
        return items

@dataclass(frozen=True)
class MetadataReport:
    """Verified report produced by reopening the saved file on disk."""

    strip_metadata: bool
    orientation_applied: bool
    thumbnail_removed: bool
    removed_items: list[str] = field(default_factory=list)
    kept_items: list[str] = field(default_factory=list)
    warning: str = ""
    saved_path: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

def _tiff_endian(tiff: bytes) -> str | None:
    if len(tiff) < 8:
        return None
    if tiff[:2] == b"II" and tiff[2:4] == b"\x2a\x00":
        return "<"
    if tiff[:2] == b"MM" and tiff[2:4] == b"\x00\x2a":
        return ">"
    return None

def _exif_has_embedded_thumbnail(raw_exif: bytes | None) -> bool:
    """Detect whether an EXIF blob contains an IFD1 thumbnail or embedded JPEG SOI."""
    if not raw_exif:
        return False
    tiff = raw_exif[len(_EXIF_PREFIX) :] if raw_exif.startswith(_EXIF_PREFIX) else raw_exif
    endian = _tiff_endian(tiff)
    if endian is not None:
        try:
            ifd0_off = struct.unpack_from(f"{endian}I", tiff, 4)[0]
            if ifd0_off + 2 <= len(tiff):
                n_entries = struct.unpack_from(f"{endian}H", tiff, ifd0_off)[0]
                next_ptr_off = ifd0_off + 2 + n_entries * 12
                if next_ptr_off + 4 <= len(tiff):
                    ifd1_off = struct.unpack_from(f"{endian}I", tiff, next_ptr_off)[0]
                    if ifd1_off != 0 and ifd1_off + 2 <= len(tiff):
                        n1 = struct.unpack_from(f"{endian}H", tiff, ifd1_off)[0]
                        for i in range(n1):
                            e_off = ifd1_off + 2 + i * 12
                            if e_off + 12 > len(tiff):
                                break
                            tag = struct.unpack_from(f"{endian}H", tiff, e_off)[0]
                            if tag in (0x0201, 0x0202, 0x0111, 0x0117):
                                return True
        except struct.error:
            pass
    soi = tiff.find(b"\xff\xd8", 8)
    if soi != -1 and tiff.find(b"\xff\xd9", soi + 2) != -1:
        return True
    return False

def sanitize_exif_strip_thumbnail_and_fix_orientation(raw_exif: bytes | None) -> bytes | None:
    """Keep EXIF metadata while ALWAYS removing IFD1 thumbnail and setting Orientation=1."""
    if not raw_exif:
        return None
    has_prefix = raw_exif.startswith(_EXIF_PREFIX)
    tiff = bytearray(raw_exif[len(_EXIF_PREFIX) :] if has_prefix else raw_exif)
    endian = _tiff_endian(bytes(tiff))
    if endian is None:
        return None

    try:
        ifd0_off = struct.unpack_from(f"{endian}I", tiff, 4)[0]
        if ifd0_off + 2 > len(tiff):
            return None
        n_entries = struct.unpack_from(f"{endian}H", tiff, ifd0_off)[0]
        next_ptr_off = ifd0_off + 2 + n_entries * 12
        if next_ptr_off + 4 > len(tiff):
            return None

        for i in range(n_entries):
            e_off = ifd0_off + 2 + i * 12
            if e_off + 12 > len(tiff):
                break
            tag = struct.unpack_from(f"{endian}H", tiff, e_off)[0]
            if tag == 0x0112:
                struct.pack_into(f"{endian}HH", tiff, e_off + 2, 3, 1)
                struct.pack_into(f"{endian}H", tiff, e_off + 8, 1)
                tiff[e_off + 10 : e_off + 12] = b"\x00\x00"

        ifd1_off = struct.unpack_from(f"{endian}I", tiff, next_ptr_off)[0]
        if ifd1_off != 0 and ifd1_off + 2 <= len(tiff):
            n1 = struct.unpack_from(f"{endian}H", tiff, ifd1_off)[0]
            thumb_off = None
            thumb_len = None
            for i in range(n1):
                e_off = ifd1_off + 2 + i * 12
                if e_off + 12 > len(tiff):
                    break
                tag = struct.unpack_from(f"{endian}H", tiff, e_off)[0]
                if tag == 0x0201:
                    thumb_off = struct.unpack_from(f"{endian}I", tiff, e_off + 8)[0]
                elif tag == 0x0202:
                    thumb_len = struct.unpack_from(f"{endian}I", tiff, e_off + 8)[0]
            if thumb_off is not None and thumb_len is not None:
                end = min(len(tiff), thumb_off + thumb_len)
                if 0 < thumb_off < end:
                    tiff[thumb_off:end] = b"\x00" * (end - thumb_off)
            ifd1_end = min(len(tiff), ifd1_off + 2 + n1 * 12 + 4)
            tiff[ifd1_off:ifd1_end] = b"\x00" * (ifd1_end - ifd1_off)
        struct.pack_into(f"{endian}I", tiff, next_ptr_off, 0)

        while True:
            soi = tiff.find(b"\xff\xd8", 8)
            if soi == -1:
                break
            eoi = tiff.find(b"\xff\xd9", soi + 2)
            if eoi == -1:
                break
            tiff[soi : eoi + 2] = b"\x00" * (eoi + 2 - soi)
    except struct.error:
        return None

    return (_EXIF_PREFIX + bytes(tiff)) if has_prefix else bytes(tiff)

def _jpeg_markers(data: bytes) -> tuple[bool, bool, bool]:
    """Scan JPEG APP/COM markers: returns (has_xmp, has_iptc, has_com)."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return False, False, False
    has_xmp = False
    has_iptc = False
    has_com = False
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            break
        marker = data[i + 1]
        if marker in (0xDA, 0xD9):
            break
        if marker == 0xFF:
            i += 1
            continue
        length = struct.unpack_from(">H", data, i + 2)[0]
        if length < 2 or i + 2 + length > len(data):
            break
        payload = data[i + 4 : i + 2 + length]
        if marker == 0xE1 and payload.startswith(b"http://ns.adobe.com/xap/1.0/\x00"):
            has_xmp = True
        elif marker == 0xED and payload.startswith(b"Photoshop 3.0\x00"):
            has_iptc = True
        elif marker == 0xFE:
            has_com = True
        i += 2 + length
    return has_xmp, has_iptc, has_com

def inspect_image_metadata(path: Path) -> MetadataInspection:
    """Open an image file directly and report which metadata categories exist."""
    safe_path = to_long_path(path)
    raw_bytes = safe_path.read_bytes()
    with Image.open(io.BytesIO(raw_bytes)) as img:
        raw_exif = img.info.get("exif")
        exif = img.getexif()
        has_exif = bool(raw_exif) or bool(exif)

        orient_val = int(exif.get(274, 1)) if exif else 1
        has_orient_tag = bool(exif and (274 in exif))

        gps_ifd = {}
        try:
            gps_ifd = exif.get_ifd(0x8825) if exif else {}
        except Exception:
            gps_ifd = {}
        has_gps = bool(gps_ifd) or bool(exif and (34853 in exif))

        has_camera = bool(exif and (271 in exif or 272 in exif))
        exif_sub = {}
        try:
            exif_sub = exif.get_ifd(0x8769) if exif else {}
        except Exception:
            exif_sub = {}
        has_dt = bool(
            (exif and (306 in exif or 36867 in exif or 36868 in exif))
            or (exif_sub and (36867 in exif_sub or 36868 in exif_sub))
        )

        has_thumb = _exif_has_embedded_thumbnail(raw_exif) or bool(img.info.get("thumbnail"))
        jpg_xmp, jpg_iptc, jpg_com = _jpeg_markers(raw_bytes)
        has_xmp = bool(img.info.get("xmp") or img.info.get("XML:com.adobe.xmp") or jpg_xmp)

        has_iptc = bool(jpg_iptc)
        if not has_iptc:
            try:
                has_iptc = bool(IptcImagePlugin.getiptcinfo(img))
            except Exception:
                has_iptc = False

        text_chunks = getattr(img, "text", None) or {}
        non_xmp_text = {k: v for k, v in text_chunks.items() if k != "XML:com.adobe.xmp"}
        has_comments = bool(img.info.get("comment") or jpg_com or non_xmp_text)
        has_icc = bool(img.info.get("icc_profile"))

    return MetadataInspection(
        has_exif=has_exif,
        has_gps=has_gps,
        has_camera=has_camera,
        has_datetime=has_dt,
        has_orientation_tag=has_orient_tag,
        orientation_value=orient_val,
        has_thumbnail=has_thumb,
        has_xmp=has_xmp,
        has_iptc=has_iptc,
        has_comments=has_comments,
        has_icc_profile=has_icc,
    )

def _convert_icc_to_srgb(img: Image.Image) -> tuple[Image.Image, bool]:
    """Convert embedded ICC profile to sRGB if present."""
    icc_bytes = img.info.get("icc_profile")
    if not icc_bytes:
        return img.convert("RGB"), False
    try:
        src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
        dst_profile = ImageCms.createProfile("sRGB")
        rgb_img = img.convert("RGB")
        converted = ImageCms.profileToProfile(
            rgb_img,
            src_profile,
            dst_profile,
            renderingIntent=ImageCms.Intent.PERCEPTUAL,
            outputMode="RGB",
        )
        return converted, True
    except Exception:
        return img.convert("RGB"), True

def load_image(path: Path) -> LoadedImage:
    """Load PNG, JPEG, WebP, or HEIC, apply EXIF orientation, convert to sRGB float32.

    Never modifies the original file.
    """
    safe_path = to_long_path(path)
    if not safe_path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    if path.suffix.lower() in (".heic", ".heif") and not HEIF_AVAILABLE:
        raise RuntimeError(
            "HEIC/HEIF support requires the optional 'heic' extra (pillow-heif), "
            "which is excluded by default due to its GPLv2 binary wheel."
        )

    with Image.open(safe_path) as raw_img:
        src_format = str(raw_img.format or path.suffix.lstrip(".").upper())
        exif = raw_img.getexif()
        had_orientation = bool(exif and exif.get(274, 1) != 1)

        transposed = ImageOps.exif_transpose(raw_img)
        rgb_img, had_icc = _convert_icc_to_srgb(transposed)

        width, height = rgb_img.size
        if width * height > MAX_SAFE_PIXELS:
            raise ValueError(f"Image exceeds maximum safe pixel limit ({width}x{height}).")

        arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()

    return LoadedImage(
        tensor_nchw=tensor,
        width=width,
        height=height,
        source_format=src_format,
        had_exif_orientation=had_orientation,
        had_icc_profile=had_icc,
    )

def _extract_preserved_metadata(source_path: Path) -> dict[str, object]:
    """Read raw metadata fields from source_path, always stripping thumbnail & fixing orientation."""
    safe_src = to_long_path(source_path)
    if not safe_src.exists():
        return {}
    raw_bytes = safe_src.read_bytes()
    with Image.open(io.BytesIO(raw_bytes)) as img:
        sanitized_exif = sanitize_exif_strip_thumbnail_and_fix_orientation(img.info.get("exif"))
        xmp = img.info.get("xmp") or img.info.get("XML:com.adobe.xmp")
        if isinstance(xmp, str):
            xmp_bytes: bytes | None = xmp.encode("utf-8")
        elif isinstance(xmp, (bytes, bytearray)):
            xmp_bytes = bytes(xmp)
        else:
            xmp_bytes = None
        comment = img.info.get("comment")
        if isinstance(comment, str):
            comment_bytes: bytes | None = comment.encode("utf-8", errors="ignore")
        elif isinstance(comment, (bytes, bytearray)):
            comment_bytes = bytes(comment)
        else:
            comment_bytes = None
        text_chunks = dict(getattr(img, "text", None) or {})
        icc = img.info.get("icc_profile")
        return {
            "exif": sanitized_exif,
            "xmp": xmp_bytes,
            "comment": comment_bytes,
            "text": text_chunks,
            "icc_profile": icc,
        }

def save_image_clean(
    tensor_nchw: torch.Tensor,
    output_path: Path,
    *,
    fmt: SupportedOutputFormat = "png",
    jpeg_quality: int = 95,
    strip_metadata: bool = True,
    source_path: Path | None = None,
) -> Path:
    """Save an NCHW [0, 1] RGB tensor.

    When strip_metadata=True (default), removes EXIF, GPS, XMP, IPTC, comments,
    ICC profiles, and embedded thumbnails.
    When strip_metadata=False, preserves EXIF/XMP/comments where supported, while
    ALWAYS removing embedded thumbnails and resetting Orientation=1.
    """
    if tensor_nchw.ndim != 4 or tensor_nchw.shape[0] != 1 or tensor_nchw.shape[1] != 3:
        raise ValueError(f"Expected (1, 3, H, W) tensor, got {tuple(tensor_nchw.shape)}")

    clamped = tensor_nchw.detach().clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
    uint8_arr = np.rint(clamped * 255.0).astype(np.uint8)
    clean_img = Image.fromarray(uint8_arr, mode="RGB")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    safe_out = to_long_path(output_path)

    save_kwargs: dict[str, object] = {}
    if not strip_metadata and source_path is not None:
        meta = _extract_preserved_metadata(source_path)
        exif_bytes = meta.get("exif")
        if isinstance(exif_bytes, bytes):
            save_kwargs["exif"] = exif_bytes
        if fmt == "png":
            pnginfo = PngImagePlugin.PngInfo()
            text_chunks = meta.get("text")
            if isinstance(text_chunks, dict):
                for k, v in text_chunks.items():
                    if isinstance(k, str) and isinstance(v, str):
                        pnginfo.add_text(k, v)
            xmp_bytes = meta.get("xmp")
            if isinstance(xmp_bytes, bytes) and "XML:com.adobe.xmp" not in (text_chunks or {}):
                pnginfo.add_text("XML:com.adobe.xmp", xmp_bytes.decode("utf-8", errors="ignore"))
            comment_bytes = meta.get("comment")
            if isinstance(comment_bytes, bytes):
                pnginfo.add_text("Comment", comment_bytes.decode("utf-8", errors="ignore"))
            save_kwargs["pnginfo"] = pnginfo
        elif fmt == "jpeg":
            xmp_bytes = meta.get("xmp")
            if isinstance(xmp_bytes, bytes):
                save_kwargs["xmp"] = xmp_bytes
            comment_bytes = meta.get("comment")
            if isinstance(comment_bytes, bytes):
                save_kwargs["comment"] = comment_bytes
        elif fmt == "webp":
            xmp_bytes = meta.get("xmp")
            if isinstance(xmp_bytes, bytes):
                save_kwargs["xmp"] = xmp_bytes

    if fmt == "png":
        clean_img.save(safe_out, format="PNG", optimize=False, **save_kwargs)
    elif fmt == "jpeg":
        clean_img.save(safe_out, format="JPEG", quality=jpeg_quality, subsampling=0, **save_kwargs)
    elif fmt == "webp":
        clean_img.save(safe_out, format="WEBP", quality=jpeg_quality, **save_kwargs)
    else:
        raise ValueError(f"Unsupported output format: {fmt}")

    return output_path

def verify_saved_metadata(
    saved_path: Path,
    source_path: Path | None,
    *,
    strip_metadata: bool,
) -> MetadataReport:
    """Reopen saved_path from disk and verify honestly what was removed and kept."""
    before = inspect_image_metadata(source_path) if source_path and source_path.exists() else MetadataInspection()
    after = inspect_image_metadata(saved_path)

    before_labels = set(before.present_labels())
    after_labels = set(after.present_labels())

    removed = [item for item in before.present_labels() if item not in after_labels]
    orient_applied = before.has_orientation_tag and before.orientation_value != 1 and after.orientation_value == 1
    thumb_removed = before.has_thumbnail and not after.has_thumbnail
    kept = after.present_labels()

    warning = ""
    if not strip_metadata:
        warning = "Warning: Location (GPS), camera, and date details may remain in this saved photo. Embedded thumbnails are always removed."
    elif after.has_gps or after.has_exif or after.has_xmp or after.has_iptc or after.has_thumbnail or after.has_comments:
        warning = f"Warning: Some metadata remained after saving: {', '.join(kept)}"

    return MetadataReport(
        strip_metadata=strip_metadata,
        orientation_applied=orient_applied,
        thumbnail_removed=thumb_removed,
        removed_items=removed,
        kept_items=kept,
        warning=warning,
        saved_path=str(saved_path),
    )

def infer_output_format(path: Path, default: SupportedOutputFormat = "png") -> SupportedOutputFormat:
    suf = path.suffix.lower()
    if suf in (".jpg", ".jpeg"):
        return "jpeg"
    if suf == ".webp":
        return "webp"
    if suf == ".png":
        return "png"
    return default

def clean_image_metadata_only(
    input_path: Path,
    output_path: Path,
    *,
    strip_metadata: bool = True,
    fmt: SupportedOutputFormat | None = None,
    jpeg_quality: int = 95,
) -> MetadataReport:
    """Clean/update metadata without running face detection or cloaking. Never modifies original."""
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Refusing to overwrite the original photo.")
    loaded = load_image(input_path)
    out_fmt = fmt or infer_output_format(output_path, default="png")
    save_image_clean(
        loaded.tensor_nchw,
        output_path,
        fmt=out_fmt,
        jpeg_quality=jpeg_quality,
        strip_metadata=strip_metadata,
        source_path=input_path,
    )
    return verify_saved_metadata(output_path, input_path, strip_metadata=strip_metadata)
