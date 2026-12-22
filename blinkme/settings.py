"""Per-user settings and OS-standard data paths (no UI dependencies)."""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

DevicePreference = Literal["auto", "gpu", "cpu"]

APP_DIR_NAME = "BlinkMe"
LEGACY_APP_DIR_NAME = "FaceCloak"
DISCLAIMER_TEXT = (
    "Experimental: may reduce some matches on tested models. "
    "Does not guarantee you won't be recognised, and does not affect photos already online."
)

def to_long_path(path: Path) -> Path:
    """Return a Path safe for long Windows paths (>260 chars)."""
    resolved = path.resolve()
    if sys.platform == "win32":
        raw = str(resolved)
        if not raw.startswith("\\\\?\\"):
            if raw.startswith("\\\\"):
                return Path("\\\\?\\UNC\\" + raw.lstrip("\\"))
            return Path("\\\\?\\" + raw)
    return resolved

def migrate_legacy_data_dir(legacy_dir: Path, target_dir: Path) -> bool:
    """Copy legacy settings/cache/references non-destructively if missing in target_dir."""
    if not legacy_dir.exists() or legacy_dir.resolve() == target_dir.resolve():
        return False
    migrated = False
    target_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("settings.json", "device_cache.json"):
        src = legacy_dir / fname
        dst = target_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            migrated = True
    legacy_refs = legacy_dir / "references"
    target_refs = target_dir / "references"
    if legacy_refs.exists() and not target_refs.exists():
        shutil.copytree(legacy_refs, target_refs)
        migrated = True
    return migrated

def get_data_dir() -> Path:
    """Return the per-user application data directory, creating it if needed."""
    override = os.environ.get("BLINKME_DATA_DIR")
    if override:
        base = Path(override)
        base.mkdir(parents=True, exist_ok=True)
        return base
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) / APP_DIR_NAME if local_app_data else Path.home() / "AppData" / "Local" / APP_DIR_NAME
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / APP_DIR_NAME
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        base = Path(xdg) / APP_DIR_NAME if xdg else Path.home() / ".local" / "share" / APP_DIR_NAME
    base.mkdir(parents=True, exist_ok=True)
    migrate_legacy_data_dir(base.parent / LEGACY_APP_DIR_NAME, base)
    return base

def get_models_dir(data_dir: Path | None = None) -> Path:
    d = (data_dir or get_data_dir()) / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d

@dataclass
class AppSettings:
    """Persistent user preferences stored in per-user app data."""

    device_preference: DevicePreference = "auto"
    vision_ai_enabled: bool = False
    output_format: str = "png"
    output_dir: str = ""
    strength: str = "medium"
    speed: str = "balanced"
    model_set: str = "full"
    solid_cover: bool = False
    strip_metadata: bool = True
    clean_only: bool = False
    first_run_complete: bool = False

    @classmethod
    def settings_path(cls, data_dir: Path | None = None) -> Path:
        root = data_dir or get_data_dir()
        return root / "settings.json"

    @classmethod
    def load(cls, data_dir: Path | None = None) -> AppSettings:
        path = cls.settings_path(data_dir)
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            pref = raw.get("device_preference", "auto")
            if pref not in ("auto", "gpu", "cpu"):
                pref = "auto"
            strength = raw.get("strength", "medium")
            if strength not in ("low", "medium", "high"):
                strength = "medium"
            speed = raw.get("speed", "balanced")
            if speed not in ("fast", "balanced", "thorough"):
                speed = "balanced"
            mset = raw.get("model_set", "full")
            if mset not in ("light", "full"):
                mset = "full"
            fmt = str(raw.get("output_format", "png")).lower()
            if fmt not in ("png", "jpeg", "webp"):
                fmt = "png"
            return cls(
                device_preference=pref,
                vision_ai_enabled=bool(raw.get("vision_ai_enabled", False)),
                output_format=fmt,
                output_dir=str(raw.get("output_dir", "")),
                strength=strength,
                speed=speed,
                model_set=mset,
                solid_cover=bool(raw.get("solid_cover", False)),
                strip_metadata=bool(raw.get("strip_metadata", True)),
                clean_only=bool(raw.get("clean_only", False)),
                first_run_complete=bool(raw.get("first_run_complete", False)),
            )
        except (OSError, json.JSONDecodeError, TypeError):
            return cls()

    def save(self, data_dir: Path | None = None) -> Path:
        path = self.settings_path(data_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path
