"""Encrypted per-user reference photo storage backed by the OS credential store."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from blinkme.settings import get_data_dir, to_long_path

KEYRING_SERVICE = "BlinkMe"
KEYRING_ACCOUNT = "reference_photos_master_key"

@dataclass(frozen=True)
class ReferencePhotoEntry:
    """Metadata for one stored encrypted reference photo."""

    ref_id: str
    display_name: str
    original_suffix: str
    byte_size: int

class ReferenceStore:
    """Encrypts reference photos at rest with Fernet; key stored in OS keyring."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self._root = (data_dir or get_data_dir()) / "references"
        self._index_path = self._root / "index.json"
        self._fallback_key_path = self._root / ".local_key"
        self.using_os_keyring: bool = False
        self._fernet = Fernet(self._get_or_create_key())

    def _get_or_create_key(self) -> bytes:
        self._root.mkdir(parents=True, exist_ok=True)
        try:
            import keyring

            existing = keyring.get_password(KEYRING_SERVICE, KEYRING_ACCOUNT)
            if existing:
                self.using_os_keyring = True
                return existing.encode("ascii")
            new_key = Fernet.generate_key()
            keyring.set_password(KEYRING_SERVICE, KEYRING_ACCOUNT, new_key.decode("ascii"))
            self.using_os_keyring = True
            return new_key
        except Exception:
            self.using_os_keyring = False
            if self._fallback_key_path.exists():
                return self._fallback_key_path.read_bytes().strip()
            new_key = Fernet.generate_key()
            self._fallback_key_path.write_bytes(new_key)
            try:
                os.chmod(self._fallback_key_path, 0o600)
            except OSError:
                pass
            return new_key

    def _load_index(self) -> list[ReferencePhotoEntry]:
        if not self._index_path.exists():
            return []
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
            return [ReferencePhotoEntry(**item) for item in raw]
        except (OSError, json.JSONDecodeError, TypeError):
            return []

    def _save_index(self, entries: list[ReferencePhotoEntry]) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        self._index_path.write_text(
            json.dumps([asdict(e) for e in entries], indent=2),
            encoding="utf-8",
        )

    def list_entries(self) -> list[ReferencePhotoEntry]:
        return self._load_index()

    def add_photo(self, source_path: Path) -> ReferencePhotoEntry:
        """Encrypt and store a copy of a reference photo. Never modifies the original."""
        safe_src = to_long_path(source_path)
        if not safe_src.exists():
            raise FileNotFoundError(f"Reference photo not found: {source_path}")
        raw_bytes = safe_src.read_bytes()
        encrypted = self._fernet.encrypt(raw_bytes)
        ref_id = f"{uuid.uuid4().hex[:12]}_{secrets.token_hex(2)}"
        enc_path = self._root / f"{ref_id}.enc"
        self._root.mkdir(parents=True, exist_ok=True)
        enc_path.write_bytes(encrypted)

        entry = ReferencePhotoEntry(
            ref_id=ref_id,
            display_name=source_path.name,
            original_suffix=source_path.suffix.lower() or ".png",
            byte_size=len(raw_bytes),
        )
        entries = self._load_index()
        entries.append(entry)
        self._save_index(entries)
        return entry

    def read_decrypted_bytes(self, ref_id: str) -> bytes:
        enc_path = self._root / f"{ref_id}.enc"
        if not enc_path.exists():
            raise FileNotFoundError(f"Encrypted reference not found: {ref_id}")
        try:
            return self._fernet.decrypt(enc_path.read_bytes())
        except InvalidToken as exc:
            raise RuntimeError("Could not decrypt reference photo (key mismatch or corrupt file).") from exc

    def remove_photo(self, ref_id: str) -> None:
        enc_path = self._root / f"{ref_id}.enc"
        enc_path.unlink(missing_ok=True)
        entries = [e for e in self._load_index() if e.ref_id != ref_id]
        self._save_index(entries)

    def delete_all(self) -> None:
        if self._root.exists():
            shutil.rmtree(self._root, ignore_errors=True)
        self._root.mkdir(parents=True, exist_ok=True)
