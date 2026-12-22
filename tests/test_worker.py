"""Tests for the spawn-based subprocess worker and settings."""

from __future__ import annotations

import os
import time
from pathlib import Path

from blinkme.settings import AppSettings, get_data_dir, to_long_path
from blinkme.worker import DeviceProbeProcess

def test_spawn_worker_returns_device_selection(tmp_path: Path, monkeypatch: object) -> None:
    os.environ["BLINKME_DATA_DIR"] = str(tmp_path)
    try:
        proc = DeviceProbeProcess("cpu", force_retest=True)
        proc.start()
        deadline = time.monotonic() + 30.0
        result = None
        while time.monotonic() < deadline:
            result = proc.poll_result()
            if result is not None:
                break
            time.sleep(0.05)
        proc.join(timeout=5.0)
        assert result is not None
        assert result["ok"] is True
        assert result["selection"]["device"] == "cpu"
    finally:
        os.environ.pop("BLINKME_DATA_DIR", None)

def test_settings_roundtrip_unicode_and_spaces(tmp_path: Path) -> None:
    weird_dir = tmp_path / "User 名" / "My Photos"
    s = AppSettings(device_preference="cpu", vision_ai_enabled=False, output_format="png")
    s.save(data_dir=weird_dir)
    loaded = AppSettings.load(data_dir=weird_dir)
    assert loaded == s
    assert str(to_long_path(weird_dir)).endswith("My Photos")
    assert get_data_dir().exists()

def test_self_test_headless(tmp_path: Path) -> None:
    from blinkme.main import run_self_test

    os.environ["BLINKME_DATA_DIR"] = str(tmp_path)
    try:
        report = run_self_test()
        assert report["chosen_device"] in ("cpu", "cuda", "mps")
        assert report["grad_finite"] is True
        assert report["probe_ok"] is True
        assert (tmp_path / "device_cache.json").exists()
    finally:
        os.environ.pop("BLINKME_DATA_DIR", None)
