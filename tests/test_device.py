"""Unit and mocked tests for centralized device selection (blinkme.core.device)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from blinkme.core import device as dev_mod
from blinkme.core.device import ForcedGpuError, HardwareSignature, select_device

def _sig(
    *,
    cuda: bool = False,
    cuda_name: str = "",
    cuda_driver: str = "",
    mps: bool = False,
    torch_version: str = "2.6.0",
) -> HardwareSignature:
    return HardwareSignature(
        os_name="TestOS",
        machine="x86_64",
        torch_version=torch_version,
        app_version="0.1.0",
        cuda_available=cuda,
        cuda_device_name=cuda_name,
        cuda_driver=cuda_driver,
        mps_available=mps,
    )

def test_core_does_not_import_ui() -> None:
    import subprocess

    code = (
        "import sys; "
        "import blinkme.core.device, blinkme.core.cloak, blinkme.core.imageio, blinkme.score.evaluate; "
        "assert 'PySide6' not in sys.modules; "
        "assert 'blinkme.ui' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

def test_no_gpu_selects_cpu_and_caches(tmp_path: Path) -> None:
    with patch.object(dev_mod, "get_hardware_signature", return_value=_sig()):
        sel1 = select_device("auto", data_dir=tmp_path)
        assert sel1.device == "cpu"
        assert sel1.from_cache is False
        assert sel1.cpu_threads == max(1, (os.cpu_count() or 2) - 1)

        sel2 = select_device("auto", data_dir=tmp_path)
        assert sel2.device == "cpu"
        assert sel2.from_cache is True

def test_slow_gpu_falls_back_to_cpu(tmp_path: Path) -> None:
    def fake_bench(kind: str, **_kwargs: object) -> float:
        return 50.0 if kind == "cuda" else 12.0

    with (
        patch.object(dev_mod, "get_hardware_signature", return_value=_sig(cuda=True, cuda_name="TestGPU")),
        patch.object(dev_mod, "_get_free_memory_mb", return_value=4096.0),
        patch.object(dev_mod, "probe_gpu_works", return_value=(True, "ok")),
        patch.object(dev_mod, "benchmark_cloaking_step", side_effect=fake_bench),
    ):
        sel = select_device("auto", data_dir=tmp_path)
        assert sel.device == "cpu"
        assert "faster than" in sel.reason

def test_fast_gpu_selected_when_memory_sufficient(tmp_path: Path) -> None:
    def fake_bench(kind: str, **_kwargs: object) -> float:
        return 2.5 if kind == "mps" else 18.0

    with (
        patch.object(dev_mod, "get_hardware_signature", return_value=_sig(mps=True)),
        patch.object(dev_mod, "_get_free_memory_mb", return_value=6000.0),
        patch.object(dev_mod, "probe_gpu_works", return_value=(True, "ok")),
        patch.object(dev_mod, "benchmark_cloaking_step", side_effect=fake_bench),
    ):
        sel = select_device("auto", data_dir=tmp_path)
        assert sel.device == "mps"
        assert sel.gpu_step_ms == 2.5
        assert sel.cpu_step_ms == 18.0

def test_low_memory_gpu_falls_back_to_cpu(tmp_path: Path) -> None:
    with (
        patch.object(dev_mod, "get_hardware_signature", return_value=_sig(cuda=True, cuda_name="SmallGPU")),
        patch.object(dev_mod, "_get_free_memory_mb", return_value=512.0),
    ):
        sel = select_device("auto", data_dir=tmp_path)
        assert sel.device == "cpu"
        assert "below the" in sel.reason

def test_unsupported_mps_op_falls_back_to_cpu(tmp_path: Path) -> None:
    with (
        patch.object(dev_mod, "get_hardware_signature", return_value=_sig(mps=True)),
        patch.object(dev_mod, "_get_free_memory_mb", return_value=4096.0),
        patch.object(dev_mod, "probe_gpu_works", return_value=(False, "MPS op unsupported")),
    ):
        sel = select_device("auto", data_dir=tmp_path)
        assert sel.device == "cpu"
        assert "MPS op unsupported" in sel.reason

def test_forced_gpu_failure_raises(tmp_path: Path) -> None:
    with patch.object(dev_mod, "get_hardware_signature", return_value=_sig()):
        with pytest.raises(ForcedGpuError, match="No supported CUDA or Apple Silicon MPS"):
            select_device("gpu", data_dir=tmp_path)

def test_cache_invalidates_on_version_change(tmp_path: Path) -> None:
    with patch.object(dev_mod, "get_hardware_signature", return_value=_sig(torch_version="2.6.0")):
        sel1 = select_device("auto", data_dir=tmp_path)
        assert sel1.from_cache is False

    with patch.object(dev_mod, "get_hardware_signature", return_value=_sig(torch_version="2.7.0")):
        sel2 = select_device("auto", data_dir=tmp_path)
        assert sel2.from_cache is False
