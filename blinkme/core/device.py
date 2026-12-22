"""Centralized device detection, benchmarking, caching, and CPU fallback."""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from blinkme import __version__
from blinkme.settings import DevicePreference, get_data_dir

DeviceKind = Literal["cuda", "mps", "cpu"]

DEFAULT_MIN_FREE_MEM_MB = 1536.0
CACHE_FILENAME = "device_cache.json"

class ForcedGpuError(RuntimeError):
    """Raised when the user forced GPU mode, but GPU is unavailable or failed."""

@dataclass(frozen=True)
class HardwareSignature:
    """Fingerprint used to invalidate cached device benchmarks."""

    os_name: str
    machine: str
    torch_version: str
    app_version: str
    cuda_available: bool
    cuda_device_name: str
    cuda_driver: str
    mps_available: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass
class DeviceSelection:
    """Result of device selection and benchmarking."""

    device: DeviceKind
    reason: str
    from_cache: bool
    cpu_step_ms: float | None = None
    gpu_step_ms: float | None = None
    free_memory_mb: float | None = None
    gpu_name: str = ""
    cpu_threads: int = 1
    dtype_note: str = "float32 on CPU"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, from_cache: bool = True) -> DeviceSelection:
        return cls(
            device=data["device"],
            reason=data["reason"],
            from_cache=from_cache,
            cpu_step_ms=data.get("cpu_step_ms"),
            gpu_step_ms=data.get("gpu_step_ms"),
            free_memory_mb=data.get("free_memory_mb"),
            gpu_name=data.get("gpu_name", ""),
            cpu_threads=int(data.get("cpu_threads", 1)),
            dtype_note=data.get("dtype_note", "float32 on CPU"),
        )

def configure_cpu_runtime() -> int:
    """Configure CPU to use float32 and leave at least one core free."""
    total_cores = os.cpu_count() or 2
    threads = max(1, total_cores - 1)
    torch.set_num_threads(threads)
    torch.set_default_dtype(torch.float32)
    return threads

def _is_mps_available() -> bool:
    mps_backend = getattr(torch.backends, "mps", None)
    return bool(mps_backend is not None and mps_backend.is_available())

def _get_free_memory_mb(kind: DeviceKind) -> float | None:
    if kind == "cuda" and torch.cuda.is_available():
        try:
            free_bytes, _total_bytes = torch.cuda.mem_get_info()
            return round(free_bytes / (1024 * 1024), 1)
        except Exception:
            props = torch.cuda.get_device_properties(0)
            return round(props.total_memory / (1024 * 1024), 1)
    if kind == "mps" and _is_mps_available():
        try:
            if hasattr(torch.mps, "recommended_max_memory"):
                rec = torch.mps.recommended_max_memory()
                alloc = torch.mps.current_allocated_memory() if hasattr(torch.mps, "current_allocated_memory") else 0
                return round(max(0, rec - alloc) / (1024 * 1024), 1)
        except Exception:
            return None
    return None

def get_hardware_signature() -> HardwareSignature:
    """Collect current hardware, driver, PyTorch, and app version fingerprint."""
    cuda_ok = torch.cuda.is_available()
    cuda_name = ""
    cuda_driver = ""
    if cuda_ok:
        try:
            cuda_name = torch.cuda.get_device_name(0)
        except Exception:
            cuda_name = "unknown-cuda"
        cuda_driver = str(getattr(torch.version, "cuda", "") or "")

    return HardwareSignature(
        os_name=platform.system(),
        machine=platform.machine(),
        torch_version=torch.__version__,
        app_version=__version__,
        cuda_available=cuda_ok,
        cuda_device_name=cuda_name,
        cuda_driver=cuda_driver,
        mps_available=_is_mps_available(),
    )

def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()

class _ProbeNet(nn.Module):
    """Lightweight CNN mimicking face-embedding forward/backward workload."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 128),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=1)

def probe_gpu_works(kind: DeviceKind) -> tuple[bool, str]:
    """Run a small forward + backward pass to verify the GPU works."""
    if kind == "cpu":
        return True, "CPU ready"
    try:
        dev = torch.device(kind)
        model = _ProbeNet().to(dev)
        x = torch.randn(1, 3, 112, 112, device=dev, requires_grad=True)
        target = F.normalize(torch.randn(1, 128, device=dev), dim=1)
        emb = model(x)
        loss = (emb * target).sum()
        loss.backward()
        _sync_device(dev)
        if x.grad is None or not torch.isfinite(x.grad).all():
            return False, f"{kind.upper()} produced non-finite gradients"
        return True, f"{kind.upper()} forward/backward check passed"
    except Exception as exc:
        return False, f"{kind.upper()} check failed: {exc}"

def benchmark_cloaking_step(kind: DeviceKind, *, warmup: int = 2, steps: int = 6) -> float:
    """Benchmark average milliseconds per cloaking-like PGD step on `kind`."""
    dev = torch.device(kind)
    model = _ProbeNet().to(dev)
    model.eval()
    base = torch.rand(1, 3, 112, 112, device=dev)
    delta = torch.zeros_like(base, requires_grad=True)
    target = F.normalize(torch.randn(1, 128, device=dev), dim=1)

    def one_step() -> None:
        if delta.grad is not None:
            delta.grad.zero_()
        emb = model((base + delta).clamp(0.0, 1.0))
        loss = (emb * target).sum()
        loss.backward()
        with torch.no_grad():
            delta.add_(-0.01 * delta.grad.sign()).clamp_(-8 / 255, 8 / 255)

    for _ in range(warmup):
        one_step()
    _sync_device(dev)

    t0 = time.perf_counter()
    for _ in range(steps):
        one_step()
    _sync_device(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / max(1, steps), 2)

def _load_cache(cache_path: Path, signature: HardwareSignature, preference: DevicePreference) -> DeviceSelection | None:
    if not cache_path.exists():
        return None
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("signature") != signature.to_dict():
            return None
        if payload.get("preference") != preference:
            return None
        return DeviceSelection.from_dict(payload["selection"], from_cache=True)
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return None

def _save_cache(
    cache_path: Path,
    signature: HardwareSignature,
    preference: DevicePreference,
    selection: DeviceSelection,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "signature": signature.to_dict(),
        "preference": preference,
        "selection": selection.to_dict(),
    }
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

def select_device(
    preference: DevicePreference = "auto",
    *,
    force_retest: bool = False,
    min_free_memory_mb: float = DEFAULT_MIN_FREE_MEM_MB,
    data_dir: Path | None = None,
) -> DeviceSelection:
    """Detect, verify, benchmark, and select the best compute device.

    All device selection in BlinkMe must go through this function.
    """
    threads = configure_cpu_runtime()
    root = data_dir or get_data_dir()
    cache_path = root / CACHE_FILENAME
    sig = get_hardware_signature()

    if not force_retest:
        cached = _load_cache(cache_path, sig, preference)
        if cached is not None:
            return cached

    if preference == "cpu":
        cpu_ms = benchmark_cloaking_step("cpu")
        sel = DeviceSelection(
            device="cpu",
            reason=f"CPU selected by user preference ({threads} threads, float32).",
            from_cache=False,
            cpu_step_ms=cpu_ms,
            cpu_threads=threads,
        )
        _save_cache(cache_path, sig, preference, sel)
        return sel

    candidate_gpu: DeviceKind | None = None
    gpu_name = ""
    if sig.cuda_available:
        candidate_gpu = "cuda"
        gpu_name = sig.cuda_device_name
    elif sig.mps_available:
        candidate_gpu = "mps"
        gpu_name = "Apple Silicon MPS"

    if candidate_gpu is None:
        if preference == "gpu":
            raise ForcedGpuError("No supported CUDA or Apple Silicon MPS GPU was detected.")
        cpu_ms = benchmark_cloaking_step("cpu")
        sel = DeviceSelection(
            device="cpu",
            reason=f"No CUDA or MPS GPU detected; using CPU ({threads} threads, float32).",
            from_cache=False,
            cpu_step_ms=cpu_ms,
            cpu_threads=threads,
        )
        _save_cache(cache_path, sig, preference, sel)
        return sel

    free_mb = _get_free_memory_mb(candidate_gpu)
    if free_mb is not None and free_mb < min_free_memory_mb:
        msg = (
            f"{gpu_name} has {free_mb:.0f} MB free memory, below the "
            f"{min_free_memory_mb:.0f} MB minimum."
        )
        if preference == "gpu":
            raise ForcedGpuError(msg)
        cpu_ms = benchmark_cloaking_step("cpu")
        sel = DeviceSelection(
            device="cpu",
            reason=f"{msg} Using CPU ({threads} threads, float32).",
            from_cache=False,
            cpu_step_ms=cpu_ms,
            free_memory_mb=free_mb,
            gpu_name=gpu_name,
            cpu_threads=threads,
        )
        _save_cache(cache_path, sig, preference, sel)
        return sel

    ok, probe_msg = probe_gpu_works(candidate_gpu)
    if not ok:
        if preference == "gpu":
            raise ForcedGpuError(probe_msg)
        cpu_ms = benchmark_cloaking_step("cpu")
        sel = DeviceSelection(
            device="cpu",
            reason=f"{probe_msg}. Falling back to CPU ({threads} threads, float32).",
            from_cache=False,
            cpu_step_ms=cpu_ms,
            free_memory_mb=free_mb,
            gpu_name=gpu_name,
            cpu_threads=threads,
        )
        _save_cache(cache_path, sig, preference, sel)
        return sel

    cpu_ms = benchmark_cloaking_step("cpu")
    try:
        gpu_ms = benchmark_cloaking_step(candidate_gpu)
    except Exception as exc:
        if preference == "gpu":
            raise ForcedGpuError(f"{gpu_name} benchmark failed: {exc}") from exc
        sel = DeviceSelection(
            device="cpu",
            reason=f"{gpu_name} benchmark failed ({exc}); using CPU ({threads} threads, float32).",
            from_cache=False,
            cpu_step_ms=cpu_ms,
            free_memory_mb=free_mb,
            gpu_name=gpu_name,
            cpu_threads=threads,
        )
        _save_cache(cache_path, sig, preference, sel)
        return sel

    if preference == "gpu" or gpu_ms < cpu_ms:
        sel = DeviceSelection(
            device=candidate_gpu,
            reason=(
                f"Using {gpu_name} ({gpu_ms:.2f} ms/step vs CPU {cpu_ms:.2f} ms/step"
                + (f", {free_mb:.0f} MB free" if free_mb is not None else "")
                + ")."
            ),
            from_cache=False,
            cpu_step_ms=cpu_ms,
            gpu_step_ms=gpu_ms,
            free_memory_mb=free_mb,
            gpu_name=gpu_name,
            cpu_threads=threads,
            dtype_note=f"float32 on {candidate_gpu.upper()}",
        )
    else:
        sel = DeviceSelection(
            device="cpu",
            reason=(
                f"CPU ({cpu_ms:.2f} ms/step) was faster than {gpu_name} ({gpu_ms:.2f} ms/step); "
                f"using CPU ({threads} threads, float32)."
            ),
            from_cache=False,
            cpu_step_ms=cpu_ms,
            gpu_step_ms=gpu_ms,
            free_memory_mb=free_mb,
            gpu_name=gpu_name,
            cpu_threads=threads,
        )

    _save_cache(cache_path, sig, preference, sel)
    return sel
