"""Low-memory CPU-first momentum PGD cloaking engine with in-loop differentiable alignment."""

from __future__ import annotations

import gc
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import lpips
import numpy as np
import psutil
import torch

from blinkme.core.backbones import load_embedder
from blinkme.core.detect import align_face_differentiable
from blinkme.core.transforms import EoTConfig, apply_eot, compute_ssim

StrengthPreset = Literal["low", "medium", "high"]
SpeedPreset = Literal["fast", "balanced", "thorough"]

STRENGTH_EPS: dict[StrengthPreset, float] = {
    "low": 4.0 / 255.0,
    "medium": 8.0 / 255.0,
    "high": 16.0 / 255.0,
}

SPEED_STEPS: dict[SpeedPreset, int] = {
    "fast": 40,
    "balanced": 100,
    "thorough": 250,
}

MODEL_SETS: dict[str, list[str]] = {
    "light": ["facenet_vggface2", "adaface_ir18_webface4m"],
    "full": ["facenet_vggface2", "arcface_w600k_r50", "adaface_ir50_webface4m"],
}

def get_free_ram_mb() -> float:
    return float(psutil.virtual_memory().available / (1024 * 1024))

def get_process_rss_mb() -> float:
    proc = psutil.Process()
    total = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            total += child.memory_info().rss
        except psutil.Error:
            pass
    return float(total / (1024 * 1024))

def _resolve_lpips_weights_path(net: str = "alex", version: str = "0.1") -> str | None:
    """Resolve lpips linear calibration weights safely in both source and PyInstaller builds."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidate = Path(meipass) / "lpips" / "weights" / f"v{version}" / f"{net}.pth"
        if candidate.exists():
            return str(candidate)
    lpips_file = getattr(lpips, "__file__", None)
    if lpips_file:
        candidate = Path(lpips_file).resolve().parent / "weights" / f"v{version}" / f"{net}.pth"
        if candidate.exists():
            return str(candidate)
    return None

def _feathered_box_mask(h: int, w: int, feather_px: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if feather_px <= 0:
        return torch.ones((1, 1, h, w), device=device, dtype=dtype)
    ys = torch.arange(h, device=device, dtype=dtype)
    xs = torch.arange(w, device=device, dtype=dtype)
    wy = (torch.minimum(ys, (h - 1) - ys) / float(feather_px)).clamp(0.0, 1.0).unsqueeze(1)
    wx = (torch.minimum(xs, (w - 1) - xs) / float(feather_px)).clamp(0.0, 1.0).unsqueeze(0)
    return (wy * wx).unsqueeze(0).unsqueeze(0)

@dataclass
class CloakConfig:
    """Configuration for cloaking a single face."""

    strength: StrengthPreset = "medium"
    speed: SpeedPreset = "balanced"
    model_set: Literal["light", "full"] = "full"
    rotate_models: bool = False
    block_steps: int = 10
    lpips_weight: float = 0.05
    lpips_every: int = 4
    ortho_weight: float = 0.0
    momentum: float = 0.9
    step_size_ratio: float = 0.125
    use_channels_last: bool = False
    early_stop_patience: int = 0
    early_stop_tol: float = 1e-3
    eot: EoTConfig = field(default_factory=EoTConfig)
    seed: int | None = None

@dataclass
class CloakResult:
    """Result of cloaking a single face or image."""

    cloaked_nchw: torch.Tensor
    aligned_cloaked_nchw: torch.Tensor
    steps_run: int
    elapsed_s: float
    sec_per_step: float
    peak_rss_mb: float
    lpips_score: float
    ssim_score: float
    max_linf_pixel: float
    low_ram_warning: bool

def apply_solid_cover(
    orig_full_nchw: torch.Tensor,
    bbox_xyxy: tuple[float, float, float, float],
) -> torch.Tensor:
    """Cover a detected face bounding box with a solid dark rectangle."""
    _, _, h, w = orig_full_nchw.shape
    x1 = max(0, int(round(bbox_xyxy[0])))
    y1 = max(0, int(round(bbox_xyxy[1])))
    x2 = min(w, int(round(bbox_xyxy[2])))
    y2 = min(h, int(round(bbox_xyxy[3])))
    out = orig_full_nchw.cpu().clone()
    out[:, :, y1:y2, x1:x2] = 0.08
    return out

class CloakEngine:
    """Runs low-memory PGD cloaking on face-box crops with in-loop differentiable alignment."""

    def __init__(self, models_dir: Path, device: torch.device = torch.device("cpu")) -> None:
        self._models_dir = models_dir
        self._device = device
        self._lpips_fn: lpips.LPIPS | None = None

    def _get_lpips(self) -> lpips.LPIPS:
        if self._lpips_fn is None:
            model_path = _resolve_lpips_weights_path(net="alex", version="0.1")
            fn = lpips.LPIPS(net="alex", model_path=model_path, verbose=False).to(self._device).eval()
            for p in fn.parameters():
                p.requires_grad_(False)
            self._lpips_fn = fn
        return self._lpips_fn

    def unload_lpips(self) -> None:
        if self._lpips_fn is not None:
            del self._lpips_fn
            self._lpips_fn = None
            gc.collect()

    def cloak_face_crop(
        self,
        orig_full_nchw: torch.Tensor,
        landmarks_5pt: np.ndarray,
        config: CloakConfig,
        *,
        cancel_check: Callable[[], bool] | None = None,
        progress_cb: Callable[[int, int, float, float], None] | None = None,
    ) -> CloakResult:
        """Optimize perturbation on face-box crop with differentiable alignment inside PGD."""
        eps = STRENGTH_EPS[config.strength]
        steps = SPEED_STEPS[config.speed]
        alpha = eps * config.step_size_ratio
        surrogate_names = MODEL_SETS[config.model_set]

        free_mb = get_free_ram_mb()
        low_ram_warning = free_mb < 450.0
        peak_rss = get_process_rss_mb()

        _, _, full_h, full_w = orig_full_nchw.shape
        xs = landmarks_5pt[:, 0]
        ys = landmarks_5pt[:, 1]
        cx, cy = float(xs.mean()), float(ys.mean())
        span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), 40.0)
        half = int(round(span * 1.45))
        x1 = max(0, int(round(cx)) - half)
        y1 = max(0, int(round(cy)) - half)
        x2 = min(full_w, int(round(cx)) + half)
        y2 = min(full_h, int(round(cy)) + half)
        if (x2 - x1) < 16 or (y2 - y1) < 16:
            raise ValueError("Detected face crop is too small or outside the image bounds.")

        box_orig = orig_full_nchw[:, :, y1:y2, x1:x2].to(self._device).detach()
        local_lms = landmarks_5pt.copy()
        local_lms[:, 0] -= float(x1)
        local_lms[:, 1] -= float(y1)
        bh, bw = box_orig.shape[2], box_orig.shape[3]
        feather_px = max(4, min(12, min(bh, bw) // 12))
        box_mask = _feathered_box_mask(bh, bw, feather_px, self._device, box_orig.dtype)

        with torch.no_grad():
            aligned_orig = align_face_differentiable(box_orig, local_lms, output_size=(112, 112)).detach()

        orig_embs: dict[str, torch.Tensor] = {}
        loaded_models: dict[str, object] = {}
        use_rotation = config.rotate_models or low_ram_warning

        if not use_rotation:
            for name in surrogate_names:
                emb = load_embedder(name, self._models_dir, self._device)
                with torch.no_grad():
                    orig_embs[name] = emb.embed(aligned_orig).detach()
                loaded_models[name] = emb
                peak_rss = max(peak_rss, get_process_rss_mb())
        else:
            for name in surrogate_names:
                emb = load_embedder(name, self._models_dir, self._device)
                with torch.no_grad():
                    orig_embs[name] = emb.embed(aligned_orig).detach()
                peak_rss = max(peak_rss, get_process_rss_mb())
                emb.unload()

        rng = torch.Generator(device="cpu")
        if config.seed is not None:
            rng.manual_seed(config.seed)
        else:
            rng.seed()

        delta = torch.empty_like(box_orig).uniform_(-eps, eps, generator=rng).to(self._device)
        delta.requires_grad_(True)
        momentum_buf = torch.zeros_like(box_orig)

        ckpt_delta = delta.detach().cpu().clone()
        ckpt_mom = momentum_buf.cpu().clone()

        lpips_fn = self._get_lpips() if config.lpips_weight > 0 else None
        steps_run = 0
        t0 = time.perf_counter()
        active_rotated_name: str | None = None
        active_rotated_model: object | None = None

        try:
            for step in range(steps):
                if cancel_check and cancel_check():
                    raise InterruptedError("Cloaking cancelled by user.")

                if use_rotation:
                    block_idx = (step // max(1, config.block_steps)) % len(surrogate_names)
                    target_name = surrogate_names[block_idx]
                    if active_rotated_name != target_name:
                        if active_rotated_model is not None:
                            active_rotated_model.unload()  # type: ignore[attr-defined]
                            active_rotated_model = None
                            gc.collect()
                        active_rotated_model = load_embedder(target_name, self._models_dir, self._device)
                        active_rotated_name = target_name
                    active_names = [target_name]
                else:
                    active_names = surrogate_names

                grad_accum = torch.zeros_like(delta)
                step_failed = False

                for name in active_names:
                    emb = (
                        active_rotated_model
                        if use_rotation and active_rotated_model is not None
                        else loaded_models[name]
                    )
                    if delta.grad is not None:
                        delta.grad.zero_()

                    adv_box = (box_orig + delta * box_mask).clamp(0.0, 1.0)
                    aligned_adv = align_face_differentiable(adv_box, local_lms, output_size=(112, 112))
                    eot_crop = apply_eot(aligned_adv, config.eot)
                    adv_emb = emb.embed(eot_crop)  # type: ignore[attr-defined]
                    loss = (adv_emb * orig_embs[name]).sum(dim=1).mean()

                    if lpips_fn is not None and (step % max(1, config.lpips_every) == 0):
                        lp = lpips_fn(aligned_adv * 2.0 - 1.0, aligned_orig * 2.0 - 1.0).mean()
                        loss = loss + config.lpips_weight * lp

                    loss.backward()
                    if delta.grad is None or not torch.isfinite(delta.grad).all():
                        with torch.no_grad():
                            delta.copy_(ckpt_delta.to(self._device))
                            momentum_buf.copy_(ckpt_mom.to(self._device))
                        step_failed = True
                        break

                    g = delta.grad.detach()
                    grad_accum = grad_accum + g / (g.abs().mean() + 1e-8)
                    peak_rss = max(peak_rss, get_process_rss_mb())

                if step_failed:
                    continue

                with torch.no_grad():
                    grad_avg = grad_accum / max(1, len(active_names))
                    momentum_buf.mul_(config.momentum).add_(grad_avg)
                    delta.sub_(alpha * momentum_buf.sign())
                    delta.clamp_(-eps, eps)
                    delta.copy_((box_orig + delta).clamp(0.0, 1.0) - box_orig)

                steps_run = step + 1
                if steps_run % 10 == 0:
                    ckpt_delta = delta.detach().cpu().clone()
                    ckpt_mom = momentum_buf.cpu().clone()
                if progress_cb is not None:
                    elapsed_now = time.perf_counter() - t0
                    eta = (elapsed_now / steps_run) * (steps - steps_run)
                    progress_cb(steps_run, steps, eta, max(peak_rss, get_process_rss_mb()))
        finally:
            if active_rotated_model is not None:
                active_rotated_model.unload()  # type: ignore[attr-defined]
            for emb in loaded_models.values():
                emb.unload()  # type: ignore[attr-defined]
            loaded_models.clear()
            gc.collect()

        elapsed = time.perf_counter() - t0
        with torch.no_grad():
            adv_box_final = (box_orig + delta.detach() * box_mask).clamp(0.0, 1.0).cpu()
            cloaked_full = orig_full_nchw.cpu().clone()
            cloaked_full[:, :, y1:y2, x1:x2] = adv_box_final
            max_u8_step = int(round(eps * 255.0))
            orig_u8 = torch.round(orig_full_nchw.cpu() * 255.0)
            cloak_u8 = torch.round(cloaked_full * 255.0)
            diff_u8 = (cloak_u8 - orig_u8).clamp(-max_u8_step, max_u8_step)
            cloaked_full = (orig_u8 + diff_u8).clamp(0.0, 255.0) / 255.0
            aligned_cloaked = align_face_differentiable(adv_box_final, local_lms, output_size=(112, 112))
            lp_val = (
                float(lpips_fn(aligned_cloaked * 2.0 - 1.0, aligned_orig.cpu() * 2.0 - 1.0).mean().item())
                if lpips_fn is not None
                else 0.0
            )
            ssim_val = compute_ssim(aligned_cloaked, aligned_orig.cpu())
            max_linf = float((cloaked_full - orig_full_nchw.cpu()).abs().max().item())

        return CloakResult(
            cloaked_nchw=cloaked_full,
            aligned_cloaked_nchw=aligned_cloaked,
            steps_run=steps_run,
            elapsed_s=round(elapsed, 2),
            sec_per_step=round(elapsed / max(1, steps_run), 4),
            peak_rss_mb=round(max(peak_rss, get_process_rss_mb()), 1),
            lpips_score=round(lp_val, 4),
            ssim_score=round(ssim_val, 4),
            max_linf_pixel=round(max_linf, 6),
            low_ram_warning=low_ram_warning,
        )
