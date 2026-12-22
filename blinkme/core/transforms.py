"""Differentiable EoT transforms, real JPEG evaluation helper, and SSIM."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

@dataclass(frozen=True)
class EoTConfig:
    """Controls which transforms are active during PGD optimization."""

    use_resize_crop: bool = False
    use_blur: bool = False
    use_noise: bool = False
    use_diff_jpeg: bool = False
    use_denoiser: bool = False
    jpeg_min_q: int = 50
    jpeg_max_q: int = 95

def random_resize_crop(x: torch.Tensor, scale_range: tuple[float, float] = (0.9, 1.08)) -> torch.Tensor:
    """Randomly rescale and pad/crop back to (H, W) differentiably."""
    _, _, h, w = x.shape
    s = float(torch.empty(1).uniform_(scale_range[0], scale_range[1]).item())
    nh = max(8, int(round(h * s)))
    nw = max(8, int(round(w * s)))
    resized = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
    if nh >= h and nw >= w:
        top = (nh - h) // 2
        left = (nw - w) // 2
        return resized[:, :, top : top + h, left : left + w]
    pad_h = max(0, h - nh)
    pad_w = max(0, w - nw)
    padded = F.pad(
        resized,
        (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2),
        mode="replicate",
    )
    return padded[:, :, :h, :w]

def gaussian_blur(x: torch.Tensor, sigma: float = 0.7) -> torch.Tensor:
    """Differentiable 3x3 Gaussian blur."""
    coords = torch.tensor([-1.0, 0.0, 1.0], device=x.device, dtype=x.dtype)
    g1d = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g1d = g1d / g1d.sum()
    kernel = (g1d[:, None] * g1d[None, :]).view(1, 1, 3, 3).repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(x, kernel, padding=1, groups=x.shape[1])

def add_gaussian_noise(x: torch.Tensor, std: float = 0.015) -> torch.Tensor:
    return (x + torch.randn_like(x) * std).clamp(0.0, 1.0)

def simple_denoiser(x: torch.Tensor) -> torch.Tensor:
    """Differentiable 3x3 spatial smoothing proxy for simple denoisers."""
    return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)

def _dct_matrix(n: int = 8, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    mat = torch.zeros((n, n), device=device, dtype=dtype)
    for k in range(n):
        alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            mat[k, i] = alpha * math.cos(math.pi * (2 * i + 1) * k / (2 * n))
    return mat

_LUMA_Q = torch.tensor(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=torch.float32,
)

def diff_jpeg(x: torch.Tensor, quality: int = 75) -> torch.Tensor:
    """Differentiable block-DCT JPEG approximation with straight-through rounding."""
    b, c, h, w = x.shape
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    xp = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") * 255.0 - 128.0
    _, _, hp, wp = xp.shape

    scale = 5000.0 / quality if quality < 50 else 200.0 - 2.0 * quality
    q_table = torch.clamp((_LUMA_Q.to(x.device, x.dtype) * scale + 50.0) / 100.0, min=1.0)
    dct_m = _dct_matrix(8, device=x.device, dtype=x.dtype)

    blocks = xp.unfold(2, 8, 8).unfold(3, 8, 8)
    coeffs = dct_m @ blocks @ dct_m.T
    q_coeffs = coeffs / q_table
    q_round = q_coeffs + (torch.round(q_coeffs) - q_coeffs).detach()
    recon_blocks = dct_m.T @ (q_round * q_table) @ dct_m

    recon = recon_blocks.permute(0, 1, 2, 4, 3, 5).contiguous().view(b, c, hp, wp)
    return ((recon[:, :, :h, :w] + 128.0) / 255.0).clamp(0.0, 1.0)

def apply_eot(x: torch.Tensor, cfg: EoTConfig) -> torch.Tensor:
    """Apply enabled EoT transforms differentiably."""
    out = x
    if cfg.use_resize_crop:
        out = random_resize_crop(out)
    if cfg.use_blur and float(torch.rand(1).item()) < 0.5:
        out = gaussian_blur(out)
    if cfg.use_noise:
        out = add_gaussian_noise(out)
    if cfg.use_diff_jpeg:
        q = int(torch.randint(cfg.jpeg_min_q, cfg.jpeg_max_q + 1, (1,)).item())
        out = diff_jpeg(out, quality=q)
    if cfg.use_denoiser and float(torch.rand(1).item()) < 0.5:
        out = simple_denoiser(out)
    return out

def apply_real_jpeg(tensor_nchw: torch.Tensor, quality: int = 70) -> torch.Tensor:
    """Encode and decode through real PIL JPEG for honest evaluation."""
    arr = np.rint(tensor_nchw.detach().clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(
        np.uint8
    )
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as im:
        out = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(out).permute(2, 0, 1).unsqueeze(0)

def compute_ssim(x: torch.Tensor, y: torch.Tensor) -> float:
    """Compute mean SSIM over [0, 1] NCHW tensors."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.avg_pool2d(x, 7, 1, 3)
    mu_y = F.avg_pool2d(y, 7, 1, 3)
    sigma_x = F.avg_pool2d(x * x, 7, 1, 3) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, 7, 1, 3) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, 7, 1, 3) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float((num / (den + 1e-8)).mean().item())
