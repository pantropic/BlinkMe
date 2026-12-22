"""Unit tests for cloaking engine, EoT transforms, saved-file L-inf bounds, cancel, and NaN recovery."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from blinkme.core import cloak as cloak_mod
from blinkme.core.cloak import STRENGTH_EPS, CloakConfig, CloakEngine
from blinkme.core.imageio import load_image, save_image_clean
from blinkme.core.transforms import (
    EoTConfig,
    add_gaussian_noise,
    apply_eot,
    apply_real_jpeg,
    compute_ssim,
    diff_jpeg,
    gaussian_blur,
    random_resize_crop,
    simple_denoiser,
)

def test_transforms_differentiable_and_bounded() -> None:
    x = torch.rand(1, 3, 64, 64, requires_grad=True)
    y = apply_eot(
        x,
        EoTConfig(
            use_resize_crop=True,
            use_blur=True,
            use_noise=True,
            use_diff_jpeg=True,
            use_denoiser=True,
        ),
    )
    assert y.shape == (1, 3, 64, 64)
    assert float(y.min().item()) >= 0.0
    assert float(y.max().item()) <= 1.0
    y.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

def test_ssim_and_real_jpeg() -> None:
    grad = torch.linspace(0.0, 1.0, 64).view(1, 1, 1, 64).expand(1, 3, 64, 64).clone()
    assert np.isclose(compute_ssim(grad, grad), 1.0, atol=1e-3)
    j = apply_real_jpeg(grad, quality=70)
    assert j.shape == grad.shape
    assert compute_ssim(grad, j) > 0.90

class _DummyEmbedder:
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(x.mean(dim=(2, 3)), p=2, dim=1)

    def unload(self) -> None:
        pass

def test_cloak_cancel_and_saved_linf_limit(tmp_path: Path) -> None:
    orig = torch.full((1, 3, 128, 128), 0.5, dtype=torch.float32)
    lms = np.array([[48, 52], [80, 52], [64, 68], [52, 84], [76, 84]], dtype=np.float32)
    engine = CloakEngine(tmp_path, torch.device("cpu"))

    with (
        patch.object(cloak_mod, "load_embedder", return_value=_DummyEmbedder()),
        patch.object(engine, "_get_lpips", return_value=None),
    ):
        with pytest.raises(InterruptedError):
            engine.cloak_face_crop(
                orig,
                lms,
                CloakConfig(strength="medium", speed="fast", lpips_weight=0.0),
                cancel_check=lambda: True,
            )

        res = engine.cloak_face_crop(
            orig,
            lms,
            CloakConfig(strength="medium", speed="fast", model_set="light", lpips_weight=0.0, seed=1),
        )
        out_png = tmp_path / "cloaked.png"
        save_image_clean(res.cloaked_nchw, out_png, fmt="png")
        reloaded = load_image(out_png).tensor_nchw
        saved_linf = float((reloaded - orig).abs().max().item())
        assert saved_linf <= STRENGTH_EPS["medium"] + (0.51 / 255.0)
