"""Tests for detector interface, differentiable 5-pt alignment, and gradient checks."""

from __future__ import annotations

import numpy as np
import torch

from blinkme.core.detect import (
    SyntheticFaceDetector,
    align_face_differentiable,
    map_aligned_delta_to_full_image,
)

def test_synthetic_detector_and_alignment_shape() -> None:
    img_u8 = np.zeros((256, 256, 3), dtype=np.uint8)
    dets = SyntheticFaceDetector().detect(img_u8)
    assert len(dets) == 1
    assert dets[0].landmarks_5pt.shape == (5, 2)

    t = torch.rand(1, 3, 256, 256, dtype=torch.float32)
    aligned = align_face_differentiable(t, dets[0].landmarks_5pt, output_size=(112, 112))
    assert aligned.shape == (1, 3, 112, 112)

def test_alignment_numerical_gradient_check() -> None:
    img = torch.rand(1, 3, 32, 32, dtype=torch.float64, requires_grad=True)
    lms = np.array(
        [[11.0, 13.0], [21.0, 13.0], [16.0, 18.0], [12.0, 24.0], [20.0, 24.0]],
        dtype=np.float32,
    )

    def fn(x: torch.Tensor) -> torch.Tensor:
        return align_face_differentiable(x, lms, output_size=(16, 16))

    assert torch.autograd.gradcheck(fn, (img,), eps=1e-6, atol=1e-4)

def test_inverse_mapping_enforces_linf_and_preserves_background() -> None:
    orig = torch.full((1, 3, 256, 256), 0.5, dtype=torch.float32)
    lms = np.array(
        [[112.0, 114.0], [144.0, 114.0], [128.0, 130.0], [115.0, 146.0], [141.0, 146.0]],
        dtype=np.float32,
    )

    eps = 8.0 / 255.0
    raw_delta = torch.full((1, 3, 112, 112), 0.25, dtype=torch.float32, requires_grad=True)
    cloaked = map_aligned_delta_to_full_image(orig, raw_delta, lms, eps=eps, feather_px=6)

    diff = (cloaked - orig).abs()
    assert float(diff.max().item()) <= eps + 1e-6
    assert float(diff[0, :, 0:10, 0:10].max().item()) == 0.0

    cloaked.sum().backward()
    assert raw_delta.grad is not None
    assert float(raw_delta.grad.abs().sum().item()) > 0.0
