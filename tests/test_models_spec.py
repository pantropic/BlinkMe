"""Tests for model specification registry and preprocessing."""

from __future__ import annotations

import torch

from blinkme.core.models import MODEL_REGISTRY, preprocess_for_spec

def test_registry_specs_and_color_orders() -> None:
    assert MODEL_REGISTRY["adaface_ir50_webface4m"].color_order == "BGR"
    assert MODEL_REGISTRY["arcface_w600k_r50"].color_order == "BGR"
    assert MODEL_REGISTRY["sface_2021dec"].color_order == "BGR"
    assert MODEL_REGISTRY["facenet_vggface2"].input_size == (160, 160)
    assert MODEL_REGISTRY["facenet_vggface2"].color_order == "RGB"
    assert MODEL_REGISTRY["cvlface_adaface_vit_base_kprpe"].requires_keypoints is True
    assert MODEL_REGISTRY["ghostfacenet_v2"].role == "held_out"

def test_preprocess_bgr_and_scaling() -> None:
    rgb = torch.zeros(1, 3, 112, 112, dtype=torch.float32)
    rgb[:, 0, :, :] = 1.0

    bgr_spec = MODEL_REGISTRY["adaface_ir50_webface4m"]
    out = preprocess_for_spec(rgb, bgr_spec)
    assert out.shape == (1, 3, 112, 112)
    assert torch.allclose(out[:, 0], torch.tensor(-1.0))
    assert torch.allclose(out[:, 2], torch.tensor(1.0))

    facenet_spec = MODEL_REGISTRY["facenet_vggface2"]
    out_fn = preprocess_for_spec(rgb, facenet_spec)
    assert out_fn.shape == (1, 3, 160, 160)
