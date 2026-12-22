"""Model specification registry and embedder interface (no weights downloaded)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import torch
import torch.nn.functional as F

ModelRole = Literal["surrogate", "validation", "checkpoint", "held_out"]
ColorOrder = Literal["RGB", "BGR"]

@dataclass(frozen=True)
class ModelSpec:
    """Exact preprocessing and provenance metadata for a face recognition model."""

    name: str
    role: ModelRole
    input_size: tuple[int, int]
    color_order: ColorOrder
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    embedding_dim: int
    requires_keypoints: bool = False
    repo_or_source: str = ""
    licence_note: str = ""

MODEL_REGISTRY: dict[str, ModelSpec] = {
    "facenet_vggface2": ModelSpec(
        name="facenet_vggface2",
        role="surrogate",
        input_size=(160, 160),
        color_order="RGB",
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        embedding_dim=512,
        repo_or_source="timesler/facenet-pytorch",
        licence_note="MIT code; VGGFace2 non-commercial data terms",
    ),
    "arcface_w600k_r50": ModelSpec(
        name="arcface_w600k_r50",
        role="surrogate",
        input_size=(112, 112),
        color_order="BGR",
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        embedding_dim=512,
        repo_or_source="deepinsight/insightface",
        licence_note="MIT code; InsightFace weights non-commercial research only",
    ),
    "adaface_ir18_webface4m": ModelSpec(
        name="adaface_ir18_webface4m",
        role="surrogate",
        input_size=(112, 112),
        color_order="BGR",
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        embedding_dim=512,
        repo_or_source="mk-minchul/AdaFace",
        licence_note="MIT code; non-commercial research weights (MSU commercial terms)",
    ),
    "adaface_ir50_webface4m": ModelSpec(
        name="adaface_ir50_webface4m",
        role="surrogate",
        input_size=(112, 112),
        color_order="BGR",
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        embedding_dim=512,
        repo_or_source="mk-minchul/AdaFace",
        licence_note="MIT code; non-commercial research weights (MSU commercial terms)",
    ),
    "curricularface_ir101": ModelSpec(
        name="curricularface_ir101",
        role="validation",
        input_size=(112, 112),
        color_order="RGB",
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        embedding_dim=512,
        repo_or_source="HuangYG123/CurricularFace",
        licence_note="MIT code; MS1MV2 non-commercial data terms",
    ),
    "sface_2021dec": ModelSpec(
        name="sface_2021dec",
        role="checkpoint",
        input_size=(112, 112),
        color_order="BGR",
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        embedding_dim=128,
        repo_or_source="opencv/opencv_zoo",
        licence_note="Apache-2.0; training dataset for this ONNX file unconfirmed",
    ),
    "ghostfacenet_v2": ModelSpec(
        name="ghostfacenet_v2",
        role="held_out",
        input_size=(112, 112),
        color_order="RGB",
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        embedding_dim=512,
        repo_or_source="HamadYA/GhostFaceNets",
        licence_note="MIT code; MS1MV3 data terms; isolate or convert to ONNX",
    ),
    "cvlface_adaface_vit_base_kprpe": ModelSpec(
        name="cvlface_adaface_vit_base_kprpe",
        role="held_out",
        input_size=(112, 112),
        color_order="RGB",
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        embedding_dim=512,
        requires_keypoints=True,
        repo_or_source="minchul/cvlface_adaface_vit_base_kprpe_webface4m",
        licence_note="MIT model card; WebFace4M data terms; pin revision & review code",
    ),
}

def preprocess_for_spec(aligned_rgb_nchw: torch.Tensor, spec: ModelSpec) -> torch.Tensor:
    """Resize, reorder channels (RGB/BGR), and normalize [0, 1] tensor per ModelSpec."""
    x = aligned_rgb_nchw
    if tuple(x.shape[-2:]) != spec.input_size:
        x = F.interpolate(x, size=spec.input_size, mode="bilinear", align_corners=False)
    if spec.color_order == "BGR":
        x = x[:, [2, 1, 0], :, :]
    mean = torch.tensor(spec.mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(spec.std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std

class FaceEmbedder(Protocol):
    """Protocol for differentiable or inference-only face embedders."""

    @property
    def spec(self) -> ModelSpec:
        ...

    def embed(self, aligned_rgb_nchw: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized embedding of shape (N, embedding_dim)."""
        ...
