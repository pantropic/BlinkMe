"""PyTorch and ONNX face recognition backbones & single-model loader."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Sequence

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx2torch import convert as onnx_to_torch
from safetensors.torch import load_file

from blinkme.core.models import MODEL_REGISTRY, ModelSpec, preprocess_for_spec

class SEModule(nn.Module):
    """Squeeze-and-Excitation block used in face.evoLVe IR-SE / AdaFace / CurricularFace."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1, padding=0, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1, padding=0, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        module_input = x
        x = self.avg_pool(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return module_input * x

class BottleneckIRSE(nn.Module):
    """Improved Residual Unit with optional SE (face.evoLVe / AdaFace architecture)."""

    def __init__(
        self,
        in_channel: int,
        depth: int,
        stride: int,
        *,
        use_se: bool = True,
        extra_bn: bool = True,
    ) -> None:
        super().__init__()
        if in_channel == depth:
            self.shortcut_layer: nn.Module = nn.MaxPool2d(1, stride)
        else:
            self.shortcut_layer = nn.Sequential(
                nn.Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                nn.BatchNorm2d(depth),
            )
        layers: list[nn.Module] = [
            nn.BatchNorm2d(in_channel),
            nn.Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
        ]
        if extra_bn:
            layers.append(nn.BatchNorm2d(depth))
        layers.extend([
            nn.PReLU(depth),
            nn.Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            nn.BatchNorm2d(depth),
        ])
        if use_se:
            layers.append(SEModule(depth, 16))
        self.res_layer = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res_layer(x) + self.shortcut_layer(x)

def _get_blocks(num_layers: int) -> list[tuple[int, int, int]]:
    if num_layers == 18:
        return [(64, 64, 2), (64, 128, 2), (128, 256, 2), (256, 512, 2)]
    if num_layers == 50:
        return [(64, 64, 3), (64, 128, 4), (128, 256, 14), (256, 512, 3)]
    if num_layers == 101:
        return [(64, 64, 3), (64, 128, 13), (128, 256, 30), (256, 512, 3)]
    raise ValueError(f"Unsupported IR depth: {num_layers}")

class IRBackbone(nn.Module):
    """face.evoLVe IR / IR-SE backbone compatible with AdaFace & CurricularFace."""

    def __init__(self, num_layers: int, *, use_se: bool = False, extra_bn: bool = True) -> None:
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Conv2d(3, 64, (3, 3), 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64),
        )
        modules: list[nn.Module] = []
        for in_ch, out_ch, num_units in _get_blocks(num_layers):
            for u in range(num_units):
                stride = 2 if u == 0 else 1
                ch_in = in_ch if u == 0 else out_ch
                modules.append(BottleneckIRSE(ch_in, out_ch, stride, use_se=use_se, extra_bn=extra_bn))
        self.body = nn.Sequential(*modules)
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.Dropout(0.4),
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 512),
            nn.BatchNorm1d(512, affine=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_layer(x)
        x = self.body(x)
        x = self.output_layer(x)
        return F.normalize(x, p=2, dim=1)

class TorchFaceEmbedder:
    """Differentiable PyTorch face embedder with frozen weights."""

    def __init__(self, spec: ModelSpec, module: nn.Module, device: torch.device) -> None:
        self._spec = spec
        self._module = module.to(device).eval()
        for p in self._module.parameters():
            p.requires_grad_(False)
        self._device = device

    @property
    def spec(self) -> ModelSpec:
        return self._spec

    def embed(self, aligned_rgb_nchw: torch.Tensor) -> torch.Tensor:
        x = preprocess_for_spec(aligned_rgb_nchw.to(self._device), self._spec)
        out = self._module(x)
        return F.normalize(out, p=2, dim=1)

    def unload(self) -> None:
        del self._module
        gc.collect()

class SFaceOnnxEmbedder:
    """Inference-only ONNX embedder for SFace."""

    def __init__(self, spec: ModelSpec, model_path: Path) -> None:
        self._spec = spec
        self._sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._input_name = self._sess.get_inputs()[0].name

    @property
    def spec(self) -> ModelSpec:
        return self._spec

    def embed(self, aligned_rgb_nchw: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x = preprocess_for_spec(aligned_rgb_nchw, self._spec)
            x_255 = (x * 255.0).cpu().numpy().astype(np.float32)
            outs = [
                self._sess.run(None, {self._input_name: x_255[i : i + 1]})[0]
                for i in range(x_255.shape[0])
            ]
            t = torch.from_numpy(np.concatenate(outs, axis=0))
            return F.normalize(t, p=2, dim=1)

    def unload(self) -> None:
        del self._sess
        gc.collect()

def load_embedder(name: str, models_dir: Path, device: torch.device) -> TorchFaceEmbedder | SFaceOnnxEmbedder:
    """Load one frozen embedder by registry name."""
    spec = MODEL_REGISTRY[name]

    if name == "adaface_ir18_webface4m":
        sd = load_file(str(models_dir / "adaface_ir18_webface4m.safetensors"))
        cleaned = {k.removeprefix("model.net."): v for k, v in sd.items()}
        net = IRBackbone(18, use_se=False)
        net.load_state_dict(cleaned, strict=True)
        return TorchFaceEmbedder(spec, net, device)

    if name == "adaface_ir50_webface4m":
        sd = load_file(str(models_dir / "adaface_ir50_webface4m.safetensors"))
        cleaned = {k.removeprefix("model.net."): v for k, v in sd.items()}
        net = IRBackbone(50, use_se=False)
        net.load_state_dict(cleaned, strict=True)
        return TorchFaceEmbedder(spec, net, device)

    if name == "curricularface_ir101":
        sd = torch.load(str(models_dir / "curricularface_ir101.pth"), map_location="cpu", weights_only=True)
        net = IRBackbone(101, use_se=False, extra_bn=False)
        has_affine = "output_layer.4.weight" in sd
        if has_affine:
            net.output_layer[4] = nn.BatchNorm1d(512, affine=True)
        net.load_state_dict(sd, strict=True)
        return TorchFaceEmbedder(spec, net, device)

    if name == "arcface_w600k_r50":
        onnx_model = onnx.load(str(models_dir / "arcface_w600k_r50.onnx"))
        net = onnx_to_torch(onnx_model)
        return TorchFaceEmbedder(spec, net, device)

    if name == "facenet_vggface2":
        from facenet_pytorch import InceptionResnetV1

        net = InceptionResnetV1(pretrained=None, classify=False)
        sd = torch.load(str(models_dir / "facenet_vggface2.pt"), map_location="cpu", weights_only=True)
        filtered = {k: v for k, v in sd.items() if not k.startswith("logits.")}
        net.load_state_dict(filtered, strict=True)
        return TorchFaceEmbedder(spec, net, device)

    if name == "sface_2021dec":
        return SFaceOnnxEmbedder(spec, models_dir / "sface_2021dec.onnx")

    raise ValueError(f"Unknown embedder: {name}")
