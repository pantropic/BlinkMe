"""Face detection interface, differentiable 5-point alignment, and full-image mapping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image

ARCFACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

@dataclass(frozen=True)
class FaceDetection:
    """Detected face bounding box and 5 facial landmarks in pixel coordinates."""

    bbox_xyxy: tuple[float, float, float, float]
    landmarks_5pt: np.ndarray
    score: float

class FaceDetector(Protocol):
    """Protocol for face detectors."""

    def detect(self, image_rgb_u8: np.ndarray) -> list[FaceDetection]:
        """Detect faces in an (H, W, 3) uint8 RGB image."""
        ...

class SyntheticFaceDetector:
    """Deterministic detector used in unit tests without downloaded weights."""

    def __init__(self, detections: list[FaceDetection] | None = None) -> None:
        self._detections = detections

    def detect(self, image_rgb_u8: np.ndarray) -> list[FaceDetection]:
        if self._detections is not None:
            return list(self._detections)
        h, w, _ = image_rgb_u8.shape
        cx, cy = w / 2.0, h / 2.0
        scale = min(w, h) / 112.0
        pts = (ARCFACE_TEMPLATE_112 - 56.0) * scale + np.array([cx, cy], dtype=np.float32)
        return [
            FaceDetection(
                bbox_xyxy=(cx - 48 * scale, cy - 52 * scale, cx + 48 * scale, cy + 52 * scale),
                landmarks_5pt=pts.astype(np.float32),
                score=0.99,
            )
        ]

def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        order = order[np.where(iou <= iou_thresh)[0] + 1]
    return keep

class YuNetDetector:
    """ONNX Runtime YuNet face & 5-landmark detector (face_detection_yunet_2023mar.onnx)."""

    INPUT_SIZE = 640
    STRIDES = (8, 16, 32)

    def __init__(
        self,
        model_path: Path,
        *,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
    ) -> None:
        self._sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._input_name = self._sess.get_inputs()[0].name
        self._score_thresh = score_threshold
        self._nms_thresh = nms_threshold

    def detect(self, image_rgb_u8: np.ndarray) -> list[FaceDetection]:
        orig_h, orig_w, _ = image_rgb_u8.shape
        scale = min(self.INPUT_SIZE / orig_w, self.INPUT_SIZE / orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))

        pil_img = Image.fromarray(image_rgb_u8, mode="RGB").resize(
            (new_w, new_h), Image.Resampling.BILINEAR
        )
        canvas = np.zeros((self.INPUT_SIZE, self.INPUT_SIZE, 3), dtype=np.float32)
        canvas[:new_h, :new_w, :] = np.asarray(pil_img, dtype=np.float32)
        bgr = canvas[:, :, ::-1].transpose(2, 0, 1)[None, ...].astype(np.float32)

        outputs = self._sess.run(None, {self._input_name: bgr})
        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_kps: list[np.ndarray] = []

        for idx, stride in enumerate(self.STRIDES):
            cls_s = outputs[idx][0, :, 0]
            obj_s = outputs[idx + 3][0, :, 0]
            bbox_s = outputs[idx + 6][0]
            kps_s = outputs[idx + 9][0]

            scores = np.sqrt(np.clip(cls_s, 0.0, 1.0) * np.clip(obj_s, 0.0, 1.0))
            mask = scores >= self._score_thresh
            if not np.any(mask):
                continue

            grid_size = self.INPUT_SIZE // stride
            gy, gx = np.meshgrid(np.arange(grid_size), np.arange(grid_size), indexing="ij")
            anchors = np.stack([gx.ravel(), gy.ravel()], axis=1)[mask] * stride

            scores = scores[mask]
            bbox_m = bbox_s[mask]
            kps_m = kps_s[mask]

            cx = anchors[:, 0] + bbox_m[:, 0] * stride
            cy = anchors[:, 1] + bbox_m[:, 1] * stride
            bw = np.exp(bbox_m[:, 2]) * stride
            bh = np.exp(bbox_m[:, 3]) * stride
            boxes = np.stack([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], axis=1)

            kps = np.empty((anchors.shape[0], 5, 2), dtype=np.float32)
            for p in range(5):
                kps[:, p, 0] = anchors[:, 0] + kps_m[:, 2 * p] * stride
                kps[:, p, 1] = anchors[:, 1] + kps_m[:, 2 * p + 1] * stride

            all_boxes.append(boxes / scale)
            all_scores.append(scores)
            all_kps.append(kps / scale)

        if not all_boxes:
            return []

        boxes_cat = np.concatenate(all_boxes, axis=0)
        scores_cat = np.concatenate(all_scores, axis=0)
        kps_cat = np.concatenate(all_kps, axis=0)

        keep = _nms_xyxy(boxes_cat, scores_cat, self._nms_thresh)
        results: list[FaceDetection] = []
        for i in keep:
            x1, y1, x2, y2 = boxes_cat[i]
            results.append(
                FaceDetection(
                    bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    landmarks_5pt=kps_cat[i].astype(np.float32),
                    score=float(scores_cat[i]),
                )
            )
        results.sort(key=lambda d: d.score, reverse=True)
        return results

def estimate_similarity_transform_2x3(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
) -> np.ndarray:
    """Estimate 2D similarity transform (scale, rotation, translation) src -> dst.

    Returns a (2, 3) float32 affine matrix.
    """
    src = src_pts.astype(np.float64)
    dst = dst_pts.astype(np.float64)
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    var_src = np.sum(src_c ** 2)
    if var_src < 1e-12:
        raise ValueError("Degenerate landmarks with zero variance.")

    cov = (dst_c.T @ src_c) / src.shape[0]
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1.0
    rot = u @ np.diag(d) @ vt
    scale = np.sum(s * d) / (var_src / src.shape[0])
    mat_2x2 = scale * rot
    trans = dst_mean - mat_2x2 @ src_mean
    return np.hstack([mat_2x2, trans[:, None]]).astype(np.float32)

def _pixel_affine_to_normalized_theta(
    m_src_to_dst: np.ndarray,
    src_hw: tuple[int, int],
    dst_hw: tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Convert a pixel-space 2x3 affine (src -> dst) into PyTorch grid_sample theta (dst -> src)."""
    hs, ws = src_hw
    hd, wd = dst_hw

    m_3x3 = np.eye(3, dtype=np.float64)
    m_3x3[:2, :] = m_src_to_dst.astype(np.float64)
    m_inv = np.linalg.inv(m_3x3)

    n_src = np.array(
        [[2.0 / ws, 0.0, 1.0 / ws - 1.0], [0.0, 2.0 / hs, 1.0 / hs - 1.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    n_dst_inv = np.array(
        [[wd / 2.0, 0.0, (wd - 1.0) / 2.0], [0.0, hd / 2.0, (hd - 1.0) / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    theta_3x3 = n_src @ m_inv @ n_dst_inv
    return torch.tensor(theta_3x3[:2, :], device=device, dtype=dtype).unsqueeze(0)

def align_face_differentiable(
    image_nchw: torch.Tensor,
    landmarks_5pt: np.ndarray,
    *,
    output_size: tuple[int, int] = (112, 112),
    template: np.ndarray = ARCFACE_TEMPLATE_112,
) -> torch.Tensor:
    """Differentiably warp and crop a face from (1, C, H, W) to output_size."""
    _, _, hs, ws = image_nchw.shape
    hd, wd = output_size

    scaled_template = template.copy()
    if output_size != (112, 112):
        scaled_template[:, 0] *= wd / 112.0
        scaled_template[:, 1] *= hd / 112.0

    m_src_to_dst = estimate_similarity_transform_2x3(landmarks_5pt, scaled_template)
    theta = _pixel_affine_to_normalized_theta(
        m_src_to_dst, (hs, ws), (hd, wd), image_nchw.device, image_nchw.dtype
    )
    grid = F.affine_grid(theta, size=(1, image_nchw.shape[1], hd, wd), align_corners=False)
    return F.grid_sample(image_nchw, grid, mode="bilinear", padding_mode="border", align_corners=False)

def _feathered_mask(
    height: int,
    width: int,
    feather_px: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create a (1, 1, H, W) mask that is 1 inside and feathers to 0 at edges."""
    if feather_px <= 0:
        return torch.ones((1, 1, height, width), device=device, dtype=dtype)
    ys = torch.arange(height, device=device, dtype=dtype)
    xs = torch.arange(width, device=device, dtype=dtype)
    dist_y = torch.minimum(ys, (height - 1) - ys) / float(feather_px)
    dist_x = torch.minimum(xs, (width - 1) - xs) / float(feather_px)
    wy = dist_y.clamp(0.0, 1.0).unsqueeze(1)
    wx = dist_x.clamp(0.0, 1.0).unsqueeze(0)
    return (wy * wx).unsqueeze(0).unsqueeze(0)

def map_aligned_delta_to_full_image(
    orig_nchw: torch.Tensor,
    aligned_delta_nchw: torch.Tensor,
    landmarks_5pt: np.ndarray,
    *,
    eps: float,
    feather_px: int = 8,
    template: np.ndarray = ARCFACE_TEMPLATE_112,
) -> torch.Tensor:
    """Map an aligned-space perturbation back onto the full-size image within L-inf eps."""
    _, _, hs, ws = orig_nchw.shape
    _, _, hd, wd = aligned_delta_nchw.shape

    scaled_template = template.copy()
    if (hd, wd) != (112, 112):
        scaled_template[:, 0] *= wd / 112.0
        scaled_template[:, 1] *= hd / 112.0

    m_dst_to_src = estimate_similarity_transform_2x3(scaled_template, landmarks_5pt)
    theta = _pixel_affine_to_normalized_theta(
        m_dst_to_src, (hd, wd), (hs, ws), orig_nchw.device, orig_nchw.dtype
    )

    mask = _feathered_mask(hd, wd, feather_px, orig_nchw.device, orig_nchw.dtype)
    masked_delta = aligned_delta_nchw * mask

    grid = F.affine_grid(theta, size=(1, orig_nchw.shape[1], hs, ws), align_corners=False)
    full_delta = F.grid_sample(
        masked_delta, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    bounded_delta = full_delta.clamp(-eps, eps)
    return (orig_nchw + bounded_delta).clamp(0.0, 1.0)
