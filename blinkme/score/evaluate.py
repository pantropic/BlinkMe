"""Honest per-photo scoring using calibrated probabilities and validation model."""

from __future__ import annotations

import gc
import io
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

from blinkme.core.backbones import load_embedder
from blinkme.core.detect import YuNetDetector, align_face_differentiable
from blinkme.core.transforms import apply_real_jpeg
from blinkme.downloads import is_model_installed
from blinkme.score.calibration import LogisticCalibrator

def _calibration_params_path() -> Path:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / "blinkme" / "score" / "calibration_params.json"
        if bundled.exists():
            return bundled
    return Path(__file__).parent / "calibration_params.json"

CALIBRATION_PARAMS_FILE = _calibration_params_path()
VISIBLE_CHANGE_FORMULA = "clamp(100 * (0.5 * min(LPIPS / 0.25, 1) + 0.5 * (1 - SSIM)), 0, 100)"
SCORE_DISCLAIMER = "Estimated for the tested models, not for all face recognition systems"

@dataclass
class ModelScoreSummary:
    """Before/after calibrated score for one model."""

    model_name: str
    role_label: str
    n_refs: int
    threshold_01_fmr: float
    calibration_ece: float
    assumed_prior: float
    before_avg_prob: float
    before_worst_prob: float
    before_match: bool
    after_avg_prob: float
    after_worst_prob: float
    after_match: bool
    paired_cosine_shift_mean: float
    after_jpeg90_worst_prob: float | None = None
    after_jpeg70_worst_prob: float | None = None
    after_jpeg50_worst_prob: float | None = None

@dataclass
class PhotoScoreCard:
    """Complete honest score card for a single cloaked photo."""

    status: str
    headline: str
    disclaimer: str
    difficulty_score: float | None
    visible_change_0_100: float
    visible_change_formula: str
    lpips_score: float
    ssim_score: float
    max_linf_pixel: float
    model_scores: list[ModelScoreSummary]
    jpeg_note: str
    vision_ai_status: str = "Unavailable (off by default — not enabled in v1)"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

def load_calibration_params() -> dict[str, dict[str, object]]:
    if not CALIBRATION_PARAMS_FILE.exists():
        return {}
    return json.loads(CALIBRATION_PARAMS_FILE.read_text(encoding="utf-8"))

def compute_visible_change_0_100(lpips_score: float, ssim_score: float) -> float:
    val = 100.0 * (0.5 * min(max(lpips_score, 0.0) / 0.25, 1.0) + 0.5 * max(0.0, 1.0 - ssim_score))
    return round(float(np.clip(val, 0.0, 100.0)), 1)

def _decode_ref_tensor(raw_bytes: bytes) -> torch.Tensor:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        upright = ImageOps.exif_transpose(im)
        arr = np.asarray(upright.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()

def score_cloaked_photo(
    orig_nchw: torch.Tensor,
    cloaked_nchw: torch.Tensor,
    orig_landmarks_5pt: np.ndarray,
    ref_image_bytes_list: list[bytes],
    models_dir: Path,
    *,
    lpips_score: float,
    ssim_score: float,
    max_linf_pixel: float,
    device: torch.device = torch.device("cpu"),
) -> PhotoScoreCard:
    """Compare original and cloaked photo against DIFFERENT reference photos."""
    vis_score = compute_visible_change_0_100(lpips_score, ssim_score)

    if len(ref_image_bytes_list) < 2:
        return PhotoScoreCard(
            status="not_enough_data",
            headline="Not enough data to score this photo. Add at least 2 different reference photos of yourself.",
            disclaimer=SCORE_DISCLAIMER,
            difficulty_score=None,
            visible_change_0_100=vis_score,
            visible_change_formula=VISIBLE_CHANGE_FORMULA,
            lpips_score=lpips_score,
            ssim_score=ssim_score,
            max_linf_pixel=max_linf_pixel,
            model_scores=[],
            jpeg_note="Add reference photos in the 'Reference Photos' tab to measure match risk.",
        )

    if not is_model_installed("curricularface_ir101", models_dir):
        return PhotoScoreCard(
            status="scoring_model_missing",
            headline="Photo processed, but scoring model (CurricularFace IR-101) is not downloaded yet.",
            disclaimer=SCORE_DISCLAIMER,
            difficulty_score=None,
            visible_change_0_100=vis_score,
            visible_change_formula=VISIBLE_CHANGE_FORMULA,
            lpips_score=lpips_score,
            ssim_score=ssim_score,
            max_linf_pixel=max_linf_pixel,
            model_scores=[],
            jpeg_note="Download CurricularFace IR-101 in Settings to score processed photos.",
        )

    params = load_calibration_params()
    val_params = params.get("curricularface_ir101")
    if not val_params:
        return PhotoScoreCard(
            status="not_enough_data",
            headline="Calibration parameters are missing; cannot compute calibrated probabilities.",
            disclaimer=SCORE_DISCLAIMER,
            difficulty_score=None,
            visible_change_0_100=vis_score,
            visible_change_formula=VISIBLE_CHANGE_FORMULA,
            lpips_score=lpips_score,
            ssim_score=ssim_score,
            max_linf_pixel=max_linf_pixel,
            model_scores=[],
            jpeg_note="Reinstall or verify calibration_params.json.",
        )

    det = YuNetDetector(models_dir / "yunet_2023mar.onnx", score_threshold=0.5)
    ref_crops: list[torch.Tensor] = []
    for raw in ref_image_bytes_list:
        try:
            rt = _decode_ref_tensor(raw)
            u8 = np.rint(rt.squeeze(0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
            dets = det.detect(u8)
            if dets:
                ref_crops.append(align_face_differentiable(rt, dets[0].landmarks_5pt))
        except Exception:
            continue

    if len(ref_crops) < 2:
        return PhotoScoreCard(
            status="not_enough_data",
            headline="Could not detect a clear face in at least 2 reference photos.",
            disclaimer=SCORE_DISCLAIMER,
            difficulty_score=None,
            visible_change_0_100=vis_score,
            visible_change_formula=VISIBLE_CHANGE_FORMULA,
            lpips_score=lpips_score,
            ssim_score=ssim_score,
            max_linf_pixel=max_linf_pixel,
            model_scores=[],
            jpeg_note="Add clearer frontal reference photos in the Reference Photos tab.",
        )

    def _align_after_jpeg(t: torch.Tensor, q: int | None) -> torch.Tensor:
        src = apply_real_jpeg(t, quality=q) if q is not None else t
        u8 = np.rint(src.clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        ds = det.detect(u8)
        lms = ds[0].landmarks_5pt if ds else orig_landmarks_5pt
        return align_face_differentiable(src, lms)

    orig_crop = align_face_differentiable(orig_nchw, orig_landmarks_5pt)
    cloak_crop = _align_after_jpeg(cloaked_nchw, None)
    j90_crop = _align_after_jpeg(cloaked_nchw, 90)
    j70_crop = _align_after_jpeg(cloaked_nchw, 70)
    j50_crop = _align_after_jpeg(cloaked_nchw, 50)

    embedder = load_embedder("curricularface_ir101", models_dir, device)
    try:
        with torch.inference_mode():
            e_refs = embedder.embed(torch.cat(ref_crops, dim=0)).cpu().numpy()
            e_orig = embedder.embed(orig_crop).squeeze(0).cpu().numpy()
            e_cloak = embedder.embed(cloak_crop).squeeze(0).cpu().numpy()
            e_j90 = embedder.embed(j90_crop).squeeze(0).cpu().numpy()
            e_j70 = embedder.embed(j70_crop).squeeze(0).cpu().numpy()
            e_j50 = embedder.embed(j50_crop).squeeze(0).cpu().numpy()
    finally:
        embedder.unload()
        gc.collect()

    cal = LogisticCalibrator()
    cal.coef_ = float(val_params["calibrator_coef"])
    cal.intercept_ = float(val_params["calibrator_intercept"])
    cal.fitted_ = True
    thresh = float(val_params["threshold_01_fmr"])
    ece = float(val_params["cal_ece"])

    cos_before = e_refs @ e_orig
    cos_after = e_refs @ e_cloak
    cos_j90 = e_refs @ e_j90
    cos_j70 = e_refs @ e_j70
    cos_j50 = e_refs @ e_j50

    p_before = cal.predict_proba(cos_before)
    p_after = cal.predict_proba(cos_after)
    p_j90 = cal.predict_proba(cos_j90)
    p_j70 = cal.predict_proba(cos_j70)
    p_j50 = cal.predict_proba(cos_j50)

    worst_before = float(np.max(p_before))
    worst_after = float(np.max(p_after))
    difficulty = round((1.0 - worst_after) * 100.0, 1)
    shift_mean = float(np.mean(cos_after - cos_before))

    ms = ModelScoreSummary(
        model_name="curricularface_ir101",
        role_label="Validation model",
        n_refs=len(ref_crops),
        threshold_01_fmr=round(thresh, 4),
        calibration_ece=round(ece, 4),
        assumed_prior=0.5,
        before_avg_prob=round(float(np.mean(p_before)), 4),
        before_worst_prob=round(worst_before, 4),
        before_match=bool(np.max(cos_before) >= thresh),
        after_avg_prob=round(float(np.mean(p_after)), 4),
        after_worst_prob=round(worst_after, 4),
        after_match=bool(np.max(cos_after) >= thresh),
        paired_cosine_shift_mean=round(shift_mean, 4),
        after_jpeg90_worst_prob=round(float(np.max(p_j90)), 4),
        after_jpeg70_worst_prob=round(float(np.max(p_j70)), 4),
        after_jpeg50_worst_prob=round(float(np.max(p_j50)), 4),
    )

    before_pct = worst_before * 100.0
    after_pct = worst_after * 100.0
    headline = (
        f"Worst-case match chance on the test model dropped from {before_pct:.0f}% to {after_pct:.0f}% "
        f"(difficulty {difficulty:.0f}/100, visible change {vis_score:.0f}/100)."
    )

    return PhotoScoreCard(
        status="scored",
        headline=headline,
        disclaimer=SCORE_DISCLAIMER,
        difficulty_score=difficulty,
        visible_change_0_100=vis_score,
        visible_change_formula=VISIBLE_CHANGE_FORMULA,
        lpips_score=lpips_score,
        ssim_score=ssim_score,
        max_linf_pixel=max_linf_pixel,
        model_scores=[ms],
        jpeg_note=(
            f"Worst-case match after JPEG compression — "
            f"Q90: {ms.after_jpeg90_worst_prob*100:.0f}%, "
            f"Q70: {ms.after_jpeg70_worst_prob*100:.0f}%, "
            f"Q50: {ms.after_jpeg50_worst_prob*100:.0f}%."
        ),
    )
