"""Step 4 Feasibility Test: DigiFace (synthetic) + 20 CFP-FP dev people (real), LIGHT vs FULL."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from blinkme.core.backbones import load_embedder
from blinkme.core.cloak import CloakConfig, CloakEngine
from blinkme.core.detect import YuNetDetector, align_face_differentiable
from blinkme.core.device import configure_cpu_runtime
from blinkme.core.imageio import load_image
from blinkme.core.transforms import EoTConfig, apply_real_jpeg
from blinkme.score.calibration import paired_cosine_shift
from blinkme.settings import get_data_dir

DATA_ROOT = Path.home() / "BlinkMeData"
CFP_IMAGES = DATA_ROOT / "cfp-fp" / "cfp-dataset" / "Data" / "Images"
DIGIFACE_DIR = DATA_ROOT / "digiface_subset"
LANDMARKS_PATH = DATA_ROOT / "cfp_landmarks.json"
SPLITS_PATH = DATA_ROOT / "cfp_splits.json"
THRESHOLDS_PATH = DATA_ROOT / "step3_thresholds.json"
OUT_PATH = DATA_ROOT / "step4_feasibility.json"

def _eval_validation_crops(
    val_model: object,
    crops: list[torch.Tensor],
) -> np.ndarray:
    if not crops:
        return np.empty((0, 512), dtype=np.float32)
    with torch.inference_mode():
        batch = torch.cat(crops, dim=0)
        return val_model.embed(batch).cpu().numpy().astype(np.float32)  # type: ignore[attr-defined]

def run_digiface_check(engine: CloakEngine, models_dir: Path) -> dict[str, object]:
    """Quick synthetic check on 10 DigiFace subjects (2 imgs each) with LIGHT."""
    subjects = sorted([d for d in DIGIFACE_DIR.iterdir() if d.is_dir()])[:10]
    det = YuNetDetector(models_dir / "yunet_2023mar.onnx", score_threshold=0.5)
    cfg = CloakConfig(
        strength="medium",
        speed="balanced",
        model_set="light",
        rotate_models=True,
        block_steps=10,
        eot=EoTConfig(use_resize_crop=True, use_diff_jpeg=True),
        seed=42,
    )

    orig_crops, cloak_crops, ref_crops = [], [], []
    times, lpipss, ssims, peaks = [], [], [], []

    for sub in subjects:
        imgs = sorted(sub.glob("*.png"))[:2]
        if len(imgs) < 2:
            continue
        p_probe, p_ref = imgs[0], imgs[1]
        ld_p = load_image(p_probe)
        ld_r = load_image(p_ref)
        u8_p = np.rint(ld_p.tensor_nchw.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        u8_r = np.rint(ld_r.tensor_nchw.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        dp, dr = det.detect(u8_p), det.detect(u8_r)
        if not dp or not dr:
            continue
        res = engine.cloak_face_crop(ld_p.tensor_nchw, dp[0].landmarks_5pt, cfg)
        times.append(res.elapsed_s)
        lpipss.append(res.lpips_score)
        ssims.append(res.ssim_score)
        peaks.append(res.peak_rss_mb)

        orig_crops.append(align_face_differentiable(ld_p.tensor_nchw, dp[0].landmarks_5pt))
        ref_crops.append(align_face_differentiable(ld_r.tensor_nchw, dr[0].landmarks_5pt))
        j70 = apply_real_jpeg(res.cloaked_nchw, quality=70)
        u8_j = np.rint(j70.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        dj = det.detect(u8_j)
        if dj:
            cloak_crops.append(align_face_differentiable(j70, dj[0].landmarks_5pt))
        else:
            cloak_crops.append(align_face_differentiable(j70, dp[0].landmarks_5pt))

    engine.unload_lpips()
    val = load_embedder("curricularface_ir101", models_dir, torch.device("cpu"))
    e_o = _eval_validation_crops(val, orig_crops)
    e_c = _eval_validation_crops(val, cloak_crops)
    e_r = _eval_validation_crops(val, ref_crops)
    val.unload()

    cos_o = np.sum(e_o * e_r, axis=1)
    cos_c = np.sum(e_c * e_r, axis=1)
    thresh = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))["curricularface_ir101"]["threshold_01_fmr"]
    shift = paired_cosine_shift(cos_o, cos_c)
    return {
        "dataset": "DigiFace-1M (synthetic only)",
        "n_people": len(orig_crops),
        "n_pairs": len(orig_crops),
        "mean_sec_per_photo": round(float(np.mean(times)), 2),
        "peak_rss_mb": round(float(max(peaks)), 1),
        "mean_lpips": round(float(np.mean(lpipss)), 4),
        "mean_ssim": round(float(np.mean(ssims)), 4),
        "cos_shift_mean": round(shift["mean_shift"], 4),
        "orig_match_rate": round(float(np.mean(cos_o >= thresh)), 4),
        "cloaked_j70_match_rate": round(float(np.mean(cos_c >= thresh)), 4),
    }

def run_cfp_feasibility(
    engine: CloakEngine,
    models_dir: Path,
    model_set: str,
    *,
    n_people: int = 20,
) -> dict[str, object]:
    """Feasibility on 20 CFP-FP development people (2 probes + 8 refs each)."""
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    landmarks_db = json.loads(LANDMARKS_PATH.read_text(encoding="utf-8"))
    thresh = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))["curricularface_ir101"]["threshold_01_fmr"]
    det = YuNetDetector(models_dir / "yunet_2023mar.onnx", score_threshold=0.5)

    dev_pids = splits["development"][:n_people]
    cfg = CloakConfig(
        strength="medium",
        speed="balanced",
        model_set=model_set,  # type: ignore[arg-type]
        rotate_models=False,
        lpips_weight=0.05,
        lpips_every=10,
        eot=EoTConfig(use_resize_crop=True, use_diff_jpeg=False),
        seed=None,
    )

    times, sec_steps, peaks, lpipss, ssims, linfs = [], [], [], [], [], []
    undetected_cloak_j70 = 0
    total_cloaked = 0

    probe_orig_crops: list[tuple[str, torch.Tensor]] = []
    probe_cloak_crops: list[tuple[str, torch.Tensor]] = []
    probe_cloak_j70_crops: list[tuple[str, torch.Tensor]] = []
    ref_crops: list[tuple[str, torch.Tensor]] = []

    for pid in dev_pids:
        f_dir = CFP_IMAGES / pid / "frontal"
        files = sorted(f_dir.glob("*.jpg"))
        probes = files[:2]
        refs = files[2:]
        for r_path in refs:
            rel = f"{pid}/frontal/{r_path.name}"
            lms = landmarks_db.get(rel, {}).get("landmarks")
            if lms is None:
                continue
            ld = load_image(r_path)
            ref_crops.append((pid, align_face_differentiable(ld.tensor_nchw, np.array(lms, dtype=np.float32))))

        for p_path in probes:
            rel = f"{pid}/frontal/{p_path.name}"
            lms = landmarks_db.get(rel, {}).get("landmarks")
            if lms is None:
                continue
            lms_arr = np.array(lms, dtype=np.float32)
            ld = load_image(p_path)
            res = engine.cloak_face_crop(ld.tensor_nchw, lms_arr, cfg)
            total_cloaked += 1
            times.append(res.elapsed_s)
            sec_steps.append(res.sec_per_step)
            peaks.append(res.peak_rss_mb)
            lpipss.append(res.lpips_score)
            ssims.append(res.ssim_score)
            linfs.append(res.max_linf_pixel)

            orig_j70 = apply_real_jpeg(ld.tensor_nchw, quality=70)
            u8_oj = np.rint(orig_j70.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            doj = det.detect(u8_oj)
            lms_oj = doj[0].landmarks_5pt if doj else lms_arr
            probe_orig_crops.append((pid, align_face_differentiable(orig_j70, lms_oj)))

            u8_c = np.rint(res.cloaked_nchw.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            dc = det.detect(u8_c)
            lms_c = dc[0].landmarks_5pt if dc else lms_arr
            probe_cloak_crops.append((pid, align_face_differentiable(res.cloaked_nchw, lms_c)))

            cj70 = apply_real_jpeg(res.cloaked_nchw, quality=70)
            u8_cj = np.rint(cj70.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            dcj = det.detect(u8_cj)
            if not dcj:
                undetected_cloak_j70 += 1
            else:
                probe_cloak_j70_crops.append((pid, align_face_differentiable(cj70, dcj[0].landmarks_5pt)))

    engine.unload_lpips()
    gc.collect()

    val = load_embedder("curricularface_ir101", models_dir, torch.device("cpu"))
    e_ref = _eval_validation_crops(val, [c for _, c in ref_crops])
    e_orig = _eval_validation_crops(val, [c for _, c in probe_orig_crops])
    e_cloak = _eval_validation_crops(val, [c for _, c in probe_cloak_crops])
    e_cj70 = _eval_validation_crops(val, [c for _, c in probe_cloak_j70_crops])
    val.unload()

    ref_by_pid: dict[str, list[np.ndarray]] = {}
    for (pid, _), vec in zip(ref_crops, e_ref):
        ref_by_pid.setdefault(pid, []).append(vec)

    cos_orig_list, cos_cloak_list, cos_cj70_list = [], [], []
    for (pid, _), vo, vc in zip(probe_orig_crops, e_orig, e_cloak):
        for vr in ref_by_pid.get(pid, []):
            cos_orig_list.append(float(np.dot(vo, vr)))
            cos_cloak_list.append(float(np.dot(vc, vr)))

    for (pid, _), vcj in zip(probe_cloak_j70_crops, e_cj70):
        for vr in ref_by_pid.get(pid, []):
            cos_cj70_list.append(float(np.dot(vcj, vr)))

    cloak_by_pid: dict[str, list[np.ndarray]] = {}
    for (pid, _), vc in zip(probe_cloak_crops, e_cloak):
        cloak_by_pid.setdefault(pid, []).append(vc)
    cvc_scores = [float(np.dot(vs[0], vs[1])) for vs in cloak_by_pid.values() if len(vs) >= 2]

    co = np.array(cos_orig_list)
    cc = np.array(cos_cloak_list)
    ccj = np.array(cos_cj70_list)
    shift_j70 = paired_cosine_shift(co[: len(ccj)], ccj) if len(ccj) == len(co) else {"mean_shift": float(np.mean(ccj) - np.mean(co))}

    return {
        "dataset": "CFP-FP development (real photos)",
        "model_set": model_set,
        "n_people": len(dev_pids),
        "n_cloaked_photos": total_cloaked,
        "n_probe_ref_pairs": len(cos_orig_list),
        "undetected_after_jpeg70": undetected_cloak_j70,
        "mean_elapsed_s": round(float(np.mean(times)), 2),
        "mean_sec_per_step": round(float(np.mean(sec_steps)), 4),
        "peak_rss_mb": round(float(max(peaks)), 1),
        "mean_lpips": round(float(np.mean(lpipss)), 4),
        "mean_ssim": round(float(np.mean(ssims)), 4),
        "max_linf_pixel": round(float(max(linfs)), 5),
        "val_orig_j70_match_rate": round(float(np.mean(co >= thresh)), 4),
        "val_cloaked_png_match_rate": round(float(np.mean(cc >= thresh)), 4),
        "val_cloaked_j70_match_rate": round(float(np.mean(ccj >= thresh)), 4),
        "cos_shift_j70_mean": round(shift_j70["mean_shift"], 4),
        "cloaked_vs_cloaked_match_rate": round(float(np.mean(np.array(cvc_scores) >= thresh)), 4),
        "cloaked_vs_cloaked_pairs": len(cvc_scores),
    }

def main() -> None:
    configure_cpu_runtime()
    models_dir = get_data_dir() / "models"
    engine = CloakEngine(models_dir, torch.device("cpu"))

    print("=== 1. DigiFace-1M Synthetic Check (LIGHT) ===", flush=True)
    df_res = run_digiface_check(engine, models_dir)
    print(json.dumps(df_res, indent=2), flush=True)

    print("=== 2. CFP-FP Real Feasibility (LIGHT, 20 people) ===", flush=True)
    cfp_light = run_cfp_feasibility(engine, models_dir, "light", n_people=20)
    print(json.dumps(cfp_light, indent=2), flush=True)

    print("=== 3. CFP-FP Real Feasibility (FULL, 20 people) ===", flush=True)
    cfp_full = run_cfp_feasibility(engine, models_dir, "full", n_people=20)
    print(json.dumps(cfp_full, indent=2), flush=True)

    out = {"digiface_light": df_res, "cfp_light": cfp_light, "cfp_full": cfp_full}
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
