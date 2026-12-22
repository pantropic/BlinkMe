"""Step 5: Robustness ablations, 40/100/250 timings, group/12MP photo, and 10-photo leak check."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from blinkme.core.backbones import load_embedder
from blinkme.core.cloak import CloakConfig, CloakEngine, get_free_ram_mb, get_process_rss_mb
from blinkme.core.detect import YuNetDetector, align_face_differentiable
from blinkme.core.device import configure_cpu_runtime
from blinkme.core.imageio import load_image, save_image_clean
from blinkme.core.transforms import EoTConfig, apply_real_jpeg
from blinkme.settings import get_data_dir

DATA_ROOT = Path.home() / "BlinkMeData"
CFP_IMAGES = DATA_ROOT / "cfp-fp" / "cfp-dataset" / "Data" / "Images"
SPLITS_PATH = DATA_ROOT / "cfp_splits.json"
LANDMARKS_PATH = DATA_ROOT / "cfp_landmarks.json"
THRESHOLDS_PATH = DATA_ROOT / "step3_thresholds.json"
OUT_PATH = DATA_ROOT / "step5_results.json"

def eval_eot_variant(
    engine: CloakEngine,
    models_dir: Path,
    det: YuNetDetector,
    splits: dict[str, list[str]],
    landmarks_db: dict[str, dict[str, object]],
    thresh: float,
    name: str,
    cfg: CloakConfig,
    n_people: int = 8,
) -> dict[str, object]:
    times, peaks = [], []
    probe_cj70, ref_crops = [], []

    for pid in splits["development"][:n_people]:
        files = sorted((CFP_IMAGES / pid / "frontal").glob("*.jpg"))
        for r_path in files[2:]:
            lms = landmarks_db.get(f"{pid}/frontal/{r_path.name}", {}).get("landmarks")
            if lms is not None:
                ref_crops.append(
                    (pid, align_face_differentiable(load_image(r_path).tensor_nchw, np.array(lms, dtype=np.float32)))
                )
        for p_path in files[:2]:
            lms = landmarks_db.get(f"{pid}/frontal/{p_path.name}", {}).get("landmarks")
            if lms is None:
                continue
            lms_arr = np.array(lms, dtype=np.float32)
            ld = load_image(p_path)
            res = engine.cloak_face_crop(ld.tensor_nchw, lms_arr, cfg)
            times.append(res.elapsed_s)
            peaks.append(res.peak_rss_mb)
            cj70 = apply_real_jpeg(res.cloaked_nchw, quality=70)
            u8 = np.rint(cj70.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            dcj = det.detect(u8)
            probe_cj70.append((pid, align_face_differentiable(cj70, dcj[0].landmarks_5pt if dcj else lms_arr)))

    engine.unload_lpips()
    gc.collect()
    val = load_embedder("curricularface_ir101", models_dir, torch.device("cpu"))
    with torch.inference_mode():
        e_ref = val.embed(torch.cat([c for _, c in ref_crops])).cpu().numpy()
        e_cj = val.embed(torch.cat([c for _, c in probe_cj70])).cpu().numpy()
    val.unload()

    ref_by_pid: dict[str, list[np.ndarray]] = {}
    for (pid, _), v in zip(ref_crops, e_ref):
        ref_by_pid.setdefault(pid, []).append(v)
    cos_cj = [float(np.dot(vc, vr)) for (pid, _), vc in zip(probe_cj70, e_cj) for vr in ref_by_pid[pid]]

    return {
        "variant": name,
        "mean_s": round(float(np.mean(times)), 2),
        "peak_rss_mb": round(float(max(peaks)), 1),
        "j70_match_rate": round(float(np.mean(np.array(cos_cj) >= thresh)), 4),
        "mean_cos": round(float(np.mean(cos_cj)), 4),
    }

def main() -> None:
    configure_cpu_runtime()
    models_dir = get_data_dir() / "models"
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    landmarks_db = json.loads(LANDMARKS_PATH.read_text(encoding="utf-8"))
    thresh = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))["curricularface_ir101"]["threshold_01_fmr"]
    det = YuNetDetector(models_dir / "yunet_2023mar.onnx", score_threshold=0.5)
    engine = CloakEngine(models_dir, torch.device("cpu"))

    variants = [
        ("baseline_resize_only", EoTConfig(use_resize_crop=True)),
        ("+blur", EoTConfig(use_resize_crop=True, use_blur=True)),
        ("+noise", EoTConfig(use_resize_crop=True, use_noise=True)),
        ("+diff_jpeg", EoTConfig(use_resize_crop=True, use_diff_jpeg=True)),
        ("+denoiser", EoTConfig(use_resize_crop=True, use_denoiser=True)),
    ]
    ablations = []
    for vname, eot_cfg in variants:
        cfg = CloakConfig(
            strength="medium",
            speed="balanced",
            model_set="full",
            rotate_models=False,
            lpips_weight=0.05,
            eot=eot_cfg,
        )
        res = eval_eot_variant(engine, models_dir, det, splits, landmarks_db, thresh, vname, cfg, n_people=5)
        print("ABLATION:", json.dumps(res), flush=True)
        ablations.append(res)

    pid0 = splits["development"][0]
    p0 = sorted((CFP_IMAGES / pid0 / "frontal").glob("*.jpg"))[0]
    lms0 = np.array(landmarks_db[f"{pid0}/frontal/{p0.name}"]["landmarks"], dtype=np.float32)
    ld0 = load_image(p0)

    speed_bench = {}
    for sp in ("fast", "balanced", "thorough"):
        cfg = CloakConfig(
            strength="medium",
            speed=sp,  # type: ignore[arg-type]
            model_set="full",
            rotate_models=False,
            lpips_weight=0.05,
            eot=EoTConfig(use_resize_crop=True),
        )
        r = engine.cloak_face_crop(ld0.tensor_nchw, lms0, cfg)
        speed_bench[sp] = {"elapsed_s": r.elapsed_s, "sec_per_step": r.sec_per_step, "peak_rss_mb": r.peak_rss_mb}
        print(f"SPEED {sp}:", speed_bench[sp], flush=True)

    tmp_dir = DATA_ROOT / "step5_tmp"
    tmp_dir.mkdir(exist_ok=True)
    big_t = torch.full((1, 3, 3000, 4000), 0.5, dtype=torch.float32)
    h0, w0 = ld0.tensor_nchw.shape[2], ld0.tensor_nchw.shape[3]
    y0, x0 = 1500 - h0 // 2, 2000 - w0 // 2
    big_t[:, :, y0 : y0 + h0, x0 : x0 + w0] = ld0.tensor_nchw
    lms_big = lms0 + np.array([x0, y0], dtype=np.float32)
    cfg_bal = CloakConfig(strength="medium", speed="balanced", model_set="full", rotate_models=False, lpips_weight=0.05, eot=EoTConfig(use_resize_crop=True))
    r_12mp = engine.cloak_face_crop(big_t, lms_big, cfg_bal)
    out_12mp = tmp_dir / "out_12mp.png"
    save_image_clean(r_12mp.cloaked_nchw, out_12mp, fmt="png")
    saved_12mp = load_image(out_12mp).tensor_nchw
    saved_linf = float((saved_12mp - big_t).abs().max().item())
    out_12mp.unlink(missing_ok=True)
    print(f"12MP: elapsed={r_12mp.elapsed_s}s peak_rss={r_12mp.peak_rss_mb}MB saved_linf={saved_linf:.5f}", flush=True)

    pid1 = splits["development"][1]
    p1 = sorted((CFP_IMAGES / pid1 / "frontal").glob("*.jpg"))[0]
    lms1 = np.array(landmarks_db[f"{pid1}/frontal/{p1.name}"]["landmarks"], dtype=np.float32)
    ld1 = load_image(p1)
    h1, w1 = ld1.tensor_nchw.shape[2], ld1.tensor_nchw.shape[3]
    grp = torch.zeros((1, 3, max(h0, h1), w0 + w1), dtype=torch.float32)
    grp[:, :, :h0, :w0] = ld0.tensor_nchw
    grp[:, :, :h1, w0 : w0 + w1] = ld1.tensor_nchw
    lms1_grp = lms1 + np.array([w0, 0], dtype=np.float32)
    t_grp0 = time.perf_counter()
    rg1 = engine.cloak_face_crop(grp, lms0, cfg_bal)
    rg2 = engine.cloak_face_crop(rg1.cloaked_nchw, lms1_grp, cfg_bal)
    grp_elapsed = round(time.perf_counter() - t_grp0, 2)
    grp_peak = max(rg1.peak_rss_mb, rg2.peak_rss_mb)
    print(f"GROUP (2 faces): elapsed={grp_elapsed}s peak_rss={grp_peak}MB", flush=True)

    rss_series = []
    for i in range(10):
        pid = splits["development"][i % len(splits["development"])]
        pi = sorted((CFP_IMAGES / pid / "frontal").glob("*.jpg"))[0]
        lmsi = np.array(landmarks_db[f"{pid}/frontal/{pi.name}"]["landmarks"], dtype=np.float32)
        ri = engine.cloak_face_crop(load_image(pi).tensor_nchw, lmsi, CloakConfig(strength="medium", speed="fast", model_set="full", rotate_models=False, lpips_weight=0.05, eot=EoTConfig(use_resize_crop=True)))
        rss_series.append({"photo": i + 1, "rss_mb": get_process_rss_mb(), "peak_mb": ri.peak_rss_mb, "elapsed_s": ri.elapsed_s})
    print("10-PHOTO LEAK CHECK:", rss_series, flush=True)

    out = {
        "ablations": ablations,
        "speed_bench": speed_bench,
        "photo_12mp": {"elapsed_s": r_12mp.elapsed_s, "peak_rss_mb": r_12mp.peak_rss_mb, "saved_linf": saved_linf},
        "group_2faces": {"elapsed_s": grp_elapsed, "peak_rss_mb": grp_peak},
        "leak_check_10": rss_series,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
