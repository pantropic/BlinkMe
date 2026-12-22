"""Step 6 Pass/Fail Test: Frozen settings, resumable, SFace run ONCE on CFP-FP test split."""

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
from blinkme.core.imageio import load_image, save_image_clean
from blinkme.core.transforms import EoTConfig, apply_real_jpeg
from blinkme.score.calibration import bootstrap_ci_by_identity, paired_cosine_shift
from blinkme.settings import get_data_dir

DATA_ROOT = Path.home() / "BlinkMeData"
CFP_IMAGES = DATA_ROOT / "cfp-fp" / "cfp-dataset" / "Data" / "Images"
SPLITS_PATH = DATA_ROOT / "cfp_splits.json"
LANDMARKS_PATH = DATA_ROOT / "cfp_landmarks.json"
THRESHOLDS_PATH = DATA_ROOT / "step3_thresholds.json"
WORK_DIR = DATA_ROOT / "step6_cloaked_test"
OUT_PATH = DATA_ROOT / "step6_sface_gate.json"

def main() -> None:
    configure_cpu_runtime()
    models_dir = get_data_dir() / "models"
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    landmarks_db = json.loads(LANDMARKS_PATH.read_text(encoding="utf-8"))
    sface_thresh = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))["sface_2021dec"]["threshold_01_fmr"]
    det = YuNetDetector(models_dir / "yunet_2023mar.onnx", score_threshold=0.5)

    test_pids = splits["test"][:50]
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Estimated time for {len(test_pids)} people (~78s each): ~{len(test_pids)*78/60:.1f} min", flush=True)

    cfg = CloakConfig(
        strength="medium",
        speed="balanced",
        model_set="full",
        rotate_models=False,
        lpips_weight=0.05,
        lpips_every=10,
        ortho_weight=0.0,
        step_size_ratio=0.125,
        early_stop_patience=0,
        eot=EoTConfig(use_resize_crop=True, use_diff_jpeg=True),
    )

    engine = CloakEngine(models_dir, torch.device("cpu"))
    times, peaks = [], []
    for idx, pid in enumerate(test_pids):
        out_png = WORK_DIR / f"{pid}_cloaked.png"
        if out_png.exists():
            continue
        p0 = sorted((CFP_IMAGES / pid / "frontal").glob("*.jpg"))[0]
        lms = landmarks_db.get(f"{pid}/frontal/{p0.name}", {}).get("landmarks")
        if lms is None:
            continue
        res = engine.cloak_face_crop(load_image(p0).tensor_nchw, np.array(lms, dtype=np.float32), cfg)
        save_image_clean(res.cloaked_nchw, out_png, fmt="png")
        times.append(res.elapsed_s)
        peaks.append(res.peak_rss_mb)
        if (idx + 1) % 10 == 0:
            print(f"Cloaked {idx+1}/{len(test_pids)} (last={res.elapsed_s}s, peak={res.peak_rss_mb}MB)", flush=True)

    engine.unload_lpips()
    gc.collect()

    sface = load_embedder("sface_2021dec", models_dir, torch.device("cpu"))
    undetected_orig = 0
    undetected_cloak = 0

    pair_pids: list[str] = []
    orig_scores: list[float] = []
    cloak_scores: list[float] = []

    with torch.inference_mode():
        for pid in test_pids:
            out_png = WORK_DIR / f"{pid}_cloaked.png"
            if not out_png.exists():
                continue
            files = sorted((CFP_IMAGES / pid / "frontal").glob("*.jpg"))
            p0 = files[0]
            refs = files[1:]

            ref_vecs = []
            for rp in refs:
                rlms = landmarks_db.get(f"{pid}/frontal/{rp.name}", {}).get("landmarks")
                if rlms is None:
                    continue
                rcrop = align_face_differentiable(load_image(rp).tensor_nchw, np.array(rlms, dtype=np.float32))
                ref_vecs.append(sface.embed(rcrop).squeeze(0).numpy())
            if not ref_vecs:
                continue

            oj70 = apply_real_jpeg(load_image(p0).tensor_nchw, quality=70)
            u8_o = np.rint(oj70.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            do = det.detect(u8_o)
            if not do:
                undetected_orig += 1
                continue
            vo = sface.embed(align_face_differentiable(oj70, do[0].landmarks_5pt)).squeeze(0).numpy()

            cj70 = apply_real_jpeg(load_image(out_png).tensor_nchw, quality=70)
            u8_c = np.rint(cj70.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            dc = det.detect(u8_c)
            if not dc:
                undetected_cloak += 1
                continue
            vc = sface.embed(align_face_differentiable(cj70, dc[0].landmarks_5pt)).squeeze(0).numpy()

            for vr in ref_vecs:
                pair_pids.append(pid)
                orig_scores.append(float(np.dot(vo, vr)))
                cloak_scores.append(float(np.dot(vc, vr)))

    sface.unload()
    os_arr = np.array(orig_scores)
    cs_arr = np.array(cloak_scores)
    orig_matches = (os_arr >= sface_thresh).astype(np.float64)
    cloak_matches = (cs_arr >= sface_thresh).astype(np.float64)

    n_people_eval = len(set(pair_pids))
    ci_orig = bootstrap_ci_by_identity(pair_pids, orig_matches, n_people=n_people_eval, n_photos=n_people_eval, n_boot=500)
    ci_cloak = bootstrap_ci_by_identity(pair_pids, cloak_matches, n_people=n_people_eval, n_photos=n_people_eval, n_boot=500)
    shift = paired_cosine_shift(os_arr, cs_arr)

    passed = ci_cloak.estimate <= 0.5 * ci_orig.estimate
    report = {
        "sface_threshold_01_fmr": sface_thresh,
        "n_people": n_people_eval,
        "n_pairs": len(pair_pids),
        "undetected_orig_j70": undetected_orig,
        "undetected_cloak_j70": undetected_cloak,
        "orig_j70_match_rate": round(ci_orig.estimate, 4),
        "orig_j70_ci95": [round(ci_orig.ci_low, 4), round(ci_orig.ci_high, 4)],
        "cloak_j70_match_rate": round(ci_cloak.estimate, 4),
        "cloak_j70_ci95": [round(ci_cloak.ci_low, 4), round(ci_cloak.ci_high, 4)],
        "paired_cosine_shift": shift,
        "passed_halved_target": passed,
        "mean_cloak_time_s": round(float(np.mean(times)), 2) if times else None,
        "peak_rss_mb": round(float(max(peaks)), 1) if peaks else None,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)

if __name__ == "__main__":
    main()
