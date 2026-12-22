"""Step 3 Test Bench: CFP-FP detection, embedding caching, model accuracy, and 0.1% FMR thresholds."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from PIL import Image

from blinkme.core.backbones import load_embedder
from blinkme.core.detect import YuNetDetector, align_face_differentiable
from blinkme.core.imageio import load_image
from blinkme.score.calibration import LogisticCalibrator, compute_fmr_threshold
from blinkme.settings import get_data_dir

DATA_ROOT = Path.home() / "BlinkMeData"
CFP_IMAGES = DATA_ROOT / "cfp-fp" / "cfp-dataset" / "Data" / "Images"
CACHE_DIR = DATA_ROOT / "emb_cache"
LANDMARKS_PATH = DATA_ROOT / "cfp_landmarks.json"
SPLITS_PATH = DATA_ROOT / "cfp_splits.json"
THRESHOLDS_PATH = DATA_ROOT / "step3_thresholds.json"

def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)

def build_splits() -> dict[str, list[str]]:
    if SPLITS_PATH.exists():
        return json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    people = sorted([p.name for p in CFP_IMAGES.iterdir() if p.is_dir()])
    assert len(people) == 500, f"Expected 500 CFP-FP people, got {len(people)}"
    rng = np.random.default_rng(42)
    rng.shuffle(people)
    splits = {
        "development": sorted(people[:30]),
        "threshold": sorted(people[30:200]),
        "calibration": sorted(people[200:350]),
        "test": sorted(people[350:]),
    }
    SPLITS_PATH.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits

def detect_all_landmarks() -> dict[str, dict[str, object]]:
    if LANDMARKS_PATH.exists():
        return json.loads(LANDMARKS_PATH.read_text(encoding="utf-8"))

    models_dir = get_data_dir() / "models"
    det = YuNetDetector(models_dir / "yunet_2023mar.onnx", score_threshold=0.5)
    records: dict[str, dict[str, object]] = {}
    t0 = time.perf_counter()
    detected_f = 0
    total_f = 0
    detected_p = 0
    total_p = 0

    for person_dir in sorted(CFP_IMAGES.iterdir()):
        if not person_dir.is_dir():
            continue
        pid = person_dir.name
        for view in ("frontal", "profile"):
            vdir = person_dir / view
            if not vdir.exists():
                continue
            for img_path in sorted(vdir.glob("*.jpg")):
                rel = f"{pid}/{view}/{img_path.name}"
                with Image.open(img_path) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                dets = det.detect(arr)
                if view == "frontal":
                    total_f += 1
                else:
                    total_p += 1
                if dets:
                    if view == "frontal":
                        detected_f += 1
                    else:
                        detected_p += 1
                    records[rel] = {
                        "person_id": pid,
                        "view": view,
                        "landmarks": dets[0].landmarks_5pt.tolist(),
                        "score": dets[0].score,
                    }
                else:
                    records[rel] = {"person_id": pid, "view": view, "landmarks": None, "score": 0.0}

    elapsed = time.perf_counter() - t0
    print(
        f"YuNet CFP-FP: frontal {detected_f}/{total_f}, profile {detected_p}/{total_p} "
        f"in {elapsed:.1f}s (RSS={_rss_mb()} MB)"
    )
    LANDMARKS_PATH.write_text(json.dumps(records), encoding="utf-8")
    return records

def compute_and_cache_embeddings(
    model_name: str,
    landmarks_db: dict[str, dict[str, object]],
    splits: dict[str, list[str]],
    *,
    exclude_splits: set[str] | None = None,
) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / f"{model_name}.npz"
    if out_path.exists():
        return out_path

    allowed_pids = set()
    for sname, pids in splits.items():
        if exclude_splits and sname in exclude_splits:
            continue
        allowed_pids.update(pids)

    models_dir = get_data_dir() / "models"
    embedder = load_embedder(model_name, models_dir, torch.device("cpu"))
    keys: list[str] = []
    embs: list[np.ndarray] = []

    t0 = time.perf_counter()
    items = [
        (rel, info)
        for rel, info in landmarks_db.items()
        if info["person_id"] in allowed_pids and info["landmarks"] is not None
    ]
    batch_size = 32
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            crops: list[torch.Tensor] = []
            for rel, info in chunk:
                loaded = load_image(CFP_IMAGES / rel)
                lms = np.array(info["landmarks"], dtype=np.float32)
                crops.append(align_face_differentiable(loaded.tensor_nchw, lms, output_size=(112, 112)))
            batch_t = torch.cat(crops, dim=0)
            vecs = embedder.embed(batch_t).cpu().numpy().astype(np.float32)
            for (rel, _), vec in zip(chunk, vecs):
                keys.append(rel)
                embs.append(vec)

    embedder.unload()
    gc.collect()
    mat = np.stack(embs, axis=0)
    np.savez_compressed(out_path, keys=np.array(keys), embeddings=mat)
    print(f"Cached {model_name}: {mat.shape} in {time.perf_counter()-t0:.1f}s (RSS={_rss_mb()} MB)", flush=True)
    return out_path

def evaluate_threshold_and_calibration(
    model_name: str,
    emb_path: Path,
    landmarks_db: dict[str, dict[str, object]],
    splits: dict[str, list[str]],
) -> dict[str, object]:
    data = np.load(emb_path, allow_pickle=False)
    keys = [str(k) for k in data["keys"]]
    mat = data["embeddings"].astype(np.float64)
    key_to_idx = {k: i for i, k in enumerate(keys)}

    def get_view_items(split_name: str, view: str) -> tuple[list[str], np.ndarray]:
        pids_set = set(splits[split_name])
        pids_out: list[str] = []
        vecs: list[np.ndarray] = []
        for k in keys:
            info = landmarks_db[k]
            if info["person_id"] in pids_set and info["view"] == view:
                pids_out.append(str(info["person_id"]))
                vecs.append(mat[key_to_idx[k]])
        return pids_out, np.stack(vecs, axis=0)

    th_pids, th_vecs = get_view_items("threshold", "frontal")
    sim_th = th_vecs @ th_vecs.T
    pid_arr = np.array(th_pids)
    diff_mask = pid_arr[:, None] != pid_arr[None, :]
    tri_mask = np.triu(np.ones_like(diff_mask, dtype=bool), k=1) & diff_mask
    neg_scores_th = sim_th[tri_mask]
    thresh_01 = compute_fmr_threshold(neg_scores_th, target_fmr=0.001)

    unique_th_pids = sorted(set(th_pids))
    pid_to_indices = {p: [i for i, x in enumerate(th_pids) if x == p] for p in unique_th_pids}
    rng = np.random.default_rng(42)
    boot_thresh = []
    for _ in range(200):
        sampled = rng.choice(unique_th_pids, size=len(unique_th_pids), replace=True)
        idx_groups = [pid_to_indices[str(p)] for p in sampled]
        all_idx = np.concatenate(idx_groups)
        sub_sim = sim_th[np.ix_(all_idx, all_idx)]
        sampled_pids = np.concatenate([np.full(len(g), str(p)) for p, g in zip(sampled, idx_groups)])
        m = (sampled_pids[:, None] != sampled_pids[None, :]) & np.triu(np.ones_like(sub_sim, dtype=bool), k=1)
        boot_thresh.append(float(np.quantile(sub_sim[m], 0.999, method="higher")))

    cal_pids, cal_vecs = get_view_items("calibration", "frontal")
    sim_cal = cal_vecs @ cal_vecs.T
    cal_arr = np.array(cal_pids)
    upper = np.triu(np.ones_like(sim_cal, dtype=bool), k=1)
    gen_scores = sim_cal[upper & (cal_arr[:, None] == cal_arr[None, :])]
    imp_scores = sim_cal[upper & (cal_arr[:, None] != cal_arr[None, :])]

    rng_cal = np.random.default_rng(99)
    imp_sub = rng_cal.choice(imp_scores, size=len(gen_scores), replace=False)
    cal = LogisticCalibrator().fit(
        np.concatenate([gen_scores, imp_sub]),
        np.concatenate([np.ones(len(gen_scores)), np.zeros(len(imp_sub))]),
    )
    all_cal_scores = np.concatenate([gen_scores, imp_sub])
    all_cal_labels = np.concatenate([np.ones(len(gen_scores)), np.zeros(len(imp_sub))])
    ece = LogisticCalibrator.expected_calibration_error(cal.predict_proba(all_cal_scores), all_cal_labels)

    tpr_at_01_fmr = float(np.mean(gen_scores >= thresh_01))
    actual_fmr_cal = float(np.mean(imp_scores >= thresh_01))
    bal_acc = 0.5 * (tpr_at_01_fmr + (1.0 - actual_fmr_cal))

    prof_pids, prof_vecs = get_view_items("calibration", "profile")
    sim_fp = cal_vecs @ prof_vecs.T
    fp_gen_mask = cal_arr[:, None] == np.array(prof_pids)[None, :]
    fp_tpr = float(np.mean(sim_fp[fp_gen_mask] >= thresh_01))

    return {
        "threshold_01_fmr": thresh_01,
        "threshold_ci95": [float(np.quantile(boot_thresh, 0.025)), float(np.quantile(boot_thresh, 0.975))],
        "threshold_counts": {
            "n_people": len(unique_th_pids),
            "n_photos": len(th_pids),
            "n_impostor_pairs": int(neg_scores_th.size),
        },
        "calibration_counts": {
            "n_people": len(set(cal_pids)),
            "n_photos": len(cal_pids),
            "n_genuine_pairs": int(gen_scores.size),
            "n_impostor_pairs": int(imp_scores.size),
        },
        "cal_tpr_at_01_fmr_frontal": round(tpr_at_01_fmr, 4),
        "cal_actual_fmr_frontal": round(actual_fmr_cal, 5),
        "cal_tpr_at_01_fmr_profile": round(fp_tpr, 4),
        "cal_bal_acc_at_01_fmr": round(bal_acc, 4),
        "cal_ece": round(ece, 4),
        "calibrator_coef": cal.coef_,
        "calibrator_intercept": cal.intercept_,
    }

def main() -> None:
    splits = build_splits()
    landmarks_db = detect_all_landmarks()
    results: dict[str, object] = {}

    for name in [
        "facenet_vggface2",
        "adaface_ir18_webface4m",
        "adaface_ir50_webface4m",
        "arcface_w600k_r50",
        "curricularface_ir101",
        "sface_2021dec",
    ]:
        excl = {"test", "development"} if name == "sface_2021dec" else None
        emb_path = compute_and_cache_embeddings(name, landmarks_db, splits, exclude_splits=excl)
        res = evaluate_threshold_and_calibration(name, emb_path, landmarks_db, splits)
        results[name] = res
        print(
            f"{name}: thresh@0.1%FMR={res['threshold_01_fmr']:.4f} "
            f"CI95={[round(x,4) for x in res['threshold_ci95']]} "
            f"FrontalTPR={res['cal_tpr_at_01_fmr_frontal']:.4f} "
            f"ProfileTPR={res['cal_tpr_at_01_fmr_profile']:.4f} "
            f"ECE={res['cal_ece']:.4f} "
            f"(neg_pairs={res['threshold_counts']['n_impostor_pairs']})"
        )

    THRESHOLDS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved thresholds to", THRESHOLDS_PATH)

if __name__ == "__main__":
    main()
