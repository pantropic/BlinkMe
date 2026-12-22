"""Standalone benchmark script for the user to run with Antigravity closed."""

from __future__ import annotations

import platform
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from blinkme.core.cloak import CloakConfig, CloakEngine, get_free_ram_mb
from blinkme.core.device import configure_cpu_runtime
from blinkme.core.transforms import EoTConfig
from blinkme.settings import get_data_dir

def main() -> None:
    configure_cpu_runtime()
    models_dir = get_data_dir() / "models"
    free_before = get_free_ram_mb()

    img = torch.rand(1, 3, 512, 512, dtype=torch.float32)
    lms = np.array(
        [[210.0, 220.0], [302.0, 220.0], [256.0, 270.0], [218.0, 320.0], [294.0, 320.0]],
        dtype=np.float32,
    )
    engine = CloakEngine(models_dir, torch.device("cpu"))
    cfg = CloakConfig(
        strength="medium",
        speed="balanced",
        model_set="full",
        rotate_models=False,
        lpips_weight=0.05,
        eot=EoTConfig(use_resize_crop=True),
    )

    t0 = time.perf_counter()
    res = engine.cloak_face_crop(img, lms, cfg)
    total_s = round(time.perf_counter() - t0, 2)
    free_after = get_free_ram_mb()

    lines = [
        f"BlinkMe Standalone 8 GB Benchmark ({platform.platform()})",
        f"Free RAM before: {free_before:.1f} MB",
        f"Free RAM after:  {free_after:.1f} MB",
        f"Elapsed (Balanced 100 steps, FULL): {total_s:.2f} s ({res.sec_per_step:.4f} s/step)",
        f"Peak process RSS: {res.peak_rss_mb:.1f} MB",
        f"SSIM: {res.ssim_score:.4f} | LPIPS: {res.lpips_score:.4f}",
    ]
    out_text = "\n".join(lines) + "\n"
    out_file = Path(__file__).resolve().parent.parent / "benchmark_results.txt"
    out_file.write_text(out_text, encoding="utf-8")
    print(out_text)

if __name__ == "__main__":
    main()
