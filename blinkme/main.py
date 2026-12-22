"""Application entry point with multiprocessing freeze_support, --self-test, and --cloak-cli."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import platform
import sys
from pathlib import Path

def _attach_windows_console() -> None:
    """Attach to parent console on Windows so CLI flags print in GUI builds."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        if kernel32.AttachConsole(-1):
            sys.stdout = open("CONOUT$", "w", encoding="utf-8", buffering=1)
            sys.stderr = open("CONOUT$", "w", encoding="utf-8", buffering=1)
    except Exception:
        pass

def run_self_test() -> dict[str, object]:
    """Verify Python, PyTorch, PySide6, device selection, RAM, and a fwd/bwd pass."""
    import psutil
    import PySide6
    import torch

    from blinkme import __version__
    from blinkme.core.device import probe_gpu_works, select_device
    from blinkme.settings import AppSettings, get_data_dir

    settings = AppSettings.load()
    sel = select_device(settings.device_preference, force_retest=False)

    dev = torch.device(sel.device)
    x = torch.randn(1, 3, 64, 64, device=dev, requires_grad=True)
    w = torch.randn(8, 3, 3, 3, device=dev, requires_grad=True)
    y = torch.nn.functional.conv2d(x, w, padding=1)
    loss = (y ** 2).mean()
    loss.backward()

    grad_ok = bool(
        x.grad is not None
        and w.grad is not None
        and torch.isfinite(x.grad).all()
        and torch.isfinite(w.grad).all()
    )
    probe_ok, probe_msg = probe_gpu_works(sel.device)
    proc = psutil.Process()
    rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    avail_ram_mb = round(psutil.virtual_memory().available / (1024 * 1024), 2)

    report: dict[str, object] = {
        "app_version": __version__,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "pyside6_version": PySide6.__version__,
        "chosen_device": sel.device,
        "from_cache": sel.from_cache,
        "reason": sel.reason,
        "cpu_step_ms": sel.cpu_step_ms,
        "gpu_step_ms": sel.gpu_step_ms,
        "rss_ram_mb": rss_mb,
        "available_system_ram_mb": avail_ram_mb,
        "forward_backward_loss": round(float(loss.detach().cpu().item()), 6),
        "grad_finite": grad_ok,
        "probe_ok": probe_ok,
        "probe_msg": probe_msg,
        "data_dir": str(get_data_dir()),
    }
    return report

def run_cloak_cli(input_path: Path, output_path: Path, model_set: str, speed: str) -> int:
    """Headless cloaking command for automated installed-app verification."""
    import numpy as np
    import torch

    from blinkme.core.cloak import CloakConfig, CloakEngine
    from blinkme.core.detect import YuNetDetector
    from blinkme.core.device import select_device
    from blinkme.core.imageio import load_image, save_image_clean
    from blinkme.core.transforms import EoTConfig
    from blinkme.settings import get_models_dir

    models_dir = get_models_dir()
    det = YuNetDetector(models_dir / "yunet_2023mar.onnx", score_threshold=0.5)
    loaded = load_image(input_path)
    u8 = np.rint(loaded.tensor_nchw.squeeze(0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    faces = det.detect(u8)
    if not faces:
        print(json.dumps({"ok": False, "message": "No face detected"}), flush=True)
        return 1

    sel = select_device("auto")
    engine = CloakEngine(models_dir, torch.device(sel.device))
    res = engine.cloak_face_crop(
        loaded.tensor_nchw,
        faces[0].landmarks_5pt,
        CloakConfig(
            strength="medium",
            speed=speed,  # type: ignore[arg-type]
            model_set=model_set,  # type: ignore[arg-type]
            eot=EoTConfig(use_resize_crop=True, use_diff_jpeg=True),
        ),
    )
    save_image_clean(res.cloaked_nchw, output_path, fmt="png")
    print(json.dumps({
        "ok": True,
        "output": str(output_path),
        "elapsed_s": res.elapsed_s,
        "peak_rss_mb": res.peak_rss_mb,
        "max_linf_pixel": res.max_linf_pixel,
        "ssim": res.ssim_score,
        "lpips": res.lpips_score,
    }), flush=True)
    return 0

def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(prog="blinkme", add_help=True)
    parser.add_argument("--self-test", action="store_true", help="Run headless verification and exit.")
    parser.add_argument("--cloak-cli", nargs=2, metavar=("INPUT", "OUTPUT"), help="Cloak one photo headlessly.")
    parser.add_argument("--model-set", choices=["light", "full"], default="light")
    parser.add_argument("--speed", choices=["fast", "balanced", "thorough"], default="fast")
    args, qt_args = parser.parse_known_args(argv)

    if args.self_test:
        _attach_windows_console()
        report = run_self_test()
        from blinkme.settings import get_data_dir

        out_file: Path = get_data_dir() / "self_test_report.json"
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report.get("grad_finite") and report.get("probe_ok") else 1

    if args.cloak_cli:
        _attach_windows_console()
        import traceback
        from blinkme.settings import get_data_dir

        report_path = get_data_dir() / "cloak_cli_report.json"
        try:
            rc = run_cloak_cli(Path(args.cloak_cli[0]), Path(args.cloak_cli[1]), args.model_set, args.speed)
            report_path.write_text(json.dumps({"ok": rc == 0, "rc": rc}, indent=2), encoding="utf-8")
            return rc
        except Exception as exc:
            report_path.write_text(
                json.dumps({"ok": False, "error": str(exc), "traceback": traceback.format_exc()}, indent=2),
                encoding="utf-8",
            )
            print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
            return 1

    from PySide6.QtWidgets import QApplication

    from blinkme import __app_name__, __version__
    from blinkme.ui.theme import apply_base_theme
    from blinkme.ui.windows import MainWindow

    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName(__app_name__)
    app.setApplicationVersion(__version__)
    apply_base_theme(app)

    window = MainWindow()
    window.show()
    return app.exec()

if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
