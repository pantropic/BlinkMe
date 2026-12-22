"""Subprocess workers using 'spawn' so heavy work never freezes the UI."""

from __future__ import annotations

import gc
import multiprocessing
import queue
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Any

import numpy as np
import torch

from blinkme.core.cloak import (
    CloakConfig,
    CloakEngine,
    apply_solid_cover,
    get_free_ram_mb,
)
from blinkme.core.detect import YuNetDetector
from blinkme.core.device import ForcedGpuError, select_device
from blinkme.core.imageio import (
    clean_image_metadata_only,
    infer_output_format,
    load_image,
    save_image_clean,
    verify_saved_metadata,
)
from blinkme.core.refstore import ReferenceStore
from blinkme.core.transforms import EoTConfig
from blinkme.downloads import download_model_from_catalog, missing_models_for_set
from blinkme.score.evaluate import score_cloaked_photo
from blinkme.settings import DevicePreference, get_data_dir, get_models_dir

def _device_probe_entry(
    preference: DevicePreference,
    force_retest: bool,
    out_queue: Queue[dict[str, Any]],
) -> None:
    try:
        selection = select_device(preference=preference, force_retest=force_retest)
        out_queue.put({"ok": True, "selection": selection.to_dict()})
    except ForcedGpuError as exc:
        out_queue.put({"ok": False, "error_type": "forced_gpu", "message": str(exc)})
    except Exception as exc:
        out_queue.put({"ok": False, "error_type": "error", "message": str(exc)})

def _download_model_entry(
    model_key: str,
    models_dir_str: str,
    out_queue: Queue[dict[str, Any]],
) -> None:
    try:
        def on_progress(done: int, total: int) -> None:
            out_queue.put({"type": "progress", "done": done, "total": total})

        dest = download_model_from_catalog(
            model_key,
            Path(models_dir_str),
            progress_cb=on_progress,
        )
        out_queue.put({"type": "done", "ok": True, "path": str(dest)})
    except Exception as exc:
        out_queue.put({"type": "done", "ok": False, "message": str(exc)})

def _protect_photo_entry(
    photo_path_str: str,
    preview_out_str: str,
    strength: str,
    speed: str,
    model_set: str,
    solid_cover: bool,
    device_pref: DevicePreference,
    data_dir_str: str,
    out_queue: Queue[dict[str, Any]],
    strip_metadata: bool = True,
    clean_only: bool = False,
) -> None:
    import traceback

    data_dir = Path(data_dir_str)
    log_file = data_dir / "worker_last.log"

    def _log(msg: str) -> None:
        try:
            with log_file.open("a", encoding="utf-8") as lf:
                lf.write(msg + "\n")
        except OSError:
            pass

    try:
        log_file.write_text(f"Starting protection for: {photo_path_str}\n", encoding="utf-8")
        photo_path = Path(photo_path_str)
        preview_out = Path(preview_out_str)
        models_dir = get_models_dir(data_dir)
        _log(
            f"models_dir={models_dir} model_set={model_set} solid_cover={solid_cover} "
            f"strip_metadata={strip_metadata} clean_only={clean_only}"
        )

        if clean_only:
            out_queue.put({"type": "status", "message": "Removing hidden details (no cloaking)..."})
            out_fmt = infer_output_format(preview_out, default="png")
            meta_report = clean_image_metadata_only(
                photo_path,
                preview_out,
                strip_metadata=strip_metadata,
                fmt=out_fmt,
            )
            _log(f"DONE clean_only ok=True removed={meta_report.removed_items} kept={meta_report.kept_items}")
            headline = (
                "Clean only complete: hidden details removed (no cloaking applied)."
                if strip_metadata
                else "Clean only complete: thumbnails removed and orientation fixed; other metadata kept."
            )
            out_queue.put({
                "type": "done",
                "ok": True,
                "preview_path": str(preview_out),
                "orig_path": str(photo_path),
                "solid_cover": False,
                "clean_only": True,
                "elapsed_s": 0.1,
                "peak_rss_mb": 0.0,
                "metadata_report": meta_report.to_dict(),
                "score_card": {
                    "status": "clean_only",
                    "headline": headline,
                    "disclaimer": "Metadata check verified by reopening the saved file.",
                    "difficulty_score": None,
                    "visible_change_0_100": 0.0,
                    "visible_change_formula": "No cloaking applied (clean only)",
                    "lpips_score": 0.0,
                    "ssim_score": 1.0,
                    "max_linf_pixel": 0.0,
                    "model_scores": [],
                    "jpeg_note": meta_report.warning or "Original photo untouched.",
                    "vision_ai_status": "Unavailable (off by default — not enabled in v1)",
                },
            })
            return

        if not solid_cover:
            missing = missing_models_for_set(model_set, models_dir)
            if missing:
                names = ", ".join(m.display_name for m in missing)
                msg = f"Missing required models: {names}. Open the Settings tab to download them."
                _log(msg)
                out_queue.put({"type": "done", "ok": False, "message": msg})
                return

        yunet_path = models_dir / "yunet_2023mar.onnx"
        if not yunet_path.exists():
            msg = "YuNet face detector is missing. Open the Settings tab to download it."
            _log(msg)
            out_queue.put({"type": "done", "ok": False, "message": msg})
            return

        free_mb = get_free_ram_mb()
        if free_mb < 600.0:
            out_queue.put({
                "type": "status",
                "message": f"Low free memory ({free_mb:.0f} MB). Consider closing other apps; using safe low-memory path.",
            })

        out_queue.put({"type": "status", "message": "Loading photo and detecting faces..."})
        loaded = load_image(photo_path)
        u8 = np.rint(loaded.tensor_nchw.squeeze(0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        det = YuNetDetector(yunet_path, score_threshold=0.5)
        faces = det.detect(u8)
        if not faces:
            msg = "No face detected in this photo. Try a clearer, well-lit photo facing the camera."
            _log(msg)
            out_queue.put({"type": "done", "ok": False, "message": msg})
            return

        target_face = faces[0]
        x1, y1, x2, y2 = target_face.bbox_xyxy
        if not solid_cover and ((x2 - x1) < 32 or (y2 - y1) < 32):
            msg = "The detected face is very small (under 32 px). Try a closer or higher-resolution photo."
            _log(msg)
            out_queue.put({"type": "done", "ok": False, "message": msg})
            return

        if solid_cover:
            out_queue.put({"type": "status", "message": f"Applying solid cover over {len(faces)} detected face(s)..."})
            covered = loaded.tensor_nchw
            for face in faces:
                covered = apply_solid_cover(covered, face.bbox_xyxy)
            save_image_clean(
                covered,
                preview_out,
                fmt=infer_output_format(preview_out, default="png"),
                strip_metadata=strip_metadata,
                source_path=photo_path,
            )
            meta_report = verify_saved_metadata(preview_out, photo_path, strip_metadata=strip_metadata)
            _log(f"Solid cover applied to {len(faces)} face(s).")
            out_queue.put({
                "type": "done",
                "ok": True,
                "preview_path": str(preview_out),
                "orig_path": str(photo_path),
                "solid_cover": True,
                "clean_only": False,
                "elapsed_s": 0.1,
                "peak_rss_mb": 0.0,
                "metadata_report": meta_report.to_dict(),
                "score_card": {
                    "status": "solid_cover",
                    "headline": f"Covered {len(faces)} detected face(s) with a solid opaque block.",
                    "disclaimer": "Estimated for the tested models, not for all face recognition systems",
                    "difficulty_score": 100.0,
                    "visible_change_0_100": 100.0,
                    "visible_change_formula": "Solid opaque cover",
                    "lpips_score": 1.0,
                    "ssim_score": 0.0,
                    "max_linf_pixel": 1.0,
                    "model_scores": [],
                    "jpeg_note": "Solid cover survives compression and resizing.",
                    "vision_ai_status": "Unavailable (off by default — not enabled in v1)",
                },
            })
            return

        sel = select_device(device_pref, data_dir=data_dir)
        dev = torch.device(sel.device)
        engine = CloakEngine(models_dir, dev)
        cfg = CloakConfig(
            strength=strength,  # type: ignore[arg-type]
            speed=speed,  # type: ignore[arg-type]
            model_set=model_set,  # type: ignore[arg-type]
            rotate_models=False,
            lpips_weight=0.05,
            lpips_every=10,
            eot=EoTConfig(use_resize_crop=True, use_diff_jpeg=True),
        )

        def on_step(step: int, total: int, eta_s: float, rss_mb: float) -> None:
            out_queue.put({
                "type": "progress",
                "step": step,
                "total": total,
                "eta_s": round(eta_s, 1),
                "rss_mb": round(rss_mb, 1),
            })

        multi_note = f" (main of {len(faces)} faces)" if len(faces) > 1 else ""
        out_queue.put({"type": "status", "message": f"Protecting face{multi_note} ({model_set.upper()}, {speed}, {strength}) on {sel.device.upper()}..."})
        res = engine.cloak_face_crop(loaded.tensor_nchw, target_face.landmarks_5pt, cfg, progress_cb=on_step)
        engine.unload_lpips()
        gc.collect()

        save_image_clean(
            res.cloaked_nchw,
            preview_out,
            fmt=infer_output_format(preview_out, default="png"),
            strip_metadata=strip_metadata,
            source_path=photo_path,
        )
        meta_report = verify_saved_metadata(preview_out, photo_path, strip_metadata=strip_metadata)

        out_queue.put({"type": "status", "message": "Scoring protected photo against reference photos..."})
        store = ReferenceStore(data_dir)
        entries = store.list_entries()
        ref_bytes = []
        for e in entries:
            try:
                ref_bytes.append(store.read_decrypted_bytes(e.ref_id))
            except Exception:
                continue

        card = score_cloaked_photo(
            loaded.tensor_nchw,
            res.cloaked_nchw,
            target_face.landmarks_5pt,
            ref_bytes,
            models_dir,
            lpips_score=res.lpips_score,
            ssim_score=res.ssim_score,
            max_linf_pixel=res.max_linf_pixel,
            device=dev,
        )

        _log(
            f"DONE ok=True elapsed_s={res.elapsed_s} peak_rss_mb={res.peak_rss_mb} "
            f"max_linf={res.max_linf_pixel} status={card.status}"
        )
        out_queue.put({
            "type": "done",
            "ok": True,
            "preview_path": str(preview_out),
            "orig_path": str(photo_path),
            "solid_cover": False,
            "clean_only": False,
            "elapsed_s": res.elapsed_s,
            "peak_rss_mb": res.peak_rss_mb,
            "low_ram_warning": res.low_ram_warning,
            "metadata_report": meta_report.to_dict(),
            "score_card": card.to_dict(),
        })
    except Exception as exc:
        _log(f"ERROR: {exc}\n{traceback.format_exc()}")
        out_queue.put({"type": "done", "ok": False, "message": str(exc)})

class SpawnWorkerBase:
    """Base wrapper for a cancelable spawned subprocess."""

    def __init__(self, target: Any, args: tuple[Any, ...]) -> None:
        self._ctx = multiprocessing.get_context("spawn")
        self._queue: Queue[dict[str, Any]] = self._ctx.Queue()
        self._proc = self._ctx.Process(target=target, args=(*args, self._queue), daemon=True)

    def start(self) -> None:
        self._proc.start()

    def is_alive(self) -> bool:
        return self._proc.is_alive()

    def drain(self) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = []
        while True:
            try:
                msgs.append(self._queue.get_nowait())
            except queue.Empty:
                break
        if not msgs and not self._proc.is_alive() and self._proc.exitcode not in (None, 0):
            msgs.append({
                "type": "done",
                "ok": False,
                "error_type": "crash",
                "message": f"Worker exited unexpectedly (code {self._proc.exitcode}).",
            })
        return msgs

    def cancel(self) -> None:
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=2.0)
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join(timeout=2.0)

    def join(self, timeout: float | None = None) -> None:
        self._proc.join(timeout=timeout)

class DeviceProbeProcess(SpawnWorkerBase):
    def __init__(self, preference: DevicePreference, *, force_retest: bool = False) -> None:
        super().__init__(_device_probe_entry, (preference, force_retest))

    def poll_result(self) -> dict[str, Any] | None:
        msgs = self.drain()
        return msgs[-1] if msgs else None

class DownloadModelProcess(SpawnWorkerBase):
    def __init__(self, model_key: str, models_dir: Path | None = None) -> None:
        super().__init__(_download_model_entry, (model_key, str(models_dir or get_models_dir())))

class ProtectPhotoProcess(SpawnWorkerBase):
    def __init__(
        self,
        photo_path: Path,
        preview_out: Path,
        *,
        strength: str = "medium",
        speed: str = "balanced",
        model_set: str = "full",
        solid_cover: bool = False,
        device_pref: DevicePreference = "auto",
        data_dir: Path | None = None,
        strip_metadata: bool = True,
        clean_only: bool = False,
    ) -> None:
        super().__init__(
            _protect_photo_entry,
            (
                str(photo_path),
                str(preview_out),
                strength,
                speed,
                model_set,
                solid_cover,
                device_pref,
                str(data_dir or get_data_dir()),
            ),
        )
        self._proc = self._ctx.Process(
            target=_protect_photo_entry,
            args=(
                str(photo_path),
                str(preview_out),
                strength,
                speed,
                model_set,
                solid_cover,
                device_pref,
                str(data_dir or get_data_dir()),
                self._queue,
                strip_metadata,
                clean_only,
            ),
            daemon=True,
        )
