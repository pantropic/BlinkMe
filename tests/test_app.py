"""Application tests: encrypted reference store, reports, manual SHA-256 import, and scoring guards."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

from blinkme.core.refstore import ReferenceStore
from blinkme.downloads import MODEL_CATALOG, import_manual_model
from blinkme.score.evaluate import (
    SCORE_DISCLAIMER,
    VISIBLE_CHANGE_FORMULA,
    PhotoScoreCard,
    compute_visible_change_0_100,
    score_cloaked_photo,
)
from blinkme.score.report import export_html_report, export_json_report

def test_reference_store_encrypts_and_preserves_original(tmp_path: Path) -> None:
    src = tmp_path / "me.png"
    payload = b"synthetic-image-bytes-123456"
    src.write_bytes(payload)
    orig_hash = hashlib.sha256(payload).hexdigest()

    store = ReferenceStore(tmp_path / "appdata")
    entry = store.add_photo(src)
    assert len(store.list_entries()) == 1

    enc_file = tmp_path / "appdata" / "references" / f"{entry.ref_id}.enc"
    assert enc_file.exists()
    assert enc_file.read_bytes() != payload
    assert store.read_decrypted_bytes(entry.ref_id) == payload
    assert hashlib.sha256(src.read_bytes()).hexdigest() == orig_hash

    store.remove_photo(entry.ref_id)
    assert store.list_entries() == []
    assert not enc_file.exists()

def test_score_card_not_enough_data_and_exports(tmp_path: Path) -> None:
    import numpy as np

    orig = torch.full((1, 3, 128, 128), 0.5)
    lms = np.array([[48, 52], [80, 52], [64, 68], [52, 84], [76, 84]], dtype=np.float32)
    card = score_cloaked_photo(
        orig,
        orig,
        lms,
        ref_image_bytes_list=[],
        models_dir=tmp_path,
        lpips_score=0.025,
        ssim_score=0.92,
        max_linf_pixel=8.0 / 255.0,
    )
    assert card.status == "not_enough_data"
    assert card.difficulty_score is None
    assert card.disclaimer == SCORE_DISCLAIMER
    assert card.visible_change_formula == VISIBLE_CHANGE_FORMULA
    assert compute_visible_change_0_100(0.0, 1.0) == 0.0
    assert compute_visible_change_0_100(0.25, 0.0) == 100.0

    html_p = export_html_report(card, tmp_path / "out.html", photo_name="sample.png")
    json_p = export_json_report(card, tmp_path / "out.json")
    assert "Not enough data" in html_p.read_text(encoding="utf-8")
    parsed = json.loads(json_p.read_text(encoding="utf-8"))
    assert parsed["status"] == "not_enough_data"

def test_manual_import_rejects_corrupt_sha256(tmp_path: Path) -> None:
    bad = tmp_path / "yunet.onnx"
    bad.write_bytes(b"corrupted weights")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        import_manual_model("yunet", bad, tmp_path / "models")
    assert not (tmp_path / "models" / MODEL_CATALOG["yunet"].filename).exists()

def test_main_window_constructs_offscreen(tmp_path: Path) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["BLINKME_DATA_DIR"] = str(tmp_path)
    try:
        from PySide6.QtWidgets import QApplication
        from blinkme.ui.windows import MainWindow

        app = QApplication.instance() or QApplication([])
        win = MainWindow()
        assert win._tabs.count() == 4
        win.close()
        _ = app
    finally:
        os.environ.pop("BLINKME_DATA_DIR", None)

def test_resolve_lpips_weights_path_meipass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from blinkme.core.cloak import _resolve_lpips_weights_path

    fake_pth = tmp_path / "lpips" / "weights" / "v0.1" / "alex.pth"
    fake_pth.parent.mkdir(parents=True, exist_ok=True)
    fake_pth.write_bytes(b"stub")
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert _resolve_lpips_weights_path("alex", "0.1") == str(fake_pth)

def test_decode_ref_tensor_applies_exif_orientation() -> None:
    import io
    from PIL import Image
    from blinkme.score.evaluate import _decode_ref_tensor

    img = Image.new("RGB", (40, 20), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    t = _decode_ref_tensor(buf.getvalue())
    assert tuple(t.shape) == (1, 3, 40, 20)

def test_solid_cover_multiple_faces_and_setup_banner(tmp_path: Path) -> None:
    from blinkme.core.cloak import apply_solid_cover

    img = torch.ones((1, 3, 100, 100), dtype=torch.float32)
    covered = apply_solid_cover(img, (10, 10, 30, 30))
    covered = apply_solid_cover(covered, (60, 60, 80, 80))
    assert float(covered[:, :, 20, 20].mean()) < 0.2
    assert float(covered[:, :, 70, 70].mean()) < 0.2
    assert float(covered[:, :, 50, 50].mean()) > 0.9

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["BLINKME_DATA_DIR"] = str(tmp_path)
    try:
        from PySide6.QtWidgets import QApplication
        from blinkme.ui.windows import MainWindow

        app = QApplication.instance() or QApplication([])
        win = MainWindow()
        assert not win._warn_banner.isHidden()
        win._solid_cover_cb.setChecked(True)
        assert win._warn_banner.isHidden()
        win.close()
        _ = app
    finally:
        os.environ.pop("BLINKME_DATA_DIR", None)
