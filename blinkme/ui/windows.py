"""Complete BlinkMe desktop UI: Cloak, Results, Reference Photos, and Settings."""

from __future__ import annotations

import html
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from blinkme import __app_name__, __version__
from blinkme.core.refstore import ReferenceStore
from blinkme.downloads import (
    MODEL_CATALOG,
    import_manual_model,
    is_model_installed,
    missing_models_for_set,
)
from blinkme.score.evaluate import PhotoScoreCard, ModelScoreSummary
from blinkme.score.report import export_html_report, export_json_report
from blinkme.settings import (
    DISCLAIMER_TEXT,
    AppSettings,
    DevicePreference,
    get_data_dir,
    get_models_dir,
)
from blinkme.ui.widgets import DropListWidget, ZoomImageView
from blinkme.worker import DeviceProbeProcess, DownloadModelProcess, ProtectPhotoProcess

def _load_qpixmap(path: Path) -> QPixmap:
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        data = rgb.tobytes("raw", "RGB")
        qimg = QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(qimg)

def _make_diff_pixmap(orig_path: Path, cloaked_path: Path, amp: float = 12.0) -> QPixmap:
    with Image.open(orig_path) as io_img, Image.open(cloaked_path) as ic_img:
        a_img = ImageOps.exif_transpose(io_img).convert("RGB")
        b_img = ImageOps.exif_transpose(ic_img).convert("RGB")
        a = np.asarray(a_img, dtype=np.float32)
        b = np.asarray(b_img, dtype=np.float32)
        if a.shape != b.shape:
            b = np.asarray(b_img.resize((a.shape[1], a.shape[0])), dtype=np.float32)
        diff = np.clip(np.abs(b - a) * amp, 0, 255).astype(np.uint8)
        h, w, _ = diff.shape
        qimg = QImage(diff.tobytes(), w, h, w * 3, QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(qimg)

class MainWindow(QMainWindow):
    """Full BlinkMe desktop window fitting comfortably inside 1366x768."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{__app_name__} v{__version__}")
        self.resize(1120, 700)
        self.setMinimumSize(900, 600)

        self._settings = AppSettings.load()
        self._data_dir = get_data_dir()
        self._models_dir = get_models_dir(self._data_dir)
        self._temp_dir = Path(tempfile.mkdtemp(prefix="blinkme_preview_"))
        self._ref_store = ReferenceStore(self._data_dir)

        self._probe: DeviceProbeProcess | None = None
        self._worker: ProtectPhotoProcess | None = None
        self._dl_worker: DownloadModelProcess | None = None
        self._dl_key: str | None = None
        self._last_result: dict[str, Any] | None = None

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(120)
        self._poll_timer.timeout.connect(self._poll_workers)

        self._build_ui()
        self._refresh_models_table()
        self._refresh_refs_list()
        self._start_probe(force_retest=False)

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(14, 12, 14, 10)
        outer.setSpacing(8)

        header_row = QHBoxLayout()
        title = QLabel(f"<b>{__app_name__}</b> — Local Photo Metadata &amp; Experimental Cloaking")
        title.setStyleSheet("font-size: 16px;")
        title.setAccessibleName("Application title")
        header_row.addWidget(title)
        header_row.addStretch(1)
        self._header_device = QLabel("Device: Checking...")
        header_row.addWidget(self._header_device)
        about_btn = QPushButton("Licence / About")
        about_btn.clicked.connect(self._show_about_licence)
        header_row.addWidget(about_btn)
        outer.addLayout(header_row)

        disclaimer = QLabel(DISCLAIMER_TEXT)
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet("padding: 6px 10px; border: 1px solid palette(mid); border-radius: 4px;")
        disclaimer.setAccessibleName("Privacy disclaimer")
        outer.addWidget(disclaimer)

        self._tabs = QTabWidget()
        self._tabs.addTab(self._build_cloak_tab(), "1. Process Photo")
        self._tabs.addTab(self._build_results_tab(), "2. Results")
        self._tabs.addTab(self._build_refs_tab(), "3. My Reference Photos")
        self._tabs.addTab(self._build_settings_tab(), "4. Settings & Models")
        outer.addWidget(self._tabs, stretch=1)

    def _build_cloak_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        intro = QLabel(
            "Add one or more photos below (drag and drop or click Add Photos), then press "
            "<b>Start Processing Photo</b>. Cloaking is <b>Experimental: may reduce some matches</b>. "
            "Your original files are never modified."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self._warn_banner = QLabel("")
        self._warn_banner.setWordWrap(True)
        self._warn_banner.setStyleSheet("padding: 6px 10px; border: 1px solid #d97706; border-radius: 4px;")
        layout.addWidget(self._warn_banner)
        self._update_setup_banner()

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Add Photos...")
        add_btn.setAccessibleName("Add photos to process")
        add_btn.clicked.connect(self._on_add_photos)
        remove_btn = QPushButton("Remove Selected")
        remove_btn.clicked.connect(self._on_remove_queue_item)
        clear_btn = QPushButton("Clear Queue")
        clear_btn.clicked.connect(lambda: self._queue.clear())
        btn_row.addWidget(add_btn)
        btn_row.addWidget(remove_btn)
        btn_row.addWidget(clear_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        queue_split = QHBoxLayout()
        self._queue = DropListWidget()
        self._queue.files_dropped.connect(self._enqueue_files)
        self._queue.currentRowChanged.connect(self._on_queue_selection_changed)
        self._queue.setMinimumHeight(160)
        queue_split.addWidget(self._queue, stretch=2)

        preview_box = QGroupBox("Selected Photo Preview")
        prev_l = QVBoxLayout(preview_box)
        self._queue_preview = QLabel("No photo selected yet.\nAdd a photo on the left.")
        self._queue_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._queue_preview.setMinimumSize(220, 160)
        prev_l.addWidget(self._queue_preview)
        queue_split.addWidget(preview_box, stretch=1)
        layout.addLayout(queue_split, stretch=1)

        meta_row = QHBoxLayout()
        self._strip_meta_cb = QCheckBox("Remove hidden details (location, camera, date)")
        self._strip_meta_cb.setChecked(self._settings.strip_metadata)
        self._strip_meta_cb.toggled.connect(self._save_prefs)
        self._clean_only_cb = QCheckBox("Clean only (remove hidden details, no cloaking)")
        self._clean_only_cb.setChecked(self._settings.clean_only)
        self._clean_only_cb.toggled.connect(self._save_prefs)
        meta_row.addWidget(self._strip_meta_cb)
        meta_row.addWidget(self._clean_only_cb)
        meta_row.addStretch(1)
        layout.addLayout(meta_row)

        self._meta_warn_label = QLabel("")
        self._meta_warn_label.setWordWrap(True)
        self._meta_warn_label.setStyleSheet("color: #b45309;")
        layout.addWidget(self._meta_warn_label)
        self._update_meta_warning()

        self._adv_toggle = QCheckBox("Show Advanced Options (Experimental cloaking settings & Solid Cover)")
        self._adv_toggle.toggled.connect(lambda checked: self._adv_box.setVisible(checked))
        layout.addWidget(self._adv_toggle)

        self._adv_box = QGroupBox("Advanced Settings")
        self._adv_box.setVisible(False)
        adv_layout = QHBoxLayout(self._adv_box)

        adv_layout.addWidget(QLabel("Strength:"))
        self._strength_combo = QComboBox()
        self._strength_combo.addItem("Low (4/255 — subtle)", "low")
        self._strength_combo.addItem("Medium (8/255 — default)", "medium")
        self._strength_combo.addItem("High (16/255 — may be visible)", "high")
        self._strength_combo.setCurrentIndex(max(0, self._strength_combo.findData(self._settings.strength)))
        self._strength_combo.currentIndexChanged.connect(self._save_prefs)
        adv_layout.addWidget(self._strength_combo)

        adv_layout.addWidget(QLabel("Speed:"))
        self._speed_combo = QComboBox()
        self._speed_combo.addItem("Fast (40 steps, ~36s)", "fast")
        self._speed_combo.addItem("Balanced (100 steps, ~85s)", "balanced")
        self._speed_combo.addItem("Thorough (250 steps, ~3.5m)", "thorough")
        self._speed_combo.setCurrentIndex(max(0, self._speed_combo.findData(self._settings.speed)))
        self._speed_combo.currentIndexChanged.connect(self._save_prefs)
        adv_layout.addWidget(self._speed_combo)

        adv_layout.addWidget(QLabel("Models:"))
        self._modelset_combo = QComboBox()
        self._modelset_combo.addItem("Full (3 models, ~440 MB)", "full")
        self._modelset_combo.addItem("Light (2 models, ~199 MB)", "light")
        self._modelset_combo.setCurrentIndex(max(0, self._modelset_combo.findData(self._settings.model_set)))
        self._modelset_combo.currentIndexChanged.connect(self._save_prefs)
        adv_layout.addWidget(self._modelset_combo)

        self._solid_cover_cb = QCheckBox("Solid Cover (real risk)")
        self._solid_cover_cb.setChecked(self._settings.solid_cover)
        self._solid_cover_cb.toggled.connect(self._save_prefs)
        adv_layout.addWidget(self._solid_cover_cb)
        layout.addWidget(self._adv_box)

        act_row = QHBoxLayout()
        self._protect_btn = QPushButton("Start Processing Photo")
        self._protect_btn.setStyleSheet(
            "font-weight: 700; font-size: 14px; padding: 10px 24px; "
            "background-color: #2563eb; color: white; border-radius: 6px;"
        )
        self._protect_btn.setAccessibleName("Start processing selected photo")
        self._protect_btn.clicked.connect(self._on_protect_clicked)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self._on_cancel_protect)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setAccessibleName("Processing progress")

        act_row.addWidget(self._protect_btn)
        act_row.addWidget(self._cancel_btn)
        act_row.addWidget(self._progress, stretch=1)
        layout.addLayout(act_row)

        self._cloak_status = QLabel("Ready. Add a photo to begin (reference photos are optional for cloaking).")
        self._cloak_status.setWordWrap(True)
        layout.addWidget(self._cloak_status)
        return page

    def _build_results_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(8)

        self._result_headline = QLabel("Process a photo to see its comparison, metadata check, and score card here.")
        self._result_headline.setWordWrap(True)
        self._result_headline.setStyleSheet("font-weight: 600; font-size: 13px;")
        layout.addWidget(self._result_headline)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self._view_orig = ZoomImageView("Original photo")
        self._view_after = ZoomImageView("Processed photo or difference map")
        splitter.addWidget(self._view_orig)
        splitter.addWidget(self._view_after)
        layout.addWidget(splitter, stretch=1)

        ctrl_row = QHBoxLayout()
        self._diff_toggle = QCheckBox("Show amplified difference map (12x)")
        self._diff_toggle.toggled.connect(self._refresh_after_view)
        ctrl_row.addWidget(self._diff_toggle)
        ctrl_row.addStretch(1)

        self._export_img_btn = QPushButton("Export Saved Photo...")
        self._export_img_btn.setEnabled(False)
        self._export_img_btn.clicked.connect(self._on_export_photo)
        self._export_html_btn = QPushButton("Export HTML Report...")
        self._export_html_btn.setEnabled(False)
        self._export_html_btn.clicked.connect(self._on_export_html)
        self._export_json_btn = QPushButton("Export JSON Report...")
        self._export_json_btn.setEnabled(False)
        self._export_json_btn.clicked.connect(self._on_export_json)

        ctrl_row.addWidget(self._export_img_btn)
        ctrl_row.addWidget(self._export_html_btn)
        ctrl_row.addWidget(self._export_json_btn)
        layout.addLayout(ctrl_row)

        self._score_details = QTextBrowser()
        self._score_details.setMaximumHeight(165)
        self._score_details.setAccessibleName("Score card details")
        layout.addWidget(self._score_details)
        return page

    def _build_refs_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        note = QLabel(
            "Reference photos are <b>optional for cloaking</b>, but required for scoring (at least 2 different "
            "photos of yourself). Copies are encrypted on disk; your key is stored in the OS credential store."
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        self._keyring_label = QLabel(
            "Encryption key store: OS Credential Manager"
            if self._ref_store.using_os_keyring
            else "Encryption key store: Local protected file (OS keyring unavailable)"
        )
        layout.addWidget(self._keyring_label)

        btn_row = QHBoxLayout()
        add_ref = QPushButton("Add Reference Photos...")
        add_ref.clicked.connect(self._on_add_ref_photos)
        rem_ref = QPushButton("Remove Selected")
        rem_ref.clicked.connect(self._on_remove_ref)
        del_all = QPushButton("Delete All Reference Photos")
        del_all.clicked.connect(self._on_delete_all_refs)
        btn_row.addWidget(add_ref)
        btn_row.addWidget(rem_ref)
        btn_row.addWidget(del_all)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self._refs_list = DropListWidget()
        self._refs_list.files_dropped.connect(self._import_ref_files)
        layout.addWidget(self._refs_list, stretch=1)
        return page

    def _build_settings_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(8)

        dev_box = QGroupBox("Compute Device")
        dev_l = QVBoxLayout(dev_box)
        row = QHBoxLayout()
        row.addWidget(QLabel("Mode:"))
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("Auto (benchmark GPU vs CPU)", "auto")
        self._mode_combo.addItem("GPU (ask if unavailable)", "gpu")
        self._mode_combo.addItem("CPU only", "cpu")
        self._mode_combo.setCurrentIndex(max(0, self._mode_combo.findData(self._settings.device_preference)))
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self._retest_btn = QPushButton("Re-test Hardware")
        self._retest_btn.clicked.connect(lambda: self._start_probe(force_retest=True))
        row.addWidget(self._mode_combo, stretch=1)
        row.addWidget(self._retest_btn)
        dev_l.addLayout(row)
        self._device_status = QLabel("Checking hardware...")
        self._device_status.setWordWrap(True)
        dev_l.addWidget(self._device_status)
        layout.addWidget(dev_box)

        mod_box = QGroupBox("Models (Non-commercial research weights — downloaded from official sources only)")
        mod_l = QVBoxLayout(mod_box)
        self._models_table = QTableWidget(len(MODEL_CATALOG), 5)
        self._models_table.setHorizontalHeaderLabels(["Model", "Role", "Size", "Status", "Licence"])
        self._models_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._models_table.horizontalHeader().setStretchLastSection(True)
        self._models_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._models_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        mod_l.addWidget(self._models_table)

        dl_btns = QHBoxLayout()
        self._dl_btn = QPushButton("Download Selected Model")
        self._dl_btn.clicked.connect(self._on_download_selected)
        self._dl_cancel_btn = QPushButton("Cancel Download")
        self._dl_cancel_btn.setEnabled(False)
        self._dl_cancel_btn.clicked.connect(self._on_cancel_download)
        import_btn = QPushButton("Import File Manually...")
        import_btn.clicked.connect(self._on_import_manual_model)
        self._dl_progress = QProgressBar()
        self._dl_progress.setValue(0)
        dl_btns.addWidget(self._dl_btn)
        dl_btns.addWidget(self._dl_cancel_btn)
        dl_btns.addWidget(import_btn)
        dl_btns.addWidget(self._dl_progress, stretch=1)
        mod_l.addLayout(dl_btns)
        self._dl_status = QLabel("Select a model row to download or import manually (SHA-256 verified).")
        mod_l.addWidget(self._dl_status)
        layout.addWidget(mod_box, stretch=1)

        foot = QHBoxLayout()
        foot.addWidget(QLabel(f"Data: {self._data_dir}"))
        foot.addStretch(1)
        del_data_btn = QPushButton("Delete All App Data")
        del_data_btn.clicked.connect(self._on_delete_all_data)
        foot.addWidget(del_data_btn)
        layout.addLayout(foot)
        return page

    def _show_first_run_notice(self) -> None:
        missing = missing_models_for_set(self._settings.model_set, self._models_dir)
        msg = (
            f"{DISCLAIMER_TEXT}\n\n"
            "• Everything runs locally on your computer. No photos or scores leave this PC.\n"
            "• On an 8 GB CPU laptop, Full Balanced takes ~85–95 s per face (~1.0–1.3 GB RAM).\n"
            "• Reference photos are optional for cloaking, needed for scoring.\n\n"
        )
        if missing:
            msg += (
                f"You still need {len(missing)} model file(s) for the {self._settings.model_set.upper()} set. "
                "Open tab '4. Settings & Models' to review licences and download them."
            )
        else:
            msg += "Required cloaking models are already installed. You are ready to process a photo!"
        QMessageBox.information(self, f"Welcome to {__app_name__}", msg)
        self._settings.first_run_complete = True
        self._settings.save()

    def _update_meta_warning(self) -> None:
        if not hasattr(self, "_meta_warn_label"):
            return
        if not self._settings.strip_metadata:
            self._meta_warn_label.setText(
                "Warning: Location (GPS), camera, and date details may remain in the saved photo. "
                "Embedded thumbnails are always removed and orientation is corrected."
            )
            self._meta_warn_label.setVisible(True)
        else:
            self._meta_warn_label.setVisible(False)

    def _update_setup_banner(self) -> None:
        if not hasattr(self, "_warn_banner"):
            return
        missing = missing_models_for_set(self._settings.model_set, self._models_dir)
        if missing and not self._settings.solid_cover and not self._settings.clean_only:
            self._warn_banner.setText(
                f"<b>Setup needed:</b> {len(missing)} model file(s) missing for the "
                f"{self._settings.model_set.upper()} set. Open tab <b>4. Settings &amp; Models</b> "
                "to review licences and download them (or check <b>Clean only</b> above)."
            )
            self._warn_banner.setVisible(True)
        else:
            self._warn_banner.setVisible(False)

    def _save_prefs(self) -> None:
        self._settings.strength = self._strength_combo.currentData()
        self._settings.speed = self._speed_combo.currentData()
        self._settings.model_set = self._modelset_combo.currentData()
        self._settings.solid_cover = self._solid_cover_cb.isChecked()
        self._settings.strip_metadata = self._strip_meta_cb.isChecked()
        self._settings.clean_only = self._clean_only_cb.isChecked()
        self._settings.save()
        self._update_meta_warning()
        self._update_setup_banner()

    def _on_mode_changed(self) -> None:
        pref: DevicePreference = self._mode_combo.currentData()
        self._settings.device_preference = pref
        self._settings.save()
        self._start_probe(force_retest=False)

    def _start_probe(self, *, force_retest: bool) -> None:
        if self._probe is not None:
            self._probe.cancel()
        self._retest_btn.setEnabled(False)
        self._device_status.setText("Benchmarking compute device in background process...")
        self._probe = DeviceProbeProcess(self._settings.device_preference, force_retest=force_retest)
        self._probe.start()
        self._poll_timer.start()

    def _show_about_licence(self) -> None:
        QMessageBox.about(
            self,
            f"About {__app_name__}",
            f"<b>{__app_name__} v{__version__}</b> (source-available)<br>"
            "Copyright (c) 2026 Ak. All rights reserved except as stated.<br><br>"
            "This project is <b>source-available</b> under the "
            "<b>Personal Use Source-Available License 1.0</b> (not open source). "
            "Personal, non-commercial use only; no commercial use or redistribution without prior written permission "
            "(contact: akkshay68@proton.me). Provided <b>\"as is\"</b> without warranty.<br><br>"
            "Third-party software, downloaded model weights, and datasets keep their own licences "
            "(see THIRD_PARTY_NOTICES.txt and MODELS.md).<br><br>"
            f"<i>{DISCLAIMER_TEXT}</i>",
        )

    def _on_queue_selection_changed(self, row: int) -> None:
        if row < 0 or row >= self._queue.count():
            self._queue_preview.setText("No photo selected yet.\nAdd a photo on the left.")
            self._queue_preview.setPixmap(QPixmap())
            return
        src = Path(self._queue.item(row).data(Qt.ItemDataRole.UserRole))
        try:
            pix = _load_qpixmap(src)
            self._queue_preview.setPixmap(
                pix.scaled(220, 180, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
            self._cloak_status.setText(f"Selected '{src.name}'. Click 'Start Processing Photo' to begin.")
        except Exception as exc:
            self._queue_preview.setPixmap(QPixmap())
            self._queue_preview.setText(f"Cannot preview:\n{exc}")

    def _enqueue_files(self, paths: list[str]) -> None:
        existing = {self._queue.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self._queue.count())}
        added = 0
        for p in paths:
            if p not in existing:
                self._queue.addItem(Path(p).name)
                self._queue.item(self._queue.count() - 1).setData(Qt.ItemDataRole.UserRole, p)
                added += 1
        if self._queue.count() > 0:
            self._queue.setCurrentRow(self._queue.count() - 1 if added > 0 else max(0, self._queue.currentRow()))
            self._on_queue_selection_changed(self._queue.currentRow())
        if added > 0:
            self._cloak_status.setText(
                f"Added {added} photo(s). Click 'Start Processing Photo' below to begin."
            )

    def _on_add_photos(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select photos to process",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.heic *.heif)",
        )
        if files:
            self._enqueue_files(files)

    def _on_remove_queue_item(self) -> None:
        row = self._queue.currentRow()
        if row >= 0:
            self._queue.takeItem(row)

    def _on_protect_clicked(self) -> None:
        if self._queue.count() == 0:
            QMessageBox.information(self, "No photo selected", "Click 'Add Photos...' or drag a photo into the list first.")
            return
        row = max(0, self._queue.currentRow())
        src = Path(self._queue.item(row).data(Qt.ItemDataRole.UserRole))
        out_ext = src.suffix.lower() if (self._settings.clean_only and src.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")) else ".png"
        preview_out = self._temp_dir / f"{src.stem}_processed{out_ext}"

        self._save_prefs()
        self._protect_btn.setEnabled(False)
        self._cancel_btn.setEnabled(True)
        self._progress.setRange(0, 0)
        self._cloak_status.setText(f"Starting background worker for {src.name}...")

        self._worker = ProtectPhotoProcess(
            src,
            preview_out,
            strength=self._settings.strength,
            speed=self._settings.speed,
            model_set=self._settings.model_set,
            solid_cover=self._settings.solid_cover,
            device_pref=self._settings.device_preference,
            data_dir=self._data_dir,
            strip_metadata=self._settings.strip_metadata,
            clean_only=self._settings.clean_only,
        )
        self._worker.start()
        self._poll_timer.start()

    def _on_cancel_protect(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self._worker = None
        self._protect_btn.setEnabled(True)
        self._cancel_btn.setEnabled(False)
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._cloak_status.setText("Processing cancelled.")

    def _on_add_ref_photos(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select reference photos of yourself",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.heic *.heif)",
        )
        if files:
            self._import_ref_files(files)

    def _import_ref_files(self, paths: list[str]) -> None:
        for p in paths:
            try:
                self._ref_store.add_photo(Path(p))
            except Exception as exc:
                QMessageBox.warning(self, "Reference Photo Error", f"Could not add {Path(p).name}: {exc}")
        self._refresh_refs_list()

    def _on_remove_ref(self) -> None:
        row = self._refs_list.currentRow()
        if row >= 0:
            ref_id = self._refs_list.item(row).data(Qt.ItemDataRole.UserRole)
            self._ref_store.remove_photo(ref_id)
            self._refresh_refs_list()

    def _on_delete_all_refs(self) -> None:
        ans = QMessageBox.question(
            self,
            "Delete All Reference Photos",
            "Delete all encrypted reference photos stored by BlinkMe?",
        )
        if ans == QMessageBox.StandardButton.Yes:
            self._ref_store.delete_all()
            self._refresh_refs_list()

    def _refresh_refs_list(self) -> None:
        self._refs_list.clear()
        for e in self._ref_store.list_entries():
            self._refs_list.addItem(f"{e.display_name} ({e.byte_size // 1024} KB encrypted)")
            self._refs_list.item(self._refs_list.count() - 1).setData(Qt.ItemDataRole.UserRole, e.ref_id)

    def _refresh_models_table(self) -> None:
        keys = list(MODEL_CATALOG.keys())
        for row, k in enumerate(keys):
            spec = MODEL_CATALOG[k]
            installed = is_model_installed(k, self._models_dir)
            item_name = QTableWidgetItem(spec.display_name)
            item_name.setData(Qt.ItemDataRole.UserRole, k)
            self._models_table.setItem(row, 0, item_name)
            self._models_table.setItem(row, 1, QTableWidgetItem(spec.role))
            self._models_table.setItem(row, 2, QTableWidgetItem(f"{spec.size_mb:.1f} MB"))
            self._models_table.setItem(row, 3, QTableWidgetItem("Installed" if installed else "Not installed"))
            self._models_table.setItem(row, 4, QTableWidgetItem(spec.licence_summary))
        self._update_setup_banner()

    def _on_download_selected(self) -> None:
        row = self._models_table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Select model", "Click a model row in the table first.")
            return
        key = self._models_table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        spec = MODEL_CATALOG[key]
        terms = "Non-commercial research use only." if spec.non_commercial else "Permissive licence."
        ans = QMessageBox.question(
            self,
            f"Download {spec.display_name}",
            f"Download {spec.display_name} ({spec.size_mb:.1f} MB) from its official source?\n\n"
            f"URL: {spec.url}\nLicence: {spec.licence_summary}\n({terms})",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        self._dl_btn.setEnabled(False)
        self._dl_cancel_btn.setEnabled(True)
        self._dl_progress.setValue(0)
        self._dl_key = key
        self._dl_status.setText(f"Downloading {spec.display_name}...")
        self._dl_worker = DownloadModelProcess(key, self._models_dir)
        self._dl_worker.start()
        self._poll_timer.start()

    def _on_cancel_download(self) -> None:
        if self._dl_worker is not None:
            self._dl_worker.cancel()
            self._dl_worker = None
        self._dl_btn.setEnabled(True)
        self._dl_cancel_btn.setEnabled(False)
        self._dl_status.setText("Download cancelled.")

    def _on_import_manual_model(self) -> None:
        row = self._models_table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Select model", "Click the matching model row in the table first.")
            return
        key = self._models_table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        src, _ = QFileDialog.getOpenFileName(self, f"Select downloaded file for {key}")
        if not src:
            return
        try:
            import_manual_model(key, Path(src), self._models_dir)
            self._refresh_models_table()
            self._dl_status.setText(f"Imported and verified SHA-256 for {MODEL_CATALOG[key].display_name}.")
        except Exception as exc:
            QMessageBox.warning(self, "Import Failed", str(exc))

    def _on_delete_all_data(self) -> None:
        ans = QMessageBox.question(
            self,
            "Delete All App Data",
            f"Delete all settings, cached benchmarks, downloaded models, and encrypted reference photos in:\n{self._data_dir}?",
        )
        if ans == QMessageBox.StandardButton.Yes:
            self._ref_store.delete_all()
            shutil.rmtree(self._models_dir, ignore_errors=True)
            self._models_dir.mkdir(parents=True, exist_ok=True)
            for fname in (
                "settings.json",
                "device_cache.json",
                "self_test_report.json",
                "cloak_cli_report.json",
                "worker_last.log",
            ):
                (self._data_dir / fname).unlink(missing_ok=True)
            self._settings = AppSettings()
            self._mode_combo.blockSignals(True)
            self._mode_combo.setCurrentIndex(max(0, self._mode_combo.findData(self._settings.device_preference)))
            self._mode_combo.blockSignals(False)
            self._strength_combo.setCurrentIndex(max(0, self._strength_combo.findData(self._settings.strength)))
            self._speed_combo.setCurrentIndex(max(0, self._speed_combo.findData(self._settings.speed)))
            self._modelset_combo.setCurrentIndex(max(0, self._modelset_combo.findData(self._settings.model_set)))
            self._solid_cover_cb.setChecked(self._settings.solid_cover)
            self._strip_meta_cb.setChecked(self._settings.strip_metadata)
            self._clean_only_cb.setChecked(self._settings.clean_only)
            self._refresh_models_table()
            self._refresh_refs_list()
            self._cloak_status.setText("All local BlinkMe app data deleted.")

    def _refresh_after_view(self) -> None:
        if not self._last_result:
            return
        orig_p = Path(self._last_result["orig_path"])
        prev_p = Path(self._last_result["preview_path"])
        if self._diff_toggle.isChecked():
            self._view_after.set_pixmap(_make_diff_pixmap(orig_p, prev_p))
        else:
            self._view_after.set_pixmap(_load_qpixmap(prev_p))

    def _build_score_card_obj(self) -> PhotoScoreCard | None:
        if not self._last_result:
            return None
        raw = dict(self._last_result["score_card"])
        raw["model_scores"] = [ModelScoreSummary(**m) for m in raw.get("model_scores", [])]
        return PhotoScoreCard(**raw)

    def _on_export_photo(self) -> None:
        if not self._last_result:
            return
        prev_p = Path(self._last_result["preview_path"])
        orig_p = Path(self._last_result["orig_path"])
        ext = prev_p.suffix.lower() or ".png"
        flt = "JPEG Image (*.jpg *.jpeg)" if ext in (".jpg", ".jpeg") else ("WebP Image (*.webp)" if ext == ".webp" else "PNG Image (*.png)")
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Export Saved Photo",
            str(orig_p.with_name(f"{orig_p.stem}_processed{ext}")),
            flt,
        )
        if dest:
            if Path(dest).resolve() == orig_p.resolve():
                QMessageBox.warning(self, "Original Kept Intact", "Cannot overwrite your original photo. Pick a different name.")
                return
            shutil.copy2(prev_p, dest)
            self._cloak_status.setText(f"Exported saved photo to {dest}")

    def _on_export_html(self) -> None:
        card = self._build_score_card_obj()
        if not card:
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Export HTML Report", "blinkme_report.html", "HTML (*.html)")
        if dest:
            export_html_report(card, Path(dest), photo_name=Path(self._last_result["orig_path"]).name)  # type: ignore[index]

    def _on_export_json(self) -> None:
        card = self._build_score_card_obj()
        if not card:
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Export JSON Report", "blinkme_report.json", "JSON (*.json)")
        if dest:
            export_json_report(card, Path(dest))

    def _poll_workers(self) -> None:
        if self._probe is not None:
            res = self._probe.poll_result()
            if res is not None:
                self._probe.join(timeout=1.0)
                self._probe = None
                self._retest_btn.setEnabled(True)
                if res.get("ok"):
                    sel = res["selection"]
                    tag = " (cached)" if sel.get("from_cache") else ""
                    self._header_device.setText(f"Device: {sel['device'].upper()}{tag}")
                    self._device_status.setText(f"Active device: {sel['device'].upper()}{tag} — {sel['reason']}")
                elif res.get("error_type") == "forced_gpu":
                    ans = QMessageBox.question(
                        self,
                        "GPU Unavailable",
                        f"{res['message']}\n\nSwitch to CPU mode instead?",
                    )
                    if ans == QMessageBox.StandardButton.Yes:
                        self._mode_combo.setCurrentIndex(max(0, self._mode_combo.findData("cpu")))
                    else:
                        self._device_status.setText(res["message"])
                else:
                    self._device_status.setText(f"Device error: {res.get('message')}")

        if self._worker is not None:
            for msg in self._worker.drain():
                mtype = msg.get("type")
                if mtype == "status":
                    self._cloak_status.setText(msg["message"])
                elif mtype == "progress":
                    if self._progress.maximum() == 0:
                        self._progress.setRange(0, 100)
                    pct = int(round(100 * msg["step"] / max(1, msg["total"])))
                    self._progress.setValue(pct)
                    self._cloak_status.setText(
                        f"Step {msg['step']}/{msg['total']} — ETA ~{msg['eta_s']:.0f}s — RAM {msg['rss_mb']:.0f} MB"
                    )
                elif mtype == "done":
                    self._worker.join(timeout=1.0)
                    self._worker = None
                    self._protect_btn.setEnabled(True)
                    self._cancel_btn.setEnabled(False)
                    self._progress.setRange(0, 100)
                    if msg.get("ok"):
                        self._progress.setValue(100)
                        self._last_result = msg
                        self._tabs.setCurrentIndex(1)
                        self._view_orig.set_pixmap(_load_qpixmap(Path(msg["orig_path"])))
                        self._refresh_after_view()
                        sc = msg["score_card"]
                        self._result_headline.setText(sc["headline"])
                        details = [
                            f"<b>{html.escape(str(sc['disclaimer']))}</b>",
                            f"Difficulty (validation model): {sc['difficulty_score'] if sc['difficulty_score'] is not None else 'Not enough data'}",
                            f"Visible change (0–100): {sc['visible_change_0_100']} (LPIPS={sc['lpips_score']}, SSIM={sc['ssim_score']})",
                            f"Formula: <code>{html.escape(str(sc['visible_change_formula']))}</code>",
                            f"Max pixel change (L∞): {sc['max_linf_pixel']}",
                            html.escape(str(sc["jpeg_note"])),
                            f"Time: {msg['elapsed_s']}s | Peak RAM: {msg['peak_rss_mb']} MB",
                            f"Second-opinion check: {html.escape(str(sc['vision_ai_status']))}",
                        ]
                        mrep = msg.get("metadata_report")
                        if isinstance(mrep, dict):
                            rem = ", ".join(mrep.get("removed_items") or []) or "None found in original"
                            kept = ", ".join(mrep.get("kept_items") or []) or "None"
                            details.append(f"<b>Metadata verified (reopened saved file):</b> Removed: {html.escape(rem)} | Kept: {html.escape(kept)}")
                            if mrep.get("orientation_applied"):
                                details.append("Orientation corrected (tag reset to 1).")
                            if mrep.get("thumbnail_removed"):
                                details.append("Embedded thumbnail removed.")
                            if mrep.get("warning"):
                                details.append(f"<span style='color:#b45309;'><b>{html.escape(str(mrep['warning']))}</b></span>")
                        mscores = sc.get("model_scores") or []
                        if mscores:
                            rows = []
                            for m in mscores:
                                rows.append(
                                    f"<tr><td>{html.escape(str(m['model_name']))} ({html.escape(str(m['role_label']))})</td>"
                                    f"<td>{m['before_worst_prob']*100:.1f}% / avg {m['before_avg_prob']*100:.1f}% "
                                    f"({'MATCH' if m['before_match'] else 'No match'})</td>"
                                    f"<td>{m['after_worst_prob']*100:.1f}% / avg {m['after_avg_prob']*100:.1f}% "
                                    f"({'MATCH' if m['after_match'] else 'No match'})</td>"
                                    f"<td>{m['paired_cosine_shift_mean']:+.4f}</td>"
                                    f"<td>{m['n_refs']} refs | thr {m['threshold_01_fmr']:.4f} | ECE {m['calibration_ece']:.4f} | prior {m['assumed_prior']}</td></tr>"
                                )
                            details.append(
                                "<table border='1' cellspacing='0' cellpadding='4' style='margin-top:6px;'>"
                                "<tr><th>Model</th><th>Before (worst/avg)</th><th>After (worst/avg)</th>"
                                "<th>Cosine shift</th><th>Calibration</th></tr>"
                                + "".join(rows)
                                + "</table>"
                            )
                        self._score_details.setHtml("<br>".join(details))
                        self._export_img_btn.setEnabled(True)
                        self._export_html_btn.setEnabled(True)
                        self._export_json_btn.setEnabled(True)
                        self._cloak_status.setText("Done! View comparison and export options in the Results tab.")
                    else:
                        self._cloak_status.setText(msg.get("message", "Error"))
                        QMessageBox.warning(self, "Could not process photo", msg.get("message", "Unknown error"))

        if self._dl_worker is not None:
            for msg in self._dl_worker.drain():
                mtype = msg.get("type")
                if mtype == "progress":
                    total = msg.get("total", 0)
                    done = msg.get("done", 0)
                    if total > 0:
                        self._dl_progress.setValue(int(round(100 * done / total)))
                        self._dl_status.setText(f"Downloading {self._dl_key}: {done/(1024*1024):.1f} / {total/(1024*1024):.1f} MB")
                elif mtype == "done":
                    self._dl_worker.join(timeout=1.0)
                    self._dl_worker = None
                    self._dl_btn.setEnabled(True)
                    self._dl_cancel_btn.setEnabled(False)
                    if msg.get("ok"):
                        self._dl_progress.setValue(100)
                        self._dl_status.setText("Download complete and SHA-256 verified.")
                        self._refresh_models_table()
                    else:
                        self._dl_status.setText(f"Download failed: {msg.get('message')}")
                        QMessageBox.warning(self, "Download Failed", msg.get("message", "Unknown error"))

        if self._probe is None and self._worker is None and self._dl_worker is None:
            self._poll_timer.stop()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._poll_timer.stop()
        for w in (self._probe, self._worker, self._dl_worker):
            if w is not None:
                w.cancel()
        shutil.rmtree(self._temp_dir, ignore_errors=True)
        super().closeEvent(event)
