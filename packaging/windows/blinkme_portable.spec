# -*- mode: python ; coding: utf-8 -*-
"""LOCAL TESTING ONLY — single-file spec outputting dist/blinkme-portable.exe.

Do NOT distribute --onefile binaries containing PySide6 (LGPLv3 relinking).
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent.parent

extra_datas = [
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "THIRD_PARTY_NOTICES.txt"), "."),
    (str(ROOT / "blinkme" / "score" / "calibration_params.json"), "blinkme/score"),
]
extra_datas += collect_data_files("lpips")
extra_datas += collect_data_files("facenet_pytorch")
extra_datas += collect_data_files("onnx2torch")

extra_hidden = [
    "blinkme.core.device",
    "blinkme.core.detect",
    "blinkme.core.imageio",
    "blinkme.core.models",
    "blinkme.core.backbones",
    "blinkme.core.transforms",
    "blinkme.core.cloak",
    "blinkme.core.refstore",
    "blinkme.score.calibration",
    "blinkme.score.evaluate",
    "blinkme.score.report",
    "blinkme.downloads",
    "blinkme.worker",
    "blinkme.ui.widgets",
    "blinkme.ui.windows",
    "blinkme.ui.theme",
    "keyring.backends.Windows",
    "facenet_pytorch",
    "onnx2torch",
    "lpips",
]
extra_hidden += collect_submodules("onnx2torch")
extra_hidden += collect_submodules("lpips")

a = Analysis(
    [str(ROOT / "blinkme" / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=extra_datas,
    hiddenimports=extra_hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "IPython", "jupyter", "tensorflow"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="blinkme-portable",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ROOT / "packaging" / "windows" / "blinkme.ico"),
)
