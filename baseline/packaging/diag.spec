# -*- mode: python ; coding: utf-8 -*-
"""Throwaway diagnostic build — not the client deliverable.

Reuses the exact same collect_all/datas setup as blinkdetect.spec so the
mediapipe/opencv binaries are bundled identically, but the entry point is
diag_model_load.py instead of the GUI, so it can be run and inspected from a
plain console without clicking anything.
"""
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

REPO_ROOT = Path(SPECPATH).resolve().parent

datas = [(str(REPO_ROOT / "models" / "face_landmarker.task"), "models")]
binaries = []
hiddenimports = []

# `camera.list_camera_names()` imports pygrabber inside a function, and
# pygrabber builds its COM wrappers through comtypes at import time; both are
# named explicitly rather than left to the import scan.
hiddenimports += ["pygrabber.dshow_graph", "comtypes.client"]

for pkg in ("mediapipe", "cv2"):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

a = Analysis(
    [str(REPO_ROOT / "packaging" / "diag_model_load.py")],
    pathex=[str(REPO_ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="diag_model_load",
    debug=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="diag_model_load",
)
