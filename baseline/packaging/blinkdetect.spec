# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build spec for the client-facing package.

Produces a folder (`--onedir`, not `--onefile`) so that:
  - startup does not pay a temp-extraction cost on top of the ~3.5 s CAP_MSMF
    open time (see CLAUDE.md "measured facts"), and
  - the files this app writes at runtime (`config/settings.json`, `data/`)
    land in a real, persistent folder next to the .exe instead of a temp
    directory that PyInstaller deletes when the process exits.

Build from the repository root, through the project's own venv:

    .venv/Scripts/python.exe -m PyInstaller packaging/blinkdetect.spec --noconfirm

Output: dist/BlinkDetection/BlinkDetection.exe plus its _internal/ payload.
No .py source files are included; core logic ships as compiled bytecode
inside _internal/.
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
    [str(REPO_ROOT / "scripts" / "step6_gui.py")],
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
    name="BlinkDetection",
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
    name="BlinkDetection",
)

# The operator's instructions travel with every build. Kept under version
# control here rather than only in dist/, which PyInstaller empties on each
# `--noconfirm` build.
import shutil

shutil.copy2(REPO_ROOT / "packaging" / "START.txt",
             Path(DISTPATH) / "BlinkDetection" / "START.txt")
