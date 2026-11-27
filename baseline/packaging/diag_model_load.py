"""Diagnostic for a frozen build: the things a PyInstaller bundle can break.

Not part of the deliverable. Build it with `packaging/diag.spec` and run the
resulting console exe; each check prints OK or the real traceback that the
application would otherwise swallow into a status message.

1. The model loads through `FaceLandmarkDetector` (bundle path resolution).
2. The model loads from a copy under a non-ASCII folder — the case the
   buffer-based loading in `landmarks.py` exists for.
3. Device names come back from DirectShow. `pygrabber` generates its COM
   wrappers at import time (`comtypes.client.GetModule`), which is exactly
   the kind of thing a frozen app can fail at while the source tree works.

Exit code 0 only when every check passed.
"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

from blinkdetect.config import REPO_ROOT, RESOURCE_ROOT
from blinkdetect.landmarks import DEFAULT_MODEL_PATH

NON_ASCII_FOLDER = "Jürgen_مستخدم"

print(f"frozen: {getattr(sys, 'frozen', False)}")
print(f"REPO_ROOT: {REPO_ROOT}")
print(f"RESOURCE_ROOT: {RESOURCE_ROOT}")
print(f"DEFAULT_MODEL_PATH: {DEFAULT_MODEL_PATH}")
print(f"model exists: {DEFAULT_MODEL_PATH.exists()}")

failures = 0

try:
    from blinkdetect.landmarks import FaceLandmarkDetector

    detector = FaceLandmarkDetector()
    detector.close()
    print("OK: FaceLandmarker created from the bundle")
except Exception:  # noqa: BLE001 - a diagnostic reports everything
    failures += 1
    print("FAILED: FaceLandmarker from the bundle")
    traceback.print_exc()

try:
    from blinkdetect.landmarks import FaceLandmarkDetector

    with tempfile.TemporaryDirectory() as root:
        folder = Path(root) / NON_ASCII_FOLDER
        folder.mkdir()
        copy = folder / DEFAULT_MODEL_PATH.name
        copy.write_bytes(DEFAULT_MODEL_PATH.read_bytes())
        detector = FaceLandmarkDetector(copy)
        detector.close()
    print("OK: FaceLandmarker created from a non-ASCII path")
except Exception:  # noqa: BLE001
    failures += 1
    print("FAILED: FaceLandmarker from a non-ASCII path")
    traceback.print_exc()

try:
    from pygrabber.dshow_graph import FilterGraph

    names = FilterGraph().get_input_devices()
    print(f"OK: DirectShow device names: {names}")
except Exception:  # noqa: BLE001
    failures += 1
    print("FAILED: DirectShow device names (pygrabber/comtypes)")
    traceback.print_exc()

sys.exit(1 if failures else 0)
