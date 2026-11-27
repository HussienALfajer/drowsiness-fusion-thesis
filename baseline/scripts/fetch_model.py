"""Downloads the MediaPipe FaceLandmarker model into models/.

Needed once: mediapipe >= 0.10.3x removed the old `mp.solutions` API, and the
Tasks API expects a model file. The file is deliberately not versioned (see
.gitignore) — this script reproduces it instead.

    .venv/Scripts/python.exe scripts/fetch_model.py [--lang de|en] [--force]
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

from blinkdetect.console import enable_utf8_output
from blinkdetect.i18n import Translator, language_from_argv

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
TARGET = Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"
MIN_BYTES = 1_000_000  # sanity bound: the real model is ~3.7 MB


def fetch(t: Translator, force: bool = False) -> Path:
    TARGET.parent.mkdir(parents=True, exist_ok=True)

    if TARGET.exists() and not force:
        print(t("model.present", path=TARGET, size=f"{TARGET.stat().st_size:,}"))
        return TARGET

    print(t("model.downloading", url=MODEL_URL))
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            payload = response.read()
    except Exception as exc:  # noqa: BLE001 - the user needs to see the cause
        print(t("model.download_failed",
                error=f"{type(exc).__name__}: {exc}", path=TARGET))
        raise SystemExit(1) from exc

    if len(payload) < MIN_BYTES:
        print(t("model.too_small", size=f"{len(payload):,}"))
        raise SystemExit(1)

    tmp = TARGET.with_suffix(".part")
    tmp.write_bytes(payload)
    tmp.replace(TARGET)  # atomic: an interrupted run leaves no half file

    print(t("model.saved", path=TARGET, size=f"{len(payload):,}"))
    print(f"sha256: {hashlib.sha256(payload).hexdigest()}")
    return TARGET


if __name__ == "__main__":
    enable_utf8_output()
    fetch(Translator(language_from_argv(sys.argv)), force="--force" in sys.argv)
