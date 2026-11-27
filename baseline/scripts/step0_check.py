"""Aufgabe 0 — environment check.

Proves, before any further development, that the camera, the MediaPipe Tasks
API and the model file work together on this machine.

    .venv/Scripts/python.exe scripts/step0_check.py [--lang de|en] [--live]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from blinkdetect.console import enable_utf8_output
from blinkdetect.i18n import Translator, language_from_argv

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"
CAMERA_SCAN_RANGE = 4
LIVE_SECONDS = 6.0

enable_utf8_output()
t = Translator(language_from_argv(sys.argv))


def _line(status_key: str, label: str, detail: str = "") -> None:
    tag = t(status_key)
    print(f"  [{tag:<4}] {label}" + (f" -- {detail}" if detail else ""))


def _ok(label: str, detail: str = "") -> None:
    _line("status.ok", label, detail)


def _fail(label: str, detail: str = "") -> None:
    _line("status.failed", label, detail)


def _section(number: int, title: str) -> None:
    print(f"\n{number}) {title}")


def check_versions() -> bool:
    _section(1, t("check.section.versions"))
    _ok("python", sys.version.split()[0])
    _ok("opencv", cv2.__version__)
    _ok("mediapipe", mp.__version__)
    ok = np.__version__.startswith("1.")
    (_ok if ok else _fail)("numpy", t("check.numpy_required", version=np.__version__))
    return ok


def check_model() -> bool:
    _section(2, t("check.section.model"))
    if not MODEL_PATH.exists():
        _fail(MODEL_PATH.name, t("model.missing"))
        return False
    _ok(MODEL_PATH.name, f"{MODEL_PATH.stat().st_size:,} Bytes")
    return True


def build_landmarker(running_mode: vision.RunningMode) -> vision.FaceLandmarker:
    """Builds a FaceLandmarker with the same options the core will use."""
    options = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=running_mode,
        num_faces=1,
        output_face_blendshapes=True,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.FaceLandmarker.create_from_options(options)


def check_graph() -> bool:
    """Loads the graph and runs it on a blank image.

    A blank image contains no face, so an *empty* result without an exception
    is the expected outcome — it proves the native graph builds and runs.
    """
    _section(3, t("check.section.graph"))
    try:
        start = time.perf_counter()
        landmarker = build_landmarker(vision.RunningMode.VIDEO)
        build_ms = (time.perf_counter() - start) * 1000

        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=blank)

        start = time.perf_counter()
        result = landmarker.detect_for_video(image, 0)
        infer_ms = (time.perf_counter() - start) * 1000
        landmarker.close()
    except Exception as exc:  # noqa: BLE001 - diagnosis is the whole point
        _fail(t("check.graph_failed"), f"{type(exc).__name__}: {exc}")
        return False

    _ok(t("check.graph_built"), f"{build_ms:.0f} ms")
    _ok(t("check.inference_blank"),
        t("check.faces_expected_zero",
          ms=f"{infer_ms:.1f}", faces=len(result.face_landmarks)))
    return True


def check_cameras() -> list[int]:
    _section(4, t("check.section.cameras"))
    found: list[int] = []
    for index in range(CAMERA_SCAN_RANGE):
        cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
        frame = None
        opened = cap.isOpened()
        if opened:
            read_ok, frame = cap.read()
            opened = read_ok and frame is not None
        cap.release()
        if opened:
            height, width = frame.shape[:2]
            _ok(t("check.camera_index", index=index), f"{width}x{height}")
            found.append(index)
    if not found:
        _fail(t("check.section.cameras"), t("camera.none_available"))
    return found


def check_live(camera_index: int, seconds: float = LIVE_SECONDS) -> bool:
    """Measures real frame rate and detection rate on the webcam."""
    _section(5, t("check.section.live", index=camera_index, seconds=int(seconds)))
    cap = cv2.VideoCapture(camera_index, cv2.CAP_MSMF)
    if not cap.isOpened():
        _fail(t("check.camera_index", index=camera_index),
              t("camera.open_failed", index=camera_index))
        return False

    landmarker = build_landmarker(vision.RunningMode.VIDEO)
    frames = detections = 0
    start = time.perf_counter()
    try:
        while (elapsed := time.perf_counter() - start) < seconds:
            read_ok, frame = cap.read()
            if not read_ok:
                continue
            frames += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int(elapsed * 1000))
            if result.face_landmarks:
                detections += 1
    finally:
        cap.release()
        landmarker.close()

    elapsed = time.perf_counter() - start
    fps = frames / elapsed if elapsed else 0.0
    rate = detections / frames * 100 if frames else 0.0
    _ok(t("check.measured_fps"), t("check.fps_note", fps=f"{fps:.1f}"))
    (_ok if rate > 50 else _fail)(
        t("check.detection_rate"),
        t("check.detection_detail", rate=f"{rate:.0f}", hits=detections, total=frames))
    if fps < 15:
        _line("status.hint", t("check.low_fps_warning"))
    return rate > 50


def main() -> int:
    rule = "=" * 62
    print(rule)
    print(t("check.title"))
    print(rule)

    results = [check_versions(), check_model()]
    if results[-1]:
        results.append(check_graph())
    cameras = check_cameras()
    results.append(bool(cameras))

    if "--live" in sys.argv and cameras:
        results.append(check_live(cameras[0]))

    ready = all(results)
    print(f"\n{rule}")
    print(f"{t('check.result')}: {t('check.ready') if ready else t('check.not_ready')}")
    print(rule)
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
