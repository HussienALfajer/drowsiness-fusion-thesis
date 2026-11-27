"""Camera diagnostics: separates camera bottlenecks from processing bottlenecks.

Developer tool — English output only, not part of the deliverable (see the
language policy in CLAUDE.md). Answers three questions that determine every
timing threshold in the prototype:

  A) How many frames does the camera deliver *without* any processing?
  B) Do MJPG and an explicit FPS request buy anything?
  C) Are missed detections a warm-up effect or a permanent problem?
  D) --modes: which backend/codec/resolution combination is fastest?

    .venv/Scripts/python.exe tools/camera_probe.py [index] [--modes]
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"
BACKENDS = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF}

_ARGS = [a for a in sys.argv[1:] if not a.startswith("-")]
INDEX = int(_ARGS[0]) if _ARGS else 0


def fourcc_to_str(value: float) -> str:
    code = int(value)
    text = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
    # MSMF reports a media-subtype enum, not a real fourcc; keep it printable.
    return text if text.isprintable() else f"enum:{code}"


def describe(cap: cv2.VideoCapture, label: str) -> None:
    print(f"    {label}: "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
          f"fourcc={fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))} "
          f"reported_fps={cap.get(cv2.CAP_PROP_FPS):.0f} "
          f"auto_exposure={cap.get(cv2.CAP_PROP_AUTO_EXPOSURE):.0f} "
          f"exposure={cap.get(cv2.CAP_PROP_EXPOSURE):.0f}")


def raw_capture(seconds: float, mjpg: bool, request_fps: int | None) -> None:
    """Phase A/B: pure frame rate without processing, plus a brightness trend.

    The brightness trend distinguishes a genuinely dark scene from a camera
    that is still ramping its auto-exposure during the first seconds.
    """
    cap = cv2.VideoCapture(INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("    camera unavailable")
        return
    if mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if request_fps:
        cap.set(cv2.CAP_PROP_FPS, request_fps)
    describe(cap, "settings")

    brightness: dict[int, list[float]] = defaultdict(list)
    frames = 0
    start = time.perf_counter()
    while (elapsed := time.perf_counter() - start) < seconds:
        read_ok, frame = cap.read()
        if not read_ok:
            continue
        frames += 1
        brightness[int(elapsed)].append(float(frame.mean()))
    cap.release()

    elapsed = time.perf_counter() - start
    print(f"    -> {frames / elapsed:.1f} FPS ({frames} frames in {elapsed:.1f} s)")
    trend = "  ".join(
        f"s{sec}={np.mean(values):5.1f}" for sec, values in sorted(brightness.items()))
    print(f"    brightness (0-255): {trend}")


def detection_over_time(seconds: float = 8.0) -> None:
    """Phase C: detection rate per second — separates warm-up from real loss."""
    cap = cv2.VideoCapture(INDEX, cv2.CAP_MSMF)
    if not cap.isOpened():
        print("    camera unavailable")
        return
    cap.set(cv2.CAP_PROP_FPS, 30)

    landmarker = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
        ))

    per_second: dict[int, list[int]] = defaultdict(list)
    infer_times: list[float] = []
    start = time.perf_counter()
    try:
        while (elapsed := time.perf_counter() - start) < seconds:
            read_ok, frame = cap.read()
            if not read_ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            before = time.perf_counter()
            result = landmarker.detect_for_video(image, int(elapsed * 1000))
            infer_times.append((time.perf_counter() - before) * 1000)
            per_second[int(elapsed)].append(1 if result.face_landmarks else 0)
    finally:
        cap.release()
        landmarker.close()

    print("    detection rate per second:")
    for second, hits in sorted(per_second.items()):
        rate = sum(hits) / len(hits) * 100
        print(f"      s{second}: {rate:5.1f}%  ({sum(hits):2d}/{len(hits):2d})  "
              f"{'#' * int(rate / 5)}")

    settled = [h for second, hits in per_second.items() if second >= 2 for h in hits]
    if settled:
        print(f"    -> from second 2: {sum(settled) / len(settled) * 100:.1f}% "
              f"({sum(settled)}/{len(settled)} frames)")
    if infer_times:
        times = np.array(infer_times)
        print(f"    inference: median {np.median(times):.1f} ms, "
              f"p95 {np.percentile(times, 95):.1f} ms -> "
              f"processing allows {1000 / np.median(times):.0f} FPS")


def probe_modes(seconds: float = 3.0) -> None:
    """Phase D: find the backend/codec/resolution with the most frames.

    Frame rate decides how short a blink may be and still be captured, so this
    is not a micro-optimisation — it is a design input.
    """
    combos = [
        ("DSHOW", None, 640, 480),
        ("DSHOW", "MJPG", 640, 480),
        ("DSHOW", None, 320, 240),
        ("DSHOW", "MJPG", 320, 240),
        ("MSMF", None, 640, 480),
        ("MSMF", "MJPG", 640, 480),
    ]
    print(f"{'backend':8} {'codec':6} {'requested':11} {'actual':11} "
          f"{'fourcc':10} {'FPS':>6}")
    print("-" * 60)

    for backend, codec, width, height in combos:
        requested = f"{width}x{height}"
        cap = cv2.VideoCapture(INDEX, BACKENDS[backend])
        if not cap.isOpened():
            cap.release()
            print(f"{backend:8} {codec or '-':6} {requested:11} unavailable")
            continue
        # Order matters on some drivers: codec before resolution.
        if codec:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*codec))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 30)

        for _ in range(10):  # discard warm-up frames
            cap.read()

        frames = 0
        start = time.perf_counter()
        while (elapsed := time.perf_counter() - start) < seconds:
            if cap.read()[0]:
                frames += 1
        actual = (f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                  f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        got = fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))
        cap.release()
        print(f"{backend:8} {codec or '-':6} {requested:11} {actual:11} "
              f"{got:10} {frames / elapsed:6.1f}")


def main() -> None:
    print("=" * 66)
    print(f"Camera diagnostics -- index {INDEX}")
    print("=" * 66)

    if "--modes" in sys.argv:
        print("\nD) Mode search: which combination delivers the most frames?\n")
        probe_modes()
        return

    print("\nA) Raw capture, default settings, no processing (5 s)")
    raw_capture(5.0, mjpg=False, request_fps=None)

    print("\nB) Raw capture with MJPG + 30 FPS requested (5 s)")
    raw_capture(5.0, mjpg=True, request_fps=30)

    print("\nC) With MediaPipe, detection over time (8 s) -- please look at it")
    detection_over_time(8.0)
    print()


if __name__ == "__main__":
    main()
