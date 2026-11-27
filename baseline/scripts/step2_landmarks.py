"""Aufgabe 2 — face, eye and landmark detection.

Shows the detected face, both eye contours with their six EAR points each,
the left and the right eye separately labelled, the detection status and the
measured frame rate.

    .venv/Scripts/python.exe scripts/step2_landmarks.py
    .venv/Scripts/python.exe scripts/step2_landmarks.py --source recordings/reference_normal.mp4
    .venv/Scripts/python.exe scripts/step2_landmarks.py --no-mirror
    .venv/Scripts/python.exe scripts/step2_landmarks.py --show-all-points --lang en

The preview is mirrored by default, because an unmirrored preview feels
inverted to move in. **Detection always runs on the original frame** — see
`landmarks.py`; the eye labels are anatomical and stay correct either way.

Wiring only: every decision this script displays was made in `blinkdetect`.
"""
from __future__ import annotations

import argparse
import sys

import cv2

from blinkdetect.camera import CameraSource, FrameSource, open_source
from blinkdetect.config import Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.errors import LocalizedError
from blinkdetect.fps import FpsMeter
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, Translator
from blinkdetect.landmarks import FaceLandmarkDetector, FaceResult
from blinkdetect.overlay import render_frame

WINDOW = "blinkdetect.step2"
"""ASCII window handle. The visible title is set separately, so a translated
title cannot break the lookup OpenCV does by name."""

ESCAPE = 27


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="step2_landmarks.py",
        description="Aufgabe 2: face, eye and landmark detection.",
    )
    parser.add_argument(
        "--source", default=None,
        help="camera index (e.g. 0) or path to a video file; "
             "defaults to the index in config/settings.json")
    parser.add_argument(
        "--lang", choices=list(LANGUAGES), default=DEFAULT_LANGUAGE,
        help="language of the on-screen and console text")
    parser.add_argument(
        "--no-mirror", action="store_true",
        help="show the original orientation instead of a mirrored preview")
    parser.add_argument(
        "--show-all-points", action="store_true",
        help="draw all 478 landmarks, not just the eye regions")
    return parser.parse_args(argv)


def status_line(t: Translator, result: FaceResult) -> str:
    """One of the three states Aufgabe 2 asks to be shown explicitly."""
    if not result.detected:
        return t("face.not_detected")
    if result.multiple_faces:
        return t("face.multiple", count=result.face_count)
    return t("face.detected")


def hud_lines(
    t: Translator,
    source: FrameSource,
    meter: FpsMeter,
    detector: FaceLandmarkDetector,
    result: FaceResult,
) -> list[str]:
    return [
        f"{t('hud.status')}: {status_line(t, result)}",
        f"{t('hud.fps')}: {meter.fps:.1f}",
        f"{t('hud.resolution')}: {source.width}x{source.height}",
        f"{t('hud.inference')}: {detector.inference_ms:.1f} ms",
        t("hud.quit"),
    ]


def run(t: Translator, settings: Settings, args: argparse.Namespace) -> int:
    spec = args.source if args.source is not None else str(settings.camera.index)
    if spec.isdigit():
        # MSMF takes about 3.5 s to hand over a first frame. Without this line
        # the program looks hung for exactly as long as it is working.
        print(t("camera.opening"), flush=True)

    source = open_source(spec, settings.camera)
    if isinstance(source, CameraSource):
        print(t("camera.opened", index=source.index, backend=source.backend_used,
                width=source.width, height=source.height))

    # Anatomical order, matching RIGHT_EYE_* / LEFT_EYE_* in `landmarks.py`.
    eye_labels = (t("hud.eye_right"), t("hud.eye_left"))
    meter = FpsMeter()
    frames = 0
    hits = 0

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setWindowTitle(WINDOW, t("app.title"))
    try:
        with source, FaceLandmarkDetector() as detector:
            while True:
                frame = source.read()
                if frame is None:
                    print(t("camera.source_ended"))
                    break
                meter.tick(frame.timestamp)

                result = detector.detect(frame)
                frames += 1
                hits += int(result.detected)

                # The display frame is built from scratch every time, so a lost
                # face cannot leave a stale outline behind on screen.
                cv2.imshow(WINDOW, render_frame(
                    frame.image, result,
                    mirror=not args.no_mirror,
                    lines=hud_lines(t, source, meter, detector, result),
                    eye_labels=eye_labels,
                    show_all_points=args.show_all_points,
                ))

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ESCAPE):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break  # closed with the window button
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)  # lets the window manager actually dispose of it

    if frames:
        rate = hits / frames * 100.0
        print(f"{t('check.detection_rate')}: " + t(
            "check.detection_detail", rate=f"{rate:.1f}", hits=hits, total=frames))
    return 0


def main(argv: list[str] | None = None) -> int:
    enable_utf8_output()
    args = parse_args(argv)
    t = Translator(args.lang)
    try:
        return run(t, Settings.load(), args)
    except LocalizedError as exc:
        # One translated line, no traceback: the person running this is being
        # told what to fix, not asked to debug Python.
        print(exc.localize(t), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
