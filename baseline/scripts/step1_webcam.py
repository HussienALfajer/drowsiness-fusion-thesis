"""Aufgabe 1 — live image with resolution and measured frame rate.

Opens a camera (or a recorded clip) and shows it with an overlay stating the
resolution, the measured FPS, the source and the backend in use.

    .venv/Scripts/python.exe scripts/step1_webcam.py
    .venv/Scripts/python.exe scripts/step1_webcam.py --list
    .venv/Scripts/python.exe scripts/step1_webcam.py --source recordings/reference_normal.mp4
    .venv/Scripts/python.exe scripts/step1_webcam.py --lang en

Wiring only: every decision this script displays was made in `blinkdetect`.
"""
from __future__ import annotations

import argparse
import sys

import cv2

from blinkdetect.camera import (
    CameraSource,
    FrameSource,
    enumerate_cameras,
    open_source,
)
from blinkdetect.config import Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.errors import LocalizedError
from blinkdetect.fps import FpsMeter
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, Translator
from blinkdetect.overlay import draw_text_block

WINDOW = "blinkdetect.step1"
"""ASCII window handle. The visible title is set separately, so a translated
title cannot break the lookup OpenCV does by name."""

ESCAPE = 27


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="step1_webcam.py",
        description="Aufgabe 1: live image with resolution and measured FPS.",
    )
    parser.add_argument(
        "--source", default=None,
        help="camera index (e.g. 0) or path to a video file; "
             "defaults to the index in config/settings.json")
    parser.add_argument(
        "--lang", choices=list(LANGUAGES), default=DEFAULT_LANGUAGE,
        help="language of the on-screen and console text")
    parser.add_argument(
        "--list", action="store_true",
        help="list the cameras that deliver a frame, then exit")
    parser.add_argument(
        "--loop", action="store_true",
        help="restart a video file when it ends")
    return parser.parse_args(argv)


def list_cameras(t: Translator) -> int:
    cameras = enumerate_cameras()
    if not cameras:
        print(t("camera.none_available"))
        return 0
    print(t("camera.list_header"))
    for info in cameras:
        print("  " + t("camera.list_entry", index=info.index,
                       width=info.width, height=info.height,
                       backend=info.backend))
    return 0


def hud_lines(t: Translator, source: FrameSource, meter: FpsMeter) -> list[str]:
    """The facts Aufgabe 1 asks for, plus the quit hint.

    The resolution shown is the one the source really delivers, not the one
    that was requested — drivers silently ignore requests they cannot meet.
    """
    lines = [
        f"{t('hud.resolution')}: {source.width}x{source.height}",
        f"{t('hud.fps')}: {meter.fps:.1f}",
        f"{t('hud.source')}: {source.name}",
    ]
    if isinstance(source, CameraSource):
        lines.append(f"{t('hud.backend')}: {source.backend_used}")
    lines.append(t("hud.quit"))
    return lines


def run(t: Translator, settings: Settings, spec: str, loop: bool) -> int:
    if spec.isdigit():
        # MSMF takes about 3.5 s to hand over a first frame. Without this line
        # the program looks hung for exactly as long as it is working.
        print(t("camera.opening"), flush=True)
    source = open_source(spec, settings.camera, loop=loop)

    if isinstance(source, CameraSource):
        print(t("camera.opened", index=source.index, backend=source.backend_used,
                width=source.width, height=source.height))
        if source.fallback_used:
            # Worth saying out loud: the fallback costs about a third of the
            # frame rate, which is exactly what makes short blinks harder.
            print(t("camera.fallback", primary=settings.camera.backends[0],
                    fallback=source.backend_used))

    meter = FpsMeter()
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setWindowTitle(WINDOW, t("app.title"))
    try:
        with source:
            while True:
                frame = source.read()
                if frame is None:
                    print(t("camera.source_ended"))
                    break
                meter.tick(frame.timestamp)
                cv2.imshow(WINDOW, draw_text_block(
                    frame.image, hud_lines(t, source, meter)))

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ESCAPE):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break  # closed with the window button
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)  # lets the window manager actually dispose of it
    return 0


def main(argv: list[str] | None = None) -> int:
    enable_utf8_output()
    args = parse_args(argv)
    t = Translator(args.lang)

    if args.list:
        return list_cameras(t)

    try:
        settings = Settings.load()
        spec = args.source if args.source is not None else str(
            settings.camera.index)
        return run(t, settings, spec, args.loop)
    except LocalizedError as exc:
        # One translated line, no traceback: the person running this is being
        # told what to fix, not asked to debug Python.
        print(exc.localize(t), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
