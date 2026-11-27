"""Aufgabe 11 — Längeres Augenschließen und Kopfhaltung.

Plays a live camera or a recorded clip through the complete pipeline and shows
what Aufgabe 11 adds: the head posture relative to the person's own neutral
pose, the closure in progress as a running timer, the long-closure warning the
moment it fires, and the count of sustained head drops. At the end it prints a
summary — every long closure with its time and duration, how many reached the
warning, every head drop, and the share of time spent in each posture.

    .venv/Scripts/python.exe scripts/step11_features.py
    .venv/Scripts/python.exe scripts/step11_features.py --source recordings/headmove.mp4
    .venv/Scripts/python.exe scripts/step11_features.py --source recordings/slow_blink.mp4 --lang en

The run begins with the guided calibration (`--no-calibrate` skips it); `q` or
`ESC` quits.

Wiring only. Posture and head drop are `blinkdetect.head_posture`, the
warning is `blinkdetect.blink`, everything reaches this script as one
`Metrics` per frame; every sentence is from `blinkdetect.i18n`.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict

import cv2

from blinkdetect.blink import BlinkEvent
from blinkdetect.camera import CameraSource, frame_clock, open_source, stamp
from blinkdetect.config import Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.errors import LocalizedError
from blinkdetect.head_posture import HeadDropEvent, HeadPosture
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, Translator
from blinkdetect.overlay import render_frame
from blinkdetect.pipeline import BlinkPipeline, Metrics

WINDOW = "blinkdetect.step11"
ESCAPE = 27


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="step11_features.py",
        description="Aufgabe 11: long closures and head posture.",
    )
    parser.add_argument(
        "--source", default=None,
        help="camera index (e.g. 0) or path to a video file; "
             "defaults to the index in config/settings.json")
    parser.add_argument(
        "--lang", choices=list(LANGUAGES), default=DEFAULT_LANGUAGE,
        help="language of the on-screen and console text")
    parser.add_argument(
        "--calibrate", dest="calibrate", action="store_true", default=True,
        help="run the guided calibration first (default)")
    parser.add_argument(
        "--no-calibrate", dest="calibrate", action="store_false",
        help="skip it and run on the fallback values")
    parser.add_argument(
        "--no-mirror", action="store_true",
        help="show the original orientation instead of a mirrored preview")
    return parser.parse_args(argv)


def hud_lines(t: Translator, metrics: Metrics) -> list[str]:
    """What this Aufgabe adds to the picture, plus the status line."""
    status = (t("face.detected") if metrics.status_key is None
              else t(metrics.status_key, **metrics.status_params))
    lines = [f"{t('hud.status')}: {status}", f"{t('hud.fps')}: {metrics.fps:.1f}"]
    if metrics.calibration_phase is not None:
        lines.append(t("calibration.progress",
                       prompt=t(metrics.calibration_phase.message_key),
                       percent=int(round(metrics.calibration_phase_progress * 100))))
    posture = ("—" if metrics.posture is HeadPosture.UNKNOWN
               else t(metrics.posture.message_key))
    lines.append(f"{t('hud.pose')}: {posture}")
    if metrics.dyaw is not None and metrics.dpitch is not None:
        lines.append(t("hud.pose_angles", dyaw=f"{metrics.dyaw:+.0f}",
                       dpitch=f"{metrics.dpitch:+.0f}"))
    closure = "—" if metrics.closure_ms <= 0.0 else f"{metrics.closure_ms:.0f} ms"
    lines += [
        f"{t('blink.closure_duration')}: {closure}",
        f"{t('blink.long_closure')}: {metrics.long_closure_count}",
        f"{t('posture.head_drops')}: {metrics.head_drop_count}",
        f"{t('blink.count')}: {metrics.blink_count}",
    ]
    if metrics.long_closure_warning:
        lines.append(t("status.long_closure_warning",
                       seconds=f"{metrics.closure_ms / 1000.0:.1f}"))
    return lines + [t("hud.quit")]


def summary_lines(
    t: Translator,
    origin: float,
    closures: list[BlinkEvent],
    drops: list[HeadDropEvent],
    shares: dict[HeadPosture, float],
) -> list[str]:
    """The run in numbers. Times are seconds since the first frame."""
    yes, no = t("bool.yes"), t("bool.no")
    lines = [t("features.title"), "-" * 62,
             t("features.long_closures", count=len(closures))]
    for index, event in enumerate(closures, start=1):
        lines.append(t("features.long_closure_item", index=index,
                       start=f"{event.start - origin:.1f}",
                       duration=f"{event.duration_ms:.0f}",
                       warning=yes if event.warning_reached else no))
    lines.append(t("features.warnings",
                   count=sum(1 for event in closures if event.warning_reached)))
    lines.append(t("features.head_drops", count=len(drops)))
    for index, drop in enumerate(drops, start=1):
        lines.append(t("features.head_drop_item", index=index,
                       start=f"{drop.start - origin:.1f}",
                       duration=f"{drop.duration_ms:.0f}",
                       depth=f"{drop.max_pitch_deg:.0f}"))
    lines.append(t("features.posture_title"))
    total = sum(shares.values())
    for posture in HeadPosture:
        share = shares.get(posture, 0.0)
        percent = 0.0 if total <= 0.0 else 100.0 * share / total
        lines.append(t("features.posture_share", posture=t(posture.message_key),
                       percent=f"{percent:.1f}"))
    return lines


def run(t: Translator, settings: Settings, args: argparse.Namespace) -> int:
    spec = args.source if args.source is not None else str(settings.camera.index)
    if spec.isdigit():
        print(t("camera.opening"), flush=True)
    source = open_source(spec, settings.camera)
    if isinstance(source, CameraSource):
        print(t("camera.opened", index=source.index, backend=source.backend_used,
                width=source.width, height=source.height))
    clock = frame_clock(source)
    eye_labels = (t("hud.eye_right"), t("hud.eye_left"))

    closures: list[BlinkEvent] = []
    drops: list[HeadDropEvent] = []
    shares: dict[HeadPosture, float] = defaultdict(float)
    origin: float | None = None
    previous: Metrics | None = None

    pipeline = BlinkPipeline(settings)
    if args.calibrate:
        pipeline.start_calibration()
        print(t("calibration.phase.eyes"))

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setWindowTitle(WINDOW, t("app.title"))
    try:
        with source, pipeline:
            while True:
                raw = source.read()
                if raw is None:
                    print(t("camera.source_ended"))
                    break
                frame = stamp(raw, clock)
                metrics = pipeline.process(frame)
                if origin is None:
                    origin = metrics.timestamp
                if previous is not None:
                    # Time-weighted like PERCLOS: the interval up to this
                    # frame belongs to the posture held during it.
                    shares[previous.posture] += max(
                        0.0, metrics.timestamp - previous.timestamp)
                previous = metrics

                event = metrics.blink_event
                if event is not None and not event.is_blink:
                    closures.append(event)
                    print(t("features.long_closure_item", index=len(closures),
                            start=f"{event.start - origin:.1f}",
                            duration=f"{event.duration_ms:.0f}",
                            warning=t("bool.yes" if event.warning_reached
                                      else "bool.no")))
                if metrics.head_drop_event is not None:
                    drops.append(metrics.head_drop_event)

                canvas = render_frame(
                    frame.image, pipeline.last_result, mirror=not args.no_mirror,
                    lines=hud_lines(t, metrics), eye_labels=eye_labels)
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ESCAPE):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    print()
    for line in summary_lines(t, origin or 0.0, closures, drops, shares):
        print(line)
    return 0


def main(argv: list[str] | None = None) -> int:
    enable_utf8_output()
    args = parse_args(argv)
    t = Translator(args.lang)
    try:
        return run(t, Settings.load(), args)
    except LocalizedError as exc:
        print(exc.localize(t), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
