"""Aufgabe 3 — numerischer Augenöffnungswert.

Computes an eye-openness value per eye, calibrates the thresholds on the person
in front of the camera, and shows both eyes' EAR, their mean, the resulting
open/closed state, the normalised openness, the head pose and a live strip of
the last seconds so a threshold crossing is visible as it happens.

    .venv/Scripts/python.exe scripts/step3_ear.py
    .venv/Scripts/python.exe scripts/step3_ear.py --source recordings/reference_normal.mp4
    .venv/Scripts/python.exe scripts/step3_ear.py --no-calibrate --lang en
    .venv/Scripts/python.exe scripts/step3_ear.py --classic

The run begins with a ten-second calibration: blink normally and look at the
camera. `c` restarts it, `q` or `ESC` quits.

Wiring only. The EAR formulas are in `blinkdetect.ear`, the thresholds in
`blinkdetect.calibration`, the head pose in `blinkdetect.pose` and every pixel
drawn here in `blinkdetect.overlay`.
"""
from __future__ import annotations

import argparse
import sys
from collections import deque
from typing import Deque

import cv2

from blinkdetect.calibration import Calibrator, Thresholds
from blinkdetect.camera import CameraSource, FrameSource, open_source
from blinkdetect.config import Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.ear import EyeOpenness, MedianFilter, eye_openness
from blinkdetect.errors import CalibrationError, LocalizedError
from blinkdetect.fps import FpsMeter
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, Translator
from blinkdetect.landmarks import FaceLandmarkDetector, FaceResult
from blinkdetect.overlay import (
    T_CLOSE_COLOR,
    T_OPEN_COLOR,
    draw_signal_strip,
    render_frame,
)
from blinkdetect.pose import HeadPose, estimate_pose

WINDOW = "blinkdetect.step3"
ESCAPE = 27

STRIP_RECT = (12, 384, 280, 84)
"""Bottom left, clear of the HUD panel at the top left."""

STRIP_HEADROOM = 1.25
"""The strip's vertical range is the calibrated open value times this, so a
wider-than-calibrated eye still has somewhere to go and the scale stays fixed."""

NOTICE_SECONDS = 4.0
"""How long a successful calibration keeps reporting its result. Failures and
the uncalibrated warning stay up until something changes them."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="step3_ear.py",
        description="Aufgabe 3: eye-openness value, thresholds and head pose.",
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
        help="measure this person's open and closed EAR first (default)")
    parser.add_argument(
        "--no-calibrate", dest="calibrate", action="store_false",
        help="skip calibration and run on the literature defaults")
    parser.add_argument(
        "--robust", dest="robust", action="store_true", default=True,
        help="three-pair EAR (default)")
    parser.add_argument(
        "--classic", dest="robust", action="store_false",
        help="classic two-pair EAR of Soukupova & Cech")
    parser.add_argument(
        "--no-mirror", action="store_true",
        help="show the original orientation instead of a mirrored preview")
    return parser.parse_args(argv)


def is_closed(ear: float, thresholds: Thresholds, was_closed: bool) -> bool:
    """The displayed open/closed state, with hysteresis.

    Two thresholds and not one: a single boundary makes the label flicker every
    time the value grazes it. This is a display state only — it has no timing
    and counts nothing. The real, millisecond-gated state machine that decides
    what is a blink and what is a long closure is `blink.py` (Aufgabe 4).
    """
    if was_closed:
        return ear < thresholds.t_open
    return ear <= thresholds.t_close


def pose_line(t: Translator, pose: HeadPose | None) -> str:
    if pose is None:
        return f"{t('hud.pose')}: —"
    text = (f"{t('hud.pose')}: yaw {pose.yaw:+.0f}° pitch {pose.pitch:+.0f}° "
            f"roll {pose.roll:+.0f}°")
    return text if pose.valid else f"{text} — {t('pose.invalid')}"


def status_line(t: Translator, result: FaceResult) -> str:
    if not result.detected:
        return t("face.not_detected")
    if result.multiple_faces:
        return t("face.multiple", count=result.face_count)
    return t("face.detected")


def calibration_lines(t: Translator, calibrator: Calibrator) -> list[str]:
    percent = int(round(calibrator.progress * 100))
    return [
        t("calibration.running", percent=percent),
        t("calibration.instruction"),
    ]


def measurement_lines(
    t: Translator,
    openness: EyeOpenness | None,
    filtered: float | None,
    thresholds: Thresholds,
    pose: HeadPose | None,
) -> list[str]:
    """The four values Aufgabe 3 asks for, plus the context to judge them by."""
    if openness is None or filtered is None:
        return [
            f"{t('hud.ear_left')}: —",
            f"{t('hud.ear_right')}: —",
            f"{t('hud.ear_mean')}: —",
            f"{t('hud.openness')}: —",
            pose_line(t, pose),
        ]
    return [
        f"{t('hud.ear_left')}: {openness.left:.3f}",
        f"{t('hud.ear_right')}: {openness.right:.3f}",
        f"{t('hud.ear_mean')}: {filtered:.3f}",
        f"{t('hud.openness')}: {thresholds.openness(filtered) * 100:.0f}%",
        pose_line(t, pose),
    ]


def run(t: Translator, settings: Settings, args: argparse.Namespace) -> int:
    spec = args.source if args.source is not None else str(settings.camera.index)
    if spec.isdigit():
        print(t("camera.opening"), flush=True)

    source = open_source(spec, settings.camera)
    if isinstance(source, CameraSource):
        print(t("camera.opened", index=source.index, backend=source.backend_used,
                width=source.width, height=source.height))

    eye_labels = (t("hud.eye_right"), t("hud.eye_left"))
    meter = FpsMeter()
    median = MedianFilter(settings.signal.median_window)
    calibrator = Calibrator(settings.signal)
    history: Deque[tuple[float, float]] = deque()

    thresholds: Thresholds | None = None
    notice: str | None = None
    notice_until: float | None = None
    closed = False

    if args.calibrate:
        calibrator.start()
        print(t("calibration.instruction"))
    else:
        thresholds = Thresholds.fallback(settings.signal)
        notice = t("calibration.skipped")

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

                openness: EyeOpenness | None = None
                filtered: float | None = None
                pose: HeadPose | None = None
                if result.detected and result.points is not None:
                    openness = eye_openness(result.points, robust=args.robust)
                    filtered = median.push(openness.mean)
                    pose = estimate_pose(
                        result.points, (source.width, source.height),
                        settings.pose)
                else:
                    # The face is gone; the window must not keep showing the
                    # value it had when it left.
                    median.reset()

                if thresholds is None:
                    # --- calibrating ---------------------------------------
                    if filtered is not None:
                        # Deliberately NOT gated on `pose.valid`, however
                        # tempting that is. The pose estimate is itself
                        # perturbed by the eyelids, because the lid points are
                        # part of the mesh the head model is fitted to:
                        # measured on the reference clip, closing the eyes
                        # alone moves yaw by -5.1 deg and pitch by +1.9 deg.
                        # A pose gate here therefore drops closed-eye frames
                        # preferentially whenever the head sits near a limit —
                        # and those are the only frames that establish
                        # `ear_closed`. The result is a calibration that fails
                        # with "separation too small" for somebody who blinked
                        # perfectly well. The gate belongs on the measurement,
                        # not on the sample it is measured against.
                        calibrator.add(filtered, timestamp=frame.timestamp)
                    if calibrator.progress >= 1.0:
                        try:
                            thresholds = calibrator.finish()
                            notice = t("calibration.done",
                                       open=f"{thresholds.ear_open:.3f}",
                                       closed=f"{thresholds.ear_closed:.3f}")
                            notice_until = frame.timestamp + NOTICE_SECONDS
                            print(notice)
                        except CalibrationError as exc:
                            thresholds = Thresholds.fallback(settings.signal)
                            notice = exc.localize(t)
                            notice_until = None
                            print(notice, file=sys.stderr)
                        closed = False
                    lines = calibration_lines(t, calibrator)
                    # No thresholds yet, so the strip is scaled by the
                    # literature default rather than by a number invented
                    # here — and it keeps the same scale once the person's own
                    # values arrive, so the trace does not jump.
                    strip_range = (
                        0.0,
                        Thresholds.fallback(settings.signal).ear_open
                        * STRIP_HEADROOM,
                    )
                else:
                    # --- measuring -----------------------------------------
                    if filtered is not None:
                        closed = is_closed(filtered, thresholds, closed)
                        history.append((frame.timestamp, filtered))
                    state = t("eye.closed" if closed else "eye.open")
                    lines = measurement_lines(t, openness, filtered,
                                              thresholds, pose)
                    lines[2] += f"  [{state}]"
                    lines.append(
                        f"{t('hud.threshold')}: {thresholds.t_close:.3f} / "
                        f"{thresholds.t_open:.3f}"
                        + ("" if thresholds.calibrated else " *"))
                    strip_range = (0.0, thresholds.ear_open * STRIP_HEADROOM)

                # Older than the graph window: dropped by time, not by count,
                # so the strip covers the same seconds whatever the frame rate.
                cutoff = frame.timestamp - settings.ui.graph_seconds
                while history and history[0][0] < cutoff:
                    history.popleft()

                if notice_until is not None and frame.timestamp > notice_until:
                    notice, notice_until = None, None

                head = [
                    f"{t('hud.status')}: {status_line(t, result)}",
                    f"{t('hud.fps')}: {meter.fps:.1f}",
                ]
                tail = [t("hud.recalibrate"), t("hud.quit")]
                if notice:
                    tail.insert(0, notice)

                canvas = render_frame(
                    frame.image, result,
                    mirror=not args.no_mirror,
                    lines=head + lines + tail,
                    eye_labels=eye_labels,
                )
                marks = (
                    []
                    if thresholds is None
                    else [(thresholds.t_close, T_CLOSE_COLOR),
                          (thresholds.t_open, T_OPEN_COLOR)]
                )
                canvas = draw_signal_strip(
                    canvas, [value for _, value in history],
                    STRIP_RECT, strip_range, thresholds=marks)
                cv2.imshow(WINDOW, canvas)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ESCAPE):
                    break
                if key == ord("c"):
                    calibrator.start()
                    median.reset()
                    history.clear()
                    thresholds = None
                    notice, notice_until = None, None
                    closed = False
                    print(t("calibration.instruction"))
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    if thresholds is not None and thresholds.calibrated:
        print(t("calibration.done",
                open=f"{thresholds.ear_open:.3f}",
                closed=f"{thresholds.ear_closed:.3f}"))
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
