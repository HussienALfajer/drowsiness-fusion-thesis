"""Aufgabe 4 — Blinzler erkennen und zählen.

Runs the blink state machine on a live camera or a recorded clip and shows the
four values the Aufgabe asks for — number of blinks, current eye state,
duration of the last blink, blinks per minute — next to the current EAR and a
live strip of the last seconds with both hysteresis thresholds drawn in, so a
crossing is visible as it happens.

    .venv/Scripts/python.exe scripts/step4_blinks.py
    .venv/Scripts/python.exe scripts/step4_blinks.py --source recordings/reference_normal.mp4 --lang en
    .venv/Scripts/python.exe scripts/step4_blinks.py --no-calibrate

The run begins with a ten-second calibration: blink normally and look at the
camera. `r` resets the measurement, `c` recalibrates, `q` or `ESC` quits.

Wiring only. The state machine is `blinkdetect.blink`, the thresholds
`blinkdetect.calibration`, the EAR `blinkdetect.ear`, every drawn pixel
`blinkdetect.overlay`.

One thing here is a decision rather than wiring, and it is deliberate: which
clock the measurement runs on. See `measurement_clock`.
"""
from __future__ import annotations

import argparse
import sys
from collections import deque
from typing import Deque

import cv2

from blinkdetect.blink import BlinkDetector
from blinkdetect.calibration import Calibrator, Thresholds
from blinkdetect.camera import (
    CameraSource,
    Frame,
    FrameSource,
    frame_clock,
    open_source,
)
from blinkdetect.config import Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.ear import MedianFilter, eye_openness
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

WINDOW = "blinkdetect.step4"
ESCAPE = 27

STRIP_RECT = (12, 384, 280, 84)
STRIP_HEADROOM = 1.25

NOTICE_SECONDS = 4.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="step4_blinks.py",
        description="Aufgabe 4: detect and count blinks.",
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
        "--no-mirror", action="store_true",
        help="show the original orientation instead of a mirrored preview")
    return parser.parse_args(argv)


class MeasurementClock:
    """The one clock the whole run is timed against.

    `Calibrator` compares the timestamps it is handed against the clock it was
    constructed with, so the two have to share an origin. Handing the
    calibrator media-time stamps while it reads `perf_counter()` for "now"
    makes `elapsed` come out negative and the progress bar sit at 0 % for
    ever — which is exactly what happened the first time this script ran
    against the reference clip.

    So there is one clock object: the frame loop stamps each frame through it,
    and the calibrator asks it for the time. `stamp()` must therefore run
    before anything else in the iteration, and `start()` on the calibrator
    must not happen until the first frame has been stamped.

    Which clock that is, and why a file has to be measured in media time rather
    than wall time, is `camera.frame_clock()` — shared with
    `scripts/step5_perclos.py` and `worker.CaptureWorker` so that no entry
    point can answer the question differently. What is added here is only
    `now`, the running position the HUD and the calibrator are timed on.
    """

    def __init__(self, source: FrameSource) -> None:
        self._of_frame = frame_clock(source)
        self.now = 0.0

    def stamp(self, frame: Frame) -> float:
        self.now = self._of_frame(frame)
        return self.now

    def __call__(self) -> float:
        return self.now


def status_line(t: Translator, result: FaceResult) -> str:
    if not result.detected:
        return t("face.not_detected")
    if result.multiple_faces:
        return t("face.multiple", count=result.face_count)
    return t("face.detected")


def rate_text(t: Translator, detector: BlinkDetector, now: float) -> str:
    """Blinks per minute, marked as an extrapolation while it is one.

    Never present an extrapolation as a measurement: for the first minute of a
    session the value is `count / elapsed * 60`, and three blinks in ten
    seconds read as 18 per minute on evidence that cannot support the number.
    """
    value = f"{detector.blinks_per_minute(now):.1f}"
    if detector.is_extrapolated:
        value = t("blink.per_minute_estimated", value=value)
    return value


def measurement_lines(
    t: Translator,
    detector: BlinkDetector,
    filtered: float | None,
    thresholds: Thresholds,
    now: float,
) -> list[str]:
    """The four values Aufgabe 4 requires, plus the EAR they come from."""
    ear = "—" if filtered is None else f"{filtered:.3f}"
    state = t(detector.state.message_key)
    if detector.is_closed:
        state += f" ({detector.closure_duration_ms:.0f} ms)"
    duration = detector.last_blink_duration_ms
    last = "—" if duration is None else f"{duration:.0f} ms"
    return [
        f"{t('hud.ear_mean')}: {ear}",
        f"{t('blink.state')}: {state}",
        f"{t('blink.count')}: {detector.blink_count}",
        f"{t('blink.long_closure')}: {detector.long_closure_count}",
        f"{t('blink.last_duration')}: {last}",
        f"{t('blink.per_minute')}: {rate_text(t, detector, now)}",
        f"{t('hud.threshold')}: {thresholds.t_close:.3f} / {thresholds.t_open:.3f}"
        + ("" if thresholds.calibrated else " *"),
    ]


def summary_line(
    t: Translator,
    detector: BlinkDetector,
    durations_ms: list[float],
    now: float,
) -> str:
    """One line for the console at the end of a run.

    This is the line PLAN-08 compares against hand-annotated ground truth, so
    it carries the count, the classification split and the mean duration
    rather than a verdict. `durations_ms` holds the blinks only — averaging a
    three-second closure into it would move the mean by a second.
    """
    mean_ms = sum(durations_ms) / len(durations_ms) if durations_ms else 0.0
    return t(
        "blink.summary",
        blinks=detector.blink_count,
        closures=detector.long_closure_count,
        mean_ms=f"{mean_ms:.0f}",
        bpm=f"{detector.blinks_per_minute(now):.1f}",
    )


def run(t: Translator, settings: Settings, args: argparse.Namespace) -> int:
    spec = args.source if args.source is not None else str(settings.camera.index)
    if spec.isdigit():
        print(t("camera.opening"), flush=True)

    source = open_source(spec, settings.camera)
    if isinstance(source, CameraSource):
        print(t("camera.opened", index=source.index, backend=source.backend_used,
                width=source.width, height=source.height))
    clock = MeasurementClock(source)

    eye_labels = (t("hud.eye_right"), t("hud.eye_left"))
    meter = FpsMeter()
    median = MedianFilter(settings.signal.median_window)
    calibrator = Calibrator(settings.signal, clock=clock)
    history: Deque[tuple[float, float]] = deque()

    thresholds: Thresholds | None = None
    detector: BlinkDetector | None = None
    durations_ms: list[float] = []
    notice: str | None = None
    notice_until: float | None = None
    now = 0.0
    # The calibration cannot start before the first frame has been stamped:
    # until then the clock reads 0.0 while a camera's timestamps are in the
    # 10^5-second range, and the run would be "finished" on its first frame.
    start_calibration = args.calibrate

    if args.calibrate:
        print(t("calibration.instruction"))
    else:
        thresholds = Thresholds.fallback(settings.signal)
        detector = BlinkDetector(thresholds, settings.blink)
        notice = t("calibration.skipped")

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setWindowTitle(WINDOW, t("app.title"))
    try:
        with source, FaceLandmarkDetector() as landmarker:
            while True:
                frame = source.read()
                if frame is None:
                    print(t("camera.source_ended"))
                    break
                now = clock.stamp(frame)
                if start_calibration:
                    calibrator.start()
                    start_calibration = False
                meter.tick(frame.timestamp)
                result = landmarker.detect(frame)

                filtered: float | None = None
                if result.detected and result.points is not None:
                    filtered = median.push(eye_openness(result.points).mean)
                else:
                    # The face is gone. The filter must not carry values from
                    # before the gap across it, and the machine is simply not
                    # fed — holding the state is the right behaviour for a
                    # blink that happens to straddle a dropped frame. Bridging
                    # a longer gap and marking the frame invalid is PLAN-05.
                    median.reset()

                if thresholds is None or detector is None:
                    # --- calibrating ---------------------------------------
                    if filtered is not None:
                        calibrator.add(filtered, timestamp=now)
                    if calibrator.progress >= 1.0:
                        try:
                            thresholds = calibrator.finish()
                            notice = t("calibration.done",
                                       open=f"{thresholds.ear_open:.3f}",
                                       closed=f"{thresholds.ear_closed:.3f}")
                            notice_until = now + NOTICE_SECONDS
                            print(notice)
                        except CalibrationError as exc:
                            thresholds = Thresholds.fallback(settings.signal)
                            notice = exc.localize(t)
                            notice_until = None
                            print(notice, file=sys.stderr)
                        detector = BlinkDetector(thresholds, settings.blink)
                    percent = int(round(calibrator.progress * 100))
                    lines = [
                        t("calibration.running", percent=percent),
                        t("calibration.instruction"),
                    ]
                    strip_range = (
                        0.0,
                        Thresholds.fallback(settings.signal).ear_open
                        * STRIP_HEADROOM,
                    )
                else:
                    # --- measuring -----------------------------------------
                    if filtered is not None:
                        event = detector.update(filtered, now)
                        if event is not None and event.is_blink:
                            durations_ms.append(event.duration_ms)
                        history.append((now, filtered))
                    lines = measurement_lines(t, detector, filtered,
                                              thresholds, now)
                    strip_range = (0.0, thresholds.ear_open * STRIP_HEADROOM)

                cutoff = now - settings.ui.graph_seconds
                while history and history[0][0] < cutoff:
                    history.popleft()

                if notice_until is not None and now > notice_until:
                    notice, notice_until = None, None

                head = [
                    f"{t('hud.status')}: {status_line(t, result)}",
                    f"{t('hud.fps')}: {meter.fps:.1f}",
                ]
                tail = [t("hud.reset"), t("hud.recalibrate"), t("hud.quit")]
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
                if key == ord("r") and detector is not None:
                    detector.reset()
                    durations_ms.clear()
                    history.clear()
                    notice = t("measurement.reset")
                    notice_until = now + NOTICE_SECONDS
                    print(notice)
                if key == ord("c"):
                    calibrator.start()
                    median.reset()
                    history.clear()
                    thresholds, detector = None, None
                    durations_ms.clear()
                    notice, notice_until = None, None
                    print(t("calibration.instruction"))
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    if detector is not None:
        print(summary_line(t, detector, durations_ms, now))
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
