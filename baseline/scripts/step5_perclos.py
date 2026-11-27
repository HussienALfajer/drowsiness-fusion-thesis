"""Aufgabe 5 — Vereinfachten PERCLOS-Wert berechnen.

Runs the complete pipeline on a live camera or a recorded clip and shows what
the Aufgabe asks for — the PERCLOS percentage, the time window it was computed
over, how many frames of that window carried a measurement, and a warning when
no face is found — next to everything Aufgabe 4 already displayed, because from
here on a single `Metrics` object carries all of it.

    .venv/Scripts/python.exe scripts/step5_perclos.py
    .venv/Scripts/python.exe scripts/step5_perclos.py --source recordings/reference_normal.mp4 --window 30 --lang en
    .venv/Scripts/python.exe scripts/step5_perclos.py --no-calibrate

The run begins with a ten-second calibration: blink normally and look at the
camera. `w` switches the window between 30 s and 60 s, `r` resets the
measurement, `c` recalibrates, `q` or `ESC` quits.

Wiring only. Every number comes from `blinkdetect.pipeline.BlinkPipeline`, every
drawn pixel from `blinkdetect.overlay`, every sentence from `blinkdetect.i18n`.
The one decision made here rather than in the core is which clock the frames are
stamped with — see `MeasurementClock`.
"""
from __future__ import annotations

import argparse
import sys
from collections import deque
from typing import Deque

import cv2

from blinkdetect.camera import (
    CameraSource,
    Frame,
    FrameSource,
    frame_clock,
    open_source,
    stamp,
)
from blinkdetect.config import Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.errors import LocalizedError
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, Translator
from blinkdetect.overlay import (
    T_CLOSE_COLOR,
    T_OPEN_COLOR,
    draw_signal_strip,
    render_frame,
)
from blinkdetect.pipeline import BlinkPipeline, Metrics

WINDOW = "blinkdetect.step5"
ESCAPE = 27

STRIP_RECT = (12, 384, 280, 84)
STRIP_HEADROOM = 1.25

WINDOW_CHOICES = (30, 60)

NOTICE_SECONDS = 4.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="step5_perclos.py",
        description="Aufgabe 5: compute a simplified PERCLOS value.",
    )
    parser.add_argument(
        "--source", default=None,
        help="camera index (e.g. 0) or path to a video file; "
             "defaults to the index in config/settings.json")
    parser.add_argument(
        "--lang", choices=list(LANGUAGES), default=DEFAULT_LANGUAGE,
        help="language of the on-screen and console text")
    parser.add_argument(
        "--window", type=int, choices=list(WINDOW_CHOICES), default=None,
        help="PERCLOS window in seconds; defaults to config/settings.json")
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
    """Stamps every frame on the clock the whole run is timed against.

    `BlinkPipeline.process()` reads `Frame.timestamp` and nothing else — it
    owns no clock, which is what lets the same code run against a camera, a
    file and a synthetic sequence. Choosing the clock is therefore the caller's
    job, and re-stamping the frame is how the choice is expressed: the pipeline,
    the calibration inside it and the PERCLOS window then all agree by
    construction, instead of agreeing because three call sites were kept in
    step by hand.

    Which clock that is, and why a file needs media time rather than wall time,
    is `camera.frame_clock()` — shared with `worker.CaptureWorker` so the GUI
    and this script cannot answer the question differently. What is added here
    is only `now`, the running position the HUD and the notices are timed on.
    """

    def __init__(self, source: FrameSource) -> None:
        self._of_frame = frame_clock(source)
        self.now = 0.0

    def stamp(self, frame: Frame) -> Frame:
        stamped = stamp(frame, self._of_frame)
        self.now = stamped.timestamp
        return stamped


def status_text(t: Translator, metrics: Metrics) -> str:
    """The pipeline's single most important warning, or "face detected".

    The priority ordering lives in `pipeline.STATUS_PRIORITY`; this script only
    translates the winner. A `None` key means nothing is wrong.
    """
    if metrics.status_key is None:
        return t("face.detected")
    return t(metrics.status_key, **metrics.status_params)


def perclos_text(t: Translator, metrics: Metrics) -> str:
    """The percentage, or an em dash when the window may not be reported."""
    if metrics.perclos.percent is None:
        return t("perclos.unavailable")
    return f"{metrics.perclos.percent:.1f} %"


def rate_text(t: Translator, metrics: Metrics) -> str:
    """Blinks per minute, marked as an extrapolation while it is one."""
    value = f"{metrics.blinks_per_minute:.1f}"
    if metrics.blinks_per_minute_extrapolated:
        value = t("blink.per_minute_estimated", value=value)
    return value


def measurement_lines(t: Translator, metrics: Metrics, pipeline: BlinkPipeline
                      ) -> list[str]:
    """Everything Aufgabe 4 showed, plus the four values Aufgabe 5 adds.

    The threshold line shows the pair the counter is using, which follows the
    tracked baseline after calibration (`BlinkPipeline.blink_thresholds`).
    """
    thresholds = pipeline.blink_thresholds
    ear = "—" if metrics.ear_mean is None else f"{metrics.ear_mean:.3f}"
    openness = (
        "—" if metrics.openness is None else f"{metrics.openness * 100.0:.0f}%")
    duration = metrics.last_blink_duration_ms
    last = "—" if duration is None else f"{duration:.0f} ms"
    perclos = metrics.perclos
    return [
        f"{t('hud.ear_mean')}: {ear}",
        f"{t('hud.openness')}: {openness}",
        f"{t('blink.state')}: {t(metrics.eye_state.message_key)}",
        f"{t('blink.count')}: {metrics.blink_count}",
        f"{t('blink.long_closure')}: {metrics.long_closure_count}",
        f"{t('blink.last_duration')}: {last}",
        f"{t('blink.per_minute')}: {rate_text(t, metrics)}",
        f"{t('perclos.label')}: {perclos_text(t, metrics)}",
        f"{t('perclos.window')}: {perclos.window_s:.0f} s",
        f"{t('perclos.valid_frames')}: {perclos.valid_frames}"
        f" / {perclos.total_frames}",
        f"{t('hud.threshold')}: {thresholds.t_close:.3f} / {thresholds.t_open:.3f}"
        + ("" if thresholds.calibrated else " *"),
    ]


def warning_lines(t: Translator, metrics: Metrics) -> list[str]:
    """The explicit warnings the Aufgabe asks to be visible on screen.

    Separate from the status line on purpose: the status line names the
    condition, these name its consequence for the measurement, and the second
    is what a supervisor covering the lens is actually checking for.
    """
    lines: list[str] = []
    if not metrics.face_detected and not metrics.bridged:
        lines.append(t("perclos.no_face_warning"))
    if metrics.bridged:
        lines.append(t("pipeline.bridged"))
    return lines


def summary_lines(
    t: Translator, metrics: Metrics, durations_ms: list[float]
) -> list[str]:
    """Two lines for the console at the end of a run.

    This is what PLAN-08 compares against hand-annotated ground truth, so it
    carries the counts and the evidence rather than a verdict. `durations_ms`
    holds the blinks only — averaging a three-second closure into it would move
    the mean by a second.
    """
    perclos = metrics.perclos
    mean_ms = sum(durations_ms) / len(durations_ms) if durations_ms else 0.0
    return [
        t("blink.summary",
          blinks=metrics.blink_count,
          closures=metrics.long_closure_count,
          mean_ms=f"{mean_ms:.0f}",
          bpm=f"{metrics.blinks_per_minute:.1f}"),
        f"{t('perclos.label')}: {perclos_text(t, metrics)}"
        f" ({t('perclos.window')}: {perclos.window_s:.0f} s,"
        f" {t('perclos.valid_frames')}: {perclos.valid_frames}"
        f" / {perclos.total_frames} = {perclos.validity * 100.0:.0f}%)",
    ]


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
    window_s = float(args.window if args.window is not None
                     else settings.perclos.window_s)
    history: Deque[tuple[float, float]] = deque()
    durations_ms: list[float] = []
    notice: str | None = None
    notice_until: float | None = None
    metrics: Metrics | None = None

    pipeline = BlinkPipeline(settings)
    pipeline.set_perclos_window(window_s)
    if args.calibrate:
        pipeline.start_calibration()
        print(t("calibration.instruction"))
    else:
        notice = t("calibration.skipped")

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setWindowTitle(WINDOW, t("app.title"))
    try:
        with source, pipeline:
            while True:
                raw = source.read()
                if raw is None:
                    print(t("camera.source_ended"))
                    break
                frame = clock.stamp(raw)
                was_calibrating = pipeline.calibrating
                metrics = pipeline.process(frame)
                now = metrics.timestamp

                if was_calibrating and not metrics.calibrating:
                    thresholds = pipeline.thresholds
                    if thresholds.calibrated:
                        notice = t("calibration.done",
                                   open=f"{thresholds.ear_open:.3f}",
                                   closed=f"{thresholds.ear_closed:.3f}")
                        notice_until = now + NOTICE_SECONDS
                        print(notice)
                    else:
                        # A failed calibration lasts for the whole session, so
                        # the status line already carries it permanently
                        # through the calibration slot of the priority order.
                        # Pinning it as a notice as well printed the same
                        # sentence twice on a 640 px HUD.
                        print(status_text(t, metrics), file=sys.stderr)
                        notice, notice_until = None, None

                if metrics.blink_event is not None and metrics.blink_event.is_blink:
                    durations_ms.append(metrics.blink_event.duration_ms)
                if metrics.ear_mean is not None:
                    history.append((now, metrics.ear_mean))
                cutoff = now - settings.ui.graph_seconds
                while history and history[0][0] < cutoff:
                    history.popleft()
                if notice_until is not None and now > notice_until:
                    notice, notice_until = None, None

                if metrics.calibrating:
                    body = [
                        t("calibration.running",
                          percent=int(round(metrics.calibration_progress * 100))),
                        t("calibration.instruction"),
                    ]
                else:
                    body = measurement_lines(t, metrics, pipeline)

                head = [
                    f"{t('hud.status')}: {status_text(t, metrics)}",
                    f"{t('hud.fps')}: {metrics.fps:.1f}",
                ]
                tail = [t("hud.window_toggle"), t("hud.reset"),
                        t("hud.recalibrate"), t("hud.quit")]
                if notice:
                    tail.insert(0, notice)

                canvas = render_frame(
                    frame.image, pipeline.last_result,
                    mirror=not args.no_mirror,
                    lines=head + body + warning_lines(t, metrics) + tail,
                    eye_labels=eye_labels,
                )
                thresholds = pipeline.blink_thresholds
                canvas = draw_signal_strip(
                    canvas, [value for _, value in history], STRIP_RECT,
                    (0.0, thresholds.ear_open * STRIP_HEADROOM),
                    thresholds=[(thresholds.t_close, T_CLOSE_COLOR),
                                (thresholds.t_open, T_OPEN_COLOR)])
                cv2.imshow(WINDOW, canvas)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ESCAPE):
                    break
                if key == ord("w"):
                    window_s = float(
                        WINDOW_CHOICES[0] if window_s == WINDOW_CHOICES[1]
                        else WINDOW_CHOICES[1])
                    pipeline.set_perclos_window(window_s)
                    notice = f"{t('perclos.window')}: {window_s:.0f} s"
                    notice_until = now + NOTICE_SECONDS
                    print(notice)
                if key == ord("r"):
                    pipeline.reset_measurement()
                    durations_ms.clear()
                    history.clear()
                    notice = t("measurement.reset")
                    notice_until = now + NOTICE_SECONDS
                    print(notice)
                if key == ord("c"):
                    pipeline.start_calibration()
                    history.clear()
                    durations_ms.clear()
                    notice, notice_until = None, None
                    print(t("calibration.instruction"))
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    if metrics is not None:
        for line in summary_lines(t, metrics, durations_ms):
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
