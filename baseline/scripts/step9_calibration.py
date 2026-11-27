"""Aufgabe 9 — Personenbezogene Kalibrierung.

Runs the guided calibration — eyes, closed mouth, wide-open mouth — on a live
camera or a recorded clip and prints every threshold it derived, each with
where it came from: this person's calibration (`auto`) or a fallback.

    .venv/Scripts/python.exe scripts/step9_calibration.py
    .venv/Scripts/python.exe scripts/step9_calibration.py --source recordings/reference_normal.mp4 --lang en
    .venv/Scripts/python.exe scripts/step9_calibration.py --compare --lang en

Follow the prompt at the top of the picture: ten seconds of normal blinking
while looking at the screen, then three seconds with the mouth relaxed and
closed, then three seconds with the mouth wide open as for a yawn. The run
ends by itself when the sequence is complete; `q` or `ESC` ends it early.

`--compare` runs every annotated recording twice — on the fixed literature
thresholds and on the personal ones — scores both against the annotation over
the same span, writes `data/threshold_comparison.csv` and prints the table.

Wiring only. The calibration is `blinkdetect.calibration.GuidedCalibrator`
inside `blinkdetect.pipeline.BlinkPipeline`, the comparison is
`blinkdetect.evaluation.compare_thresholds`, every sentence is from
`blinkdetect.i18n`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from blinkdetect.calibration import CalibrationPhase
from blinkdetect.camera import CameraSource, frame_clock, open_source, stamp
from blinkdetect.config import REPO_ROOT, Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.errors import LocalizedError
from blinkdetect.evaluation import (
    MODE_KEYS,
    compare_thresholds,
    comparison_markdown,
    find_clips,
    person_count,
    write_comparison_csv,
)
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, Translator
from blinkdetect.overlay import render_frame
from blinkdetect.pipeline import BlinkPipeline
from blinkdetect.recorder import dialect_for
from blinkdetect.thresholds import ThresholdName, ThresholdSource

WINDOW = "blinkdetect.step9"
ESCAPE = 27

RECORDINGS = REPO_ROOT / "recordings"
DEFAULT_OUT = REPO_ROOT / "data" / "threshold_comparison.csv"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="step9_calibration.py",
        description="Aufgabe 9: personal calibration of every threshold.",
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
        help="run the guided calibration (default)")
    parser.add_argument(
        "--no-calibrate", dest="calibrate", action="store_false",
        help="skip it and show the fallback values")
    parser.add_argument(
        "--compare", action="store_true",
        help="compare fixed against personal thresholds on every annotated "
             "recording instead")
    parser.add_argument(
        "--recordings", default=str(RECORDINGS),
        help="folder of annotated recordings for --compare")
    parser.add_argument(
        "--out", default=str(DEFAULT_OUT),
        help="where --compare writes its table")
    parser.add_argument(
        "--no-mirror", action="store_true",
        help="show the original orientation instead of a mirrored preview")
    return parser.parse_args(argv)


def source_text(t: Translator, source: ThresholdSource) -> str:
    return t(source.message_key)


def threshold_text(name: ThresholdName, value: float) -> str:
    """Three decimals for a ratio, whole numbers for ms and degrees."""
    return f"{value:.{name.decimals}f}"


def report(t: Translator, pipeline: BlinkPipeline) -> None:
    """Every derived value, and where each one came from."""
    personal = pipeline.personal
    thresholds = pipeline.threshold_set
    auto = t(ThresholdSource.AUTO.message_key)
    fallback = t(ThresholdSource.FALLBACK.message_key)

    print()
    print(t("calibration.result_title"))
    print("-" * 62)
    eyes = personal.eyes
    print(t("calibration.eyes_result", open=f"{eyes.ear_open:.3f}",
            closed=f"{eyes.ear_closed:.3f}",
            source=fallback if personal.eyes_fallback else auto))
    if personal.eyes_error is not None:
        print(personal.eyes_error.localize(t))

    closed_frames, open_frames = personal.mouth_frames
    print(t("calibration.mouth_samples", closed=closed_frames, open=open_frames))
    if personal.mouth is not None:
        print(t("calibration.mouth_result",
                closed=f"{personal.mouth.mar_closed:.3f}",
                open=f"{personal.mouth.mar_open:.3f}", source=auto))
    if personal.mouth_error is not None:
        print(personal.mouth_error.localize(t))

    neutral = personal.neutral
    print(t("calibration.neutral_result", yaw=f"{neutral.yaw:+.1f}",
            pitch=f"{neutral.pitch:+.1f}",
            source=fallback if neutral.fallback else auto))
    print()
    for name in ThresholdName:
        print(t("calibration.threshold_line", name=t(name.label_key),
                value=threshold_text(name, thresholds.value(name)),
                source=source_text(t, thresholds.source(name))))


def calibrate(t: Translator, settings: Settings, args: argparse.Namespace) -> int:
    spec = args.source if args.source is not None else str(settings.camera.index)
    if spec.isdigit():
        print(t("camera.opening"), flush=True)
    source = open_source(spec, settings.camera)
    if isinstance(source, CameraSource):
        print(t("camera.opened", index=source.index, backend=source.backend_used,
                width=source.width, height=source.height))
    clock = frame_clock(source)
    eye_labels = (t("hud.eye_right"), t("hud.eye_left"))

    pipeline = BlinkPipeline(settings)
    if args.calibrate:
        pipeline.start_calibration()
        print(t("calibration.phase.eyes"))
    last_phase: CalibrationPhase | None = CalibrationPhase.EYES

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
                phase = metrics.calibration_phase
                if phase is not None and phase is not last_phase:
                    print(t(phase.message_key))
                last_phase = phase

                lines = [f"{t('hud.status')}: " + (
                    t("face.detected") if metrics.status_key is None
                    else t(metrics.status_key, **metrics.status_params))]
                if phase is not None:
                    lines.append(t(
                        "calibration.progress", prompt=t(phase.message_key),
                        percent=int(round(metrics.calibration_phase_progress * 100))))
                ear = "—" if metrics.ear_mean is None else f"{metrics.ear_mean:.3f}"
                mar = "—" if metrics.mar is None else f"{metrics.mar:.3f}"
                lines += [f"{t('hud.ear_mean')}: {ear}", f"{t('hud.mar')}: {mar}",
                          t("hud.quit")]
                canvas = render_frame(
                    frame.image, pipeline.last_result, mirror=not args.no_mirror,
                    lines=lines, eye_labels=eye_labels)
                cv2.imshow(WINDOW, canvas)

                if args.calibrate and phase is None:
                    break  # the sequence is complete
                if not args.calibrate:
                    break  # nothing to wait for: report the fallback at once
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ESCAPE):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            report(t, pipeline)
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    return 0


def compare(t: Translator, settings: Settings, args: argparse.Namespace) -> int:
    clips = find_clips(Path(args.recordings))
    if not clips:
        print(t("eval.no_clips", path=str(args.recordings)), file=sys.stderr)
        return 1
    print(t("compare.title"))
    print("=" * 62)

    def on_run(clip: Path, mode: str) -> None:
        print(t("compare.clip_running", clip=clip.name, mode=t(MODE_KEYS[mode])),
              flush=True)

    rows = compare_thresholds(clips, settings, on_run=on_run)
    dialect = dialect_for(settings.csv.dialect)
    target = write_comparison_csv(Path(args.out), rows, t, dialect)
    print()
    print(comparison_markdown(rows, t, dialect))
    print()
    print(t("compare.persons_note", persons=person_count(rows)))
    print(t("compare.written", path=str(target)))
    return 0


def main(argv: list[str] | None = None) -> int:
    enable_utf8_output()
    args = parse_args(argv)
    t = Translator(args.lang)
    try:
        settings = Settings.load()
        if args.compare:
            return compare(t, settings, args)
        return calibrate(t, settings, args)
    except LocalizedError as exc:
        print(exc.localize(t), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
