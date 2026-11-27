"""Aufgabe 7 — Messwerte als CSV exportieren.

Runs the complete pipeline over a camera or a recorded clip **without a window**
and writes the three files of a session: the per-frame measurements, the blink
events, and the JSON sidecar holding the calibration and the settings. Then it
prints where they went, how many rows were written, and the first two lines of
the CSV — which is what makes the export checkable without opening Excel.

    .venv/Scripts/python.exe scripts/step7_export.py --source recordings/reference_normal.mp4
    .venv/Scripts/python.exe scripts/step7_export.py --source recordings/reference_normal.mp4 --lang en --dialect standard
    .venv/Scripts/python.exe scripts/step7_export.py --seconds 60 --sample-every-n 5

Headless on purpose. The graphical export is the same code — `ui/app.py` builds
the same `SessionRecorder` — so a failure here is a failure there, and this one
can be run over a recorded file on a machine with no camera.

Wiring only. Every number comes from `blinkdetect.pipeline.BlinkPipeline`, every
file from `blinkdetect.recorder`, every sentence from `blinkdetect.i18n`. The
one decision made here rather than in the core is which clock the frames are
stamped with — `camera.frame_clock()`, exactly as in `scripts/step5_perclos.py`
and in the worker behind the window.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from blinkdetect.calibration import Thresholds
from blinkdetect.camera import CameraSource, frame_clock, open_source, stamp
from blinkdetect.config import REPO_ROOT, Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.errors import LocalizedError
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, Translator
from blinkdetect.pipeline import BlinkPipeline, Metrics
from blinkdetect.recorder import (
    DIALECTS,
    SessionRecorder,
    dialect_for,
    session_filename,
)

DATA_DIR = REPO_ROOT / "data"

PREVIEW_LINES = 2
"""Header plus the first data row — enough to see the separator, the BOM's
effect on the umlauts and the decimal mark in one glance."""

PROGRESS_EVERY = 300
"""Frames between progress lines: about ten seconds at 30 FPS."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="step7_export.py",
        description="Aufgabe 7: export the measurements as CSV.",
    )
    parser.add_argument(
        "--source", default=None,
        help="camera index (e.g. 0) or path to a video file; "
             "defaults to the index in config/settings.json")
    parser.add_argument(
        "--lang", choices=list(LANGUAGES), default=DEFAULT_LANGUAGE,
        help="language of the column headers and the console text")
    parser.add_argument(
        "--dialect", choices=sorted(DIALECTS), default=None,
        help="excel_de (semicolon, decimal comma, BOM) or standard "
             "(comma, decimal point); defaults to config/settings.json")
    parser.add_argument(
        "--out", default=None,
        help="path of the measurement file; the blink and metadata files are "
             "named after it. Defaults to data/session_<timestamp>.csv")
    parser.add_argument(
        "--sample-every-n", type=int, default=None,
        help="write only every Nth frame; frames carrying a blink event are "
             "always written. Defaults to config/settings.json")
    parser.add_argument(
        "--seconds", type=float, default=None,
        help="stop after this many seconds of measured time; "
             "default is the whole source")
    parser.add_argument(
        "--calibrate", dest="calibrate", action="store_true", default=True,
        help="measure this person's open and closed EAR first (default)")
    parser.add_argument(
        "--no-calibrate", dest="calibrate", action="store_false",
        help="skip calibration and run on the literature defaults")
    return parser.parse_args(argv)


def preview(path: Path, encoding: str, lines: int = PREVIEW_LINES) -> list[str]:
    """The first `lines` lines of the written file, as text.

    Read back from disk rather than remembered: the point of showing them is
    that they are what actually landed, including whatever the encoding and the
    line terminator did to them.
    """
    with path.open("r", encoding=encoding, newline="") as handle:
        out: list[str] = []
        for _ in range(lines):
            line = handle.readline()
            if not line:
                break
            out.append(line.rstrip("\r\n"))
    return out


def summary_lines(
    t: Translator,
    metrics: Metrics | None,
    thresholds: Thresholds,
    durations_ms: list[float],
) -> list[str]:
    """What the run measured, in the same words `step5_perclos.py` uses.

    `durations_ms` holds the blinks only; averaging a three-second closure into
    it would move the mean by a second.
    """
    if metrics is None:
        return []
    perclos = metrics.perclos
    percent = "—" if perclos.percent is None else f"{perclos.percent:.1f} %"
    mean_ms = sum(durations_ms) / len(durations_ms) if durations_ms else 0.0
    return [
        t("blink.summary",
          blinks=metrics.blink_count,
          closures=metrics.long_closure_count,
          mean_ms=f"{mean_ms:.0f}",
          bpm=f"{metrics.blinks_per_minute:.1f}"),
        f"{t('perclos.label')}: {percent}"
        f" ({t('perclos.window')}: {perclos.window_s:.0f} s,"
        f" {t('perclos.valid_frames')}: {perclos.valid_frames}"
        f" / {perclos.total_frames})",
        f"{t('hud.threshold')}: {thresholds.t_close:.3f} / {thresholds.t_open:.3f}"
        + ("" if thresholds.calibrated else " *"),
    ]


def run(t: Translator, settings: Settings, args: argparse.Namespace) -> int:
    spec = args.source if args.source is not None else str(settings.camera.index)
    if spec.isdigit():
        print(t("camera.opening"), flush=True)

    source = open_source(spec, settings.camera)
    if isinstance(source, CameraSource):
        print(t("camera.opened", index=source.index, backend=source.backend_used,
                width=source.width, height=source.height))

    base = Path(args.out) if args.out else DATA_DIR / session_filename()
    dialect = dialect_for(args.dialect if args.dialect else settings.csv.dialect)
    clock = frame_clock(source)

    pipeline = BlinkPipeline(settings)
    if args.calibrate:
        pipeline.start_calibration()
        print(t("calibration.instruction"))

    recorder = SessionRecorder(
        base, t, settings, dialect, sample_every_n=args.sample_every_n)
    recorder.describe_source(
        source=getattr(source, "name", None),
        backend=getattr(source, "backend_used", None),
        resolution=(int(source.width), int(source.height)))

    metrics: Metrics | None = None
    started: float | None = None
    durations_ms: list[float] = []
    try:
        with source, pipeline, recorder:
            while True:
                raw = source.read()
                if raw is None:
                    print(t("camera.source_ended"))
                    break
                frame = stamp(raw, clock)
                was_calibrating = pipeline.calibrating
                metrics = pipeline.process(frame)
                recorder.set_thresholds(pipeline.thresholds)
                recorder.write(metrics)

                if was_calibrating and not metrics.calibrating:
                    thresholds = pipeline.thresholds
                    if thresholds.calibrated:
                        print(t("calibration.done",
                                open=f"{thresholds.ear_open:.3f}",
                                closed=f"{thresholds.ear_closed:.3f}"))
                    else:
                        print(t(metrics.status_key or "calibration.skipped",
                                **metrics.status_params), file=sys.stderr)

                event = metrics.blink_event
                if event is not None and event.is_blink:
                    durations_ms.append(event.duration_ms)
                if started is None:
                    started = metrics.timestamp
                if (args.seconds is not None
                        and metrics.timestamp - started >= args.seconds):
                    break
                if recorder.total_frames % PROGRESS_EVERY == 0:
                    print(t("csv.recording", rows=recorder.row_count), flush=True)
    except KeyboardInterrupt:
        # Ctrl-C is a normal way to end a live run. The `with` above has
        # already closed the files, so the session is complete and readable.
        print("", file=sys.stderr)

    measurements, blinks, meta = recorder.paths
    print()
    print(f"{t('csv.file_metrics')}: {measurements}")
    print(f"{t('csv.file_blinks')}: {blinks} ({recorder.blink_row_count})")
    print(f"{t('csv.file_meta')}: {meta}")
    print(t("csv.exported", path=str(measurements), rows=recorder.row_count))
    print()
    print(f"{t('csv.preview')}:")
    for line in preview(measurements, dialect.encoding):
        print(f"  {line}")
    print()
    for line in summary_lines(t, metrics, pipeline.thresholds, durations_ms):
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
