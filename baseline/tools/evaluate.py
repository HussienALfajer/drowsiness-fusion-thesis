"""One clip against its ground truth: TP, FP, FN, precision, recall, F1.

Developer tool — English output only, outside the i18n layer (see the language
policy in CLAUDE.md). The deliverable's own entry point for Aufgabe 8 is
`scripts/step8_eval.py`, which prints the same numbers in the session language.

    .venv/Scripts/python.exe tools/evaluate.py recordings/normal.mp4
    .venv/Scripts/python.exe tools/evaluate.py recordings/normal.mp4 --tolerance 0.2
    .venv/Scripts/python.exe tools/evaluate.py recordings/normal.mp4 --json

The run is the real one: the same `BlinkPipeline` the window and the CSV export
use, over the same media-time clock, including the ten-second calibration. What
this file adds is the comparison and the arithmetic, and both live in
`blinkdetect.evaluation` so that `run_matrix.py`, `step8_eval.py` and the tests
score a clip exactly the same way.

Three things in the output deserve a second look before any number in it is
quoted:

* **the evaluated interval.** Counting starts when calibration ends, so a
  50 s clip is scored over about 40 s and the marks before that are not
  false negatives. The header says how long the scored interval was.
* **the unmatched lists.** `F1` compresses the whole run into one number;
  the times of the missed and the phantom blinks are what says *why*.
* **the frame rate.** It is the rate the clip was *recorded* at, because the
  timestamps are media time. Below ~15 FPS short blinks are lost for the
  physical reason in `CLAUDE.md`, *Measured facts*, and then a poor recall is a
  property of the recording rather than of the detector.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from blinkdetect.config import Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.errors import LocalizedError
from blinkdetect.evaluation import (
    DEFAULT_TOLERANCE_S,
    ClipEvaluation,
    evaluate_clip,
    truth_path,
)
from blinkdetect.i18n import Translator

PROGRESS_EVERY = 300
"""Frames between progress dots — about ten seconds of recorded time."""

DASH = "—"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="evaluate.py",
        description="Score one recorded clip against its .truth.json.")
    parser.add_argument("clip", help="path to the recording")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE_S,
                        help="matching window in seconds (default: 0.3)")
    parser.add_argument("--json", action="store_true",
                        help="print the result as JSON instead of a report")
    parser.add_argument("--no-calibrate", dest="calibrate", action="store_false",
                        default=True,
                        help="skip calibration and score the whole clip on the "
                             "literature defaults")
    return parser.parse_args(argv)


def number(value: float | None, digits: int = 3, suffix: str = "") -> str:
    """A measurement, or an em dash when there is none. Never a misleading 0."""
    if value is None:
        return DASH
    return f"{value:.{digits}f}{suffix}"


def times(values: tuple[float, ...], limit: int = 12) -> str:
    """A list of moments, truncated so a bad row does not fill the screen."""
    if not values:
        return DASH
    shown = ", ".join(f"{value:.2f}" for value in values[:limit])
    return shown if len(values) <= limit else f"{shown}, … (+{len(values) - limit})"


def report(evaluation: ClipEvaluation) -> list[str]:
    """The human-readable block: what was measured, then how well it scored."""
    lines = [
        "",
        f"Clip              : {evaluation.clip}",
        f"Condition         : {evaluation.condition}",
        f"Frames            : {evaluation.frames}"
        f"  ({evaluation.duration_s:.1f} s recorded)",
        f"Recorded rate     : {evaluation.fps:.2f} FPS",
        f"Face detection    : {evaluation.detection_rate * 100.0:.1f} %",
        f"EAR spread (open) : {number(evaluation.ear_open_std, 4)}",
        f"Thresholds        : {evaluation.thresholds.t_close:.3f}"
        f" / {evaluation.thresholds.t_open:.3f}"
        + ("" if evaluation.calibrated else "   (uncalibrated defaults)"),
        f"PERCLOS           : {number(evaluation.perclos_percent, 1, ' %')}"
        f"  (window {evaluation.perclos_window_s:.0f} s,"
        f" valid {evaluation.perclos_validity * 100.0:.0f} %)",
        f"Long closures     : {evaluation.long_closures}",
        f"Scored interval   : {evaluation.measured_from:.1f} s"
        f" … {evaluation.measured_from + evaluation.evaluated_s:.1f} s"
        f"  ({evaluation.evaluated_s:.1f} s)",
        f"Blinks detected   : {evaluation.detected_count}"
        f"  ({number(evaluation.blinks_per_minute, 1)} per minute)",
    ]

    match = evaluation.match
    if match is None:
        lines += [
            "",
            f"No ground truth: {truth_path(evaluation.clip)} does not exist.",
            "Run tools/annotate.py on this clip to produce it.",
        ]
        return lines

    lines += [
        f"Blinks annotated  : {match.truth_count}"
        f"  (tolerance +/-{match.tolerance_s * 1000.0:.0f} ms)",
        "",
        f"  TP / FP / FN    : {match.true_positives}"
        f" / {len(match.false_positives)} / {len(match.false_negatives)}",
        f"  Precision       : {match.precision:.3f}",
        f"  Recall          : {match.recall:.3f}",
        f"  F1              : {match.f1:.3f}",
        f"  Count error     : {match.count_error:+d}"
        f"  ({number(match.count_error_percent, 1, ' %')})",
        f"  Timing offset   : {number(match.mean_offset_ms, 0, ' ms')}"
        f" mean, {number(match.std_offset_ms, 0, ' ms')} SD",
        "",
        f"  Missed (FN)     : {times(match.false_negatives)}",
        f"  Phantom (FP)    : {times(match.false_positives)}",
    ]
    return lines


def as_dict(evaluation: ClipEvaluation) -> dict[str, object]:
    """The same result as JSON, for a caller that wants to post-process it."""
    match = evaluation.match
    data: dict[str, object] = {
        "clip": str(evaluation.clip),
        "condition": evaluation.condition,
        "frames": evaluation.frames,
        "duration_s": round(evaluation.duration_s, 3),
        "evaluated_s": round(evaluation.evaluated_s, 3),
        "measured_from_s": round(evaluation.measured_from, 3),
        "fps": round(evaluation.fps, 3),
        "detection_rate": round(evaluation.detection_rate, 4),
        "ear_open_std": (None if evaluation.ear_open_std is None
                         else round(evaluation.ear_open_std, 5)),
        "perclos_percent": (None if evaluation.perclos_percent is None
                            else round(evaluation.perclos_percent, 3)),
        "perclos_window_s": evaluation.perclos_window_s,
        "perclos_validity": round(evaluation.perclos_validity, 4),
        "long_closures": evaluation.long_closures,
        "calibrated": evaluation.calibrated,
        "ear_open": round(evaluation.thresholds.ear_open, 5),
        "ear_closed": round(evaluation.thresholds.ear_closed, 5),
        "t_close": round(evaluation.thresholds.t_close, 5),
        "t_open": round(evaluation.thresholds.t_open, 5),
        "detected": [round(value, 3) for value in evaluation.detections],
    }
    if match is None:
        data["ground_truth"] = None
        return data
    data["ground_truth"] = {
        "tolerance_s": match.tolerance_s,
        "truth_count": match.truth_count,
        "detected_count": match.detected_count,
        "true_positives": match.true_positives,
        "false_positives": len(match.false_positives),
        "false_negatives": len(match.false_negatives),
        "precision": round(match.precision, 5),
        "recall": round(match.recall, 5),
        "f1": round(match.f1, 5),
        "count_error": match.count_error,
        "count_error_percent": (None if match.count_error_percent is None
                                else round(match.count_error_percent, 3)),
        "mean_offset_ms": (None if match.mean_offset_ms is None
                           else round(match.mean_offset_ms, 2)),
        "std_offset_ms": (None if match.std_offset_ms is None
                          else round(match.std_offset_ms, 2)),
        "missed": [round(value, 3) for value in match.false_negatives],
        "phantom": [round(value, 3) for value in match.false_positives],
    }
    return data


def run(args: argparse.Namespace) -> int:
    clip = Path(args.clip)
    if not clip.exists():
        print(f"ERROR: no such file: {clip}", file=sys.stderr)
        return 1

    quiet = bool(args.json)
    if not quiet:
        print(f"Evaluating {clip.name} ...", flush=True)

    def progress(frames: int) -> None:
        if not quiet and frames % PROGRESS_EVERY == 0:
            print(f"  {frames} frames", end="\r", flush=True)

    started = time.perf_counter()
    evaluation = evaluate_clip(
        clip, Settings.load(), tolerance_s=args.tolerance,
        calibrate=args.calibrate, on_frame=progress)
    elapsed = time.perf_counter() - started

    if args.json:
        payload = as_dict(evaluation)
        payload["processing_s"] = round(elapsed, 3)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    for line in report(evaluation):
        print(line)
    print()
    print(f"Processed in {elapsed:.1f} s "
          f"({evaluation.frames / elapsed:.0f} frames/s decode + inference).")
    return 0


def main(argv: list[str] | None = None) -> int:
    enable_utf8_output()
    args = parse_args(argv)
    try:
        return run(args)
    except LocalizedError as exc:
        # English on purpose: this is a developer tool, not a deliverable.
        print(f"ERROR: {exc.localize(Translator('en'))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
