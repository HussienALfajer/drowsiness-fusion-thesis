"""Aufgabe 8 — Test durchführen und auswerten.

Runs the prototype over every annotated recording, compares the blinks it finds
with the blinks a human marked, and writes the results table —
`data/testprotokoll.csv` unless `--out` says otherwise. Like every session
export it is generated output, not source: rerunning this script reproduces it
from the recordings and their committed `*.truth.json` annotations.

    .venv/Scripts/python.exe scripts/step8_eval.py
    .venv/Scripts/python.exe scripts/step8_eval.py --lang en --tolerance 0.2
    .venv/Scripts/python.exe scripts/step8_eval.py --clip recordings/reference_normal.mp4

Before this can say anything, two things have to exist for each condition: a
recording (`tools/record_clip.py`) and a ground-truth annotation of it
(`tools/annotate.py`). Clips without an annotation are skipped and named at the
end, because a row whose count nobody checked is not a measurement.

Wiring only, like every other `stepN` script. The matching, the metrics and the
table all live in `blinkdetect.evaluation`; the developer-facing variant of the
same run is `tools/run_matrix.py`, and both produce the identical numbers
because both call the same function.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from blinkdetect.config import REPO_ROOT, Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.errors import LocalizedError
from blinkdetect.evaluation import (
    DEFAULT_TOLERANCE_S,
    ClipEvaluation,
    MatrixSummary,
    evaluate_clip,
    find_clips,
    markdown_table,
    write_matrix_csv,
)
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, Translator
from blinkdetect.recorder import DIALECTS, dialect_for

RECORDINGS = REPO_ROOT / "recordings"
DEFAULT_OUT = REPO_ROOT / "data" / "testprotokoll.csv"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="step8_eval.py",
        description="Aufgabe 8: evaluate the prototype against ground truth.",
    )
    parser.add_argument(
        "--clip", default=None,
        help="evaluate this single recording instead of the whole folder")
    parser.add_argument(
        "--recordings", default=str(RECORDINGS),
        help="folder holding the clips (default: recordings/)")
    parser.add_argument(
        "--out", default=str(DEFAULT_OUT),
        help="where the results table goes (default: data/testprotokoll.csv)")
    parser.add_argument(
        "--lang", choices=list(LANGUAGES), default=DEFAULT_LANGUAGE,
        help="language of the table and the console text")
    parser.add_argument(
        "--dialect", choices=sorted(DIALECTS), default=None,
        help="CSV dialect; defaults to config/settings.json")
    parser.add_argument(
        "--tolerance", type=float, default=DEFAULT_TOLERANCE_S,
        help="matching window in seconds (default: 0.3)")
    parser.add_argument(
        "--no-table", dest="table", action="store_false", default=True,
        help="evaluate and report, but do not write the results table")
    parser.add_argument(
        "--calibrate", dest="calibrate", action="store_true", default=True,
        help="measure the person's open and closed EAR first (default)")
    parser.add_argument(
        "--no-calibrate", dest="calibrate", action="store_false",
        help="skip calibration and run on the literature defaults")
    return parser.parse_args(argv)


def clips_to_evaluate(args: argparse.Namespace) -> list[Path]:
    """The recordings this run scores: one named clip, or every annotated one."""
    if args.clip is not None:
        return [Path(args.clip)]
    return find_clips(Path(args.recordings))


def result_line(t: Translator, evaluation: ClipEvaluation) -> str:
    """One sentence per condition, in the session language."""
    match = evaluation.match
    if match is None:
        return f"{evaluation.condition}: {t('eval.not_measured')}"
    return t("eval.clip_result",
             condition=evaluation.condition,
             f1=f"{match.f1:.3f}",
             tp=match.true_positives,
             fp=len(match.false_positives),
             fn=len(match.false_negatives))


def run(t: Translator, settings: Settings, args: argparse.Namespace) -> int:
    clips = clips_to_evaluate(args)
    if not clips:
        print(t("eval.no_clips", path=args.recordings), file=sys.stderr)
        return 1

    dialect = dialect_for(args.dialect if args.dialect else settings.csv.dialect)
    print(t("eval.title"))
    print(t("eval.tolerance", ms=f"{args.tolerance * 1000.0:.0f}"))
    print()

    evaluations: list[ClipEvaluation] = []
    for clip in clips:
        print(t("eval.clip_running", clip=clip.name), flush=True)
        evaluation = evaluate_clip(
            clip, settings, tolerance_s=args.tolerance, calibrate=args.calibrate)
        evaluations.append(evaluation)
        print(f"  {result_line(t, evaluation)}")

    print()
    if args.table:
        target = write_matrix_csv(Path(args.out), evaluations, t, dialect)
        print(t("eval.written", path=str(target), rows=len(evaluations)))
        print()
        print(markdown_table(evaluations, t, dialect=dialect))
        print()

    summary = MatrixSummary(tuple(evaluations))
    worst = summary.worst
    if summary.mean_f1 is None or worst is None or worst.match is None:
        # Every clip ran, but none of them had an annotation to be scored
        # against. Reporting a mean over nothing would be the one thing this
        # Aufgabe exists to avoid.
        print(t("eval.no_clips", path=args.recordings), file=sys.stderr)
        return 1

    print(t("eval.summary", clips=len(summary.scored),
            f1=f"{summary.mean_f1:.3f}"))
    print(t("eval.worst", condition=worst.condition,
            f1=f"{worst.match.f1:.3f}"))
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
