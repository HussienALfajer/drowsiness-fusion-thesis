"""Every annotated clip in one pass, and the protocol table that comes out.

Developer tool. Its own diagnostics are English, as the language policy in
CLAUDE.md requires. The **file** it produces is not a diagnostic — it is the
protocol table, `data/testprotokoll.csv` by default — so its column headers
follow `--lang` and default to German like every other user-facing export.
It is generated output: the recordings plus their committed `*.truth.json`
annotations reproduce it. This module formats none of that text itself:
`blinkdetect.evaluation` holds the columns and the caller hands in a
`Translator`, exactly as `recorder.py` works.

    .venv/Scripts/python.exe tools/run_matrix.py
    .venv/Scripts/python.exe tools/run_matrix.py --lang en --tolerance 0.2
    .venv/Scripts/python.exe tools/run_matrix.py --recordings recordings --out data/testprotokoll.csv

Only clips that have a `<clip>.truth.json` next to them are evaluated. That is
deliberate and it is what keeps the protocol honest: a condition nobody
annotated produces no row at all, rather than a row with a plausible-looking
count in it and no way to tell whether the count was right. Conditions that
were recorded but not annotated are listed at the end as a reminder, and the
document says which rows of the planned matrix are still missing.

The Markdown table is printed rather than written. The protocol is prose with a
table in the middle of it, and a table that is pasted once is easier to read
than a document that references a file the reader cannot see from the
paragraph above it.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from blinkdetect.config import REPO_ROOT, Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.errors import LocalizedError
from blinkdetect.evaluation import (
    DEFAULT_TOLERANCE_S,
    ClipEvaluation,
    PLANNED_CONDITIONS,
    find_clips,
    markdown_table,
    run_matrix,
    write_matrix_csv,
    run_robustness,
    write_robustness_csv,
)
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, Translator
from blinkdetect.recorder import DIALECTS, dialect_for

RECORDINGS = REPO_ROOT / "recordings"
DEFAULT_OUT = REPO_ROOT / "data" / "testprotokoll.csv"

WARN_F1 = 0.90
"""Below this on the baseline row, stop and investigate before writing prose.

The plan sets it: a poor F1 under normal light is a defect in the detector, not
something to explain away in the documentation."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_matrix.py",
        description="Evaluate every annotated clip and write the protocol table.")
    parser.add_argument("--recordings", default=str(RECORDINGS),
                        help="folder holding the clips (default: recordings/)")
    parser.add_argument("--out", default=str(DEFAULT_OUT),
                        help="where the results table goes "
                             "(default: data/testprotokoll.csv)")
    parser.add_argument("--lang", choices=list(LANGUAGES), default=DEFAULT_LANGUAGE,
                        help="language of the table's column headers "
                             "(the file is a deliverable; default: de)")
    parser.add_argument("--dialect", choices=sorted(DIALECTS), default=None,
                        help="CSV dialect; defaults to config/settings.json")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE_S,
                        help="matching window in seconds (default: 0.3)")
    parser.add_argument("--no-calibrate", dest="calibrate", action="store_false",
                        default=True,
                        help="score every clip on the literature defaults")
    parser.add_argument("--robustness", action="store_true",
                        help="write the extended phase-two robustness columns")
    return parser.parse_args(argv)


def missing_conditions(evaluations: list[ClipEvaluation]) -> list[str]:
    """Planned rows of the matrix that no annotated clip covers."""
    covered = {evaluation.condition for evaluation in evaluations}
    return [name for name in PLANNED_CONDITIONS if name not in covered]


def unannotated(directory: Path, evaluations: list[ClipEvaluation]) -> list[str]:
    """Clips that exist but carry no ground truth — recorded, not yet marked."""
    scored = {evaluation.clip.name for evaluation in evaluations}
    return [path.name for path in find_clips(directory, annotated_only=False)
            if path.name not in scored]


def line_for(evaluation: ClipEvaluation) -> str:
    """One console line per clip, in the order the numbers are read."""
    match = evaluation.match
    if match is None:
        return f"  {evaluation.condition:<14s} no ground truth"
    return (f"  {evaluation.condition:<14s} "
            f"F1 {match.f1:.3f}   "
            f"P {match.precision:.3f}   R {match.recall:.3f}   "
            f"TP/FP/FN {match.true_positives}/{len(match.false_positives)}"
            f"/{len(match.false_negatives)}   "
            f"{evaluation.fps:.1f} FPS")


def run(args: argparse.Namespace) -> int:
    directory = Path(args.recordings)
    clips = find_clips(directory)
    if not clips:
        print(f"No annotated clips in {directory}.", file=sys.stderr)
        print("Record with tools/record_clip.py, then mark with "
              "tools/annotate.py.", file=sys.stderr)
        return 1

    settings = Settings.load()
    t = Translator(args.lang)
    dialect = dialect_for(args.dialect if args.dialect else settings.csv.dialect)

    if args.robustness:
        rows = run_robustness(clips, settings, on_clip=lambda clip: print(clip.name, flush=True))
        target = write_robustness_csv(Path(args.out), rows, t, dialect)
        print(f"Wrote {target} ({len(rows)} rows)")
        return 0

    print(f"{len(clips)} annotated clip(s) in {directory}")
    started = time.perf_counter()
    summary = run_matrix(
        directory, settings, tolerance_s=args.tolerance,
        calibrate=args.calibrate,
        on_clip=lambda clip: print(f"  evaluating {clip.name} ...",
                                   end="\r", flush=True),
        on_result=lambda evaluation: print(f"{line_for(evaluation):<100s}"))
    evaluations = list(summary.evaluations)
    elapsed = time.perf_counter() - started

    target = write_matrix_csv(Path(args.out), evaluations, t, dialect)
    print()
    print(f"Wrote {target}  ({len(evaluations)} rows, "
          f"{dialect.name}, headers in {args.lang})")
    print()
    print(markdown_table(evaluations, t, dialect=dialect))
    print()

    gaps = missing_conditions(evaluations)
    if gaps:
        print(f"Not measured ({len(gaps)} of {len(PLANNED_CONDITIONS)} planned "
              f"conditions): {', '.join(gaps)}")
    pending = unannotated(directory, evaluations)
    if pending:
        print(f"Recorded but not annotated: {', '.join(pending)}")

    baseline = next((item for item in summary.scored
                     if item.condition == PLANNED_CONDITIONS[0]), None)
    if (baseline is not None and baseline.match is not None
            and baseline.match.f1 < WARN_F1):
        print(f"WARNING: the baseline row scores F1 {baseline.match.f1:.3f}, "
              f"below {WARN_F1:.2f}. Investigate the detector before writing "
              f"the protocol.", file=sys.stderr)
    print(f"Done in {elapsed:.1f} s.")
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
