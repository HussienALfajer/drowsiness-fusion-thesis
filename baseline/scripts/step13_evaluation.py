"""Aufgabe 13: evaluate annotated sequences; missing recordings are explicit."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from blinkdetect.config import REPO_ROOT, Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.errors import LocalizedError
from blinkdetect.evaluation import (
    find_clips, load_truth, markdown_summary, render_summary_png,
    run_event_evaluation, write_evaluation_csv,
)
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, Translator
from blinkdetect.recorder import DIALECTS, dialect_for

SEQUENCES = ("A", "B", "C", "D", "E")


def main(argv: list[str] | None = None) -> int:
    enable_utf8_output()
    parser = argparse.ArgumentParser(description="Aufgabe 13: event evaluation.")
    parser.add_argument("--dir", type=Path, default=REPO_ROOT / "recordings")
    parser.add_argument("--lang", choices=LANGUAGES, default=DEFAULT_LANGUAGE)
    parser.add_argument("--dialect", choices=DIALECTS, default="excel_de")
    args = parser.parse_args(argv)
    t = Translator(args.lang)
    try:
        clips = []
        present = set()
        for clip in find_clips(args.dir):
            if not clip.stem.startswith("seq_"):
                continue
            truth = load_truth(clip)
            if truth is not None and truth.version == 2:
                clips.append(clip)
                present.add(truth.sequence)
        print(t("eventeval.title"))
        rows = run_event_evaluation(clips, Settings.load())
        if not clips:
            print(t("eventeval.empty"))
        dialect = dialect_for(args.dialect)
        csv = write_evaluation_csv(rows, REPO_ROOT / "data/evaluation.csv", t, dialect)
        png = render_summary_png(rows, REPO_ROOT / "data/evaluation.png", t)
        print(markdown_summary(rows, t, dialect))
        print(t("eventeval.latency_note"))
        print(t("eventeval.written", csv=csv, png=png))
        print(t("eventeval.missing", sequences=", ".join(s for s in SEQUENCES if s not in present) or "—"))
        return 0
    except LocalizedError as exc:
        print(exc.localize(t), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
