"""Aufgabe 10: one pipeline pass per clip and the robustness overview."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from blinkdetect.config import REPO_ROOT, Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.errors import LocalizedError
from blinkdetect.evaluation import PLANNED_CONDITIONS, find_clips, run_robustness, write_robustness_csv
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, Translator
from blinkdetect.recorder import DIALECTS, dialect_for


def main(argv: list[str] | None = None) -> int:
    enable_utf8_output()
    parser = argparse.ArgumentParser(description="Aufgabe 10: robustness.")
    parser.add_argument("--dir", type=Path, default=REPO_ROOT / "recordings")
    parser.add_argument("--lang", choices=LANGUAGES, default=DEFAULT_LANGUAGE)
    parser.add_argument("--dialect", choices=DIALECTS, default=None)
    args = parser.parse_args(argv)
    t = Translator(args.lang)
    try:
        settings = Settings.load()
        dialect = dialect_for(args.dialect or settings.csv.dialect)
        print(t("robust.title"))
        rows = run_robustness(find_clips(args.dir), settings,
                              on_clip=lambda clip: print(t("robust.running", clip=clip.name), flush=True))
        target = write_robustness_csv(REPO_ROOT / "data/robustness.csv", rows, t, dialect)
        print("| " + " | ".join((t("eval.condition"), t("eval.f1"), t("robust.verdict"))) + " |")
        print("|---|---|---|")
        for row in rows:
            f1 = f"{row.events[0].f1:.3f}" if row.score_available else "—"
            print(f"| {row.condition} | {f1} | {t(row.verdict_key)} |")
        present = {row.condition for row in rows}
        print(t("robust.missing", conditions=", ".join(name for name in PLANNED_CONDITIONS if name not in present) or "—"))
        print(t("robust.written", path=target))
        return 0
    except LocalizedError as exc:
        print(exc.localize(t), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
