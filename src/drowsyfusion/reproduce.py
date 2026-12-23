"""One command from the recordings to the thesis PDF.

Order: extract (cached) -> every experiment config -> thesis assets -> text
check -> PDF. The experiments run in separate processes at the same time,
except the robustness run and the checks, which read the systems chosen by the
comparison.
"""
from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from drowsyfusion.datasets import REPO_ROOT

EXPERIMENTS = ("02_feature_analysis", "04_subsets", "04_weights", "04_windows", "04_sensitivity", "05_compare_fusers")
AFTERWARDS = ("05_robustness", "05_checks")

Report = Callable[[str, float], None]


class StepFailed(RuntimeError):
    """A step of the reproduction failed; the message says which and why."""


def _command(*args: str) -> str:
    done = subprocess.run([sys.executable, "-m", "drowsyfusion", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if done.returncode != 0:
        raise StepFailed(f"`python -m drowsyfusion {' '.join(args)}` failed:\n{(done.stdout + done.stderr).strip()[-3000:]}")
    return done.stdout


def config_path(name: str) -> Path:
    return REPO_ROOT / "experiments" / f"{name}.json"


def reproduce(report: Report, *, jobs: int = 4, pdf: bool = True) -> Path | None:
    """Run everything; returns the PDF, or None if it was not built because
    `pdf` is False or no LaTeX is installed."""
    from drowsyfusion import thesis

    def timed(name: str, work: Callable[[], object]) -> object:
        start = time.perf_counter()
        result = work()
        report(name, time.perf_counter() - start)
        return result

    timed("extract", lambda: _command("extract"))
    run_config = lambda n: timed(n, lambda: _command("run", str(config_path(n))))  # noqa: E731
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        list(pool.map(run_config, EXPERIMENTS))
        list(pool.map(run_config, AFTERWARDS))
    values = timed("thesis assets", thesis.write_assets)
    problems = thesis.check_text(known=values)  # type: ignore[arg-type]
    if problems:
        raise StepFailed("the thesis text has problems:\n" + "\n".join(problems))
    if not pdf or thesis.find_latexmk() is None:
        return None
    return timed("thesis PDF", thesis.build_pdf)  # type: ignore[return-value]
