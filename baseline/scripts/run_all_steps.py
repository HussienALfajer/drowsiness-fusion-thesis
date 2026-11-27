"""Runs every demo script of the deliverable against one recording.

    .venv/Scripts/python.exe scripts/run_all_steps.py
    .venv/Scripts/python.exe scripts/run_all_steps.py --lang en
    .venv/Scripts/python.exe scripts/run_all_steps.py --skip-gui
    .venv/Scripts/python.exe scripts/run_all_steps.py --clip recordings/dim.mp4

The fourteen step demos were built incrementally, each verified on its own. This is
the pass that exercises all of them together, so a change to shared code — the
frame clock, the overlay, `Settings` — cannot break an earlier step unnoticed.

Every step runs in its **own process**. That is not tidiness: `step0_check.py`
builds a MediaPipe graph, five scripts open an OpenCV window and the sixth
opens a Tk one, and on this machine a Tk interpreter created after `import cv2`
in the same process is unreliable (measured in `tests/test_app_smoke.py`).
Separate processes also mean that one crashing step cannot take the sweep with
it.

A step counts as passed when it exits `0` **and** its output contains the
sentences it is supposed to produce. Exit codes alone would accept a step that
opened the clip, found nothing and said so politely. The expectations are named
as `i18n` keys rather than as text, so the check follows `--lang` instead of
pinning one language.

Steps 1–6 open a window. They close themselves at the end of the clip, so no
key has to be pressed, but a window does appear — `--skip-gui` omits only the
Tk one, which is the single step that needs a display it cannot share.

Wiring only, like every `stepN` script: the table below is the whole design.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Sequence

from blinkdetect.config import REPO_ROOT, Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, MESSAGES, Lang, Translator

SCRIPTS: Final[Path] = REPO_ROOT / "scripts"
DEFAULT_CLIP: Final[Path] = REPO_ROOT / "recordings" / "reference_normal.mp4"

GUI_SECONDS: Final[float] = 240.0
"""Ceiling for `--drive-gui`, not a duration.

The driver stops the moment the window reports that its worker has ended, so
this only has to be larger than the slowest machine's honest run. It is not a
budget the window is expected to fit inside.

**Measured, because the previous value was not.** It stood at 60 s on the
assumption that a 45.5 s clip is processed in roughly real time. It is not:
inference is in the loop, and how long the clip takes depends on what else the
machine is doing. Two runs of this sweep over `reference_normal.mp4`, same
code, same clip:

| machine state | step6_gui | step5_perclos |
|---|---|---|
| idle | 31 s | 64 s |
| busy | **83 s** | 109 s |

So the honest figure is a *band*, and 60 s sat inside it — which is why the
step passed for as long as it did and then failed without anything changing.
On the run that exceeded it, the window was not broken: given the time it
reported the documented 41 blinks and 16.4 % and shut its thread down cleanly.
The console steps span the same band and were never affected, because they run
under the 600 s subprocess timeout rather than this one.

240 s is about three times the slowest observed run and still well under
`Step.timeout_s`, so a window that really does hang is still caught here rather
than by the outer timeout. Raise it before lowering it: a ceiling that cuts off
a healthy step reports a defect that does not exist, which is more expensive
than waiting."""

PUMP_INTERVAL_S: Final[float] = 0.005
"""How long `--drive-gui` sleeps between two `update()` calls.

A third of the window's own 15 ms redraw period: short enough that the loop
never becomes the reason a frame is late, long enough that it is not a spin."""

TAIL_LINES: Final[int] = 12
"""Output lines shown for a failed step. Enough to carry a traceback's last
frame and the exception line, short enough that several failures stay
readable."""

_PLACEHOLDER: Final[re.Pattern[str]] = re.compile(r"\{\w+[^}]*\}")
_MIN_FRAGMENT: Final[int] = 4
"""Shortest literal piece of a message worth matching on. Below it a fragment
such as `" s"` or `"/"` would be found in any output at all."""


# ---------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Step:
    """One demo script, how to call it, and how to tell that it worked."""

    name: str
    expect: tuple[str, ...] = ()
    """`i18n` keys whose text must appear in the step's output."""
    forbid: tuple[str, ...] = ()
    """`i18n` keys whose text must **not** appear.

    Needed because some pairs of messages contain one another: `check.ready`
    is "BEREIT" and `check.not_ready` is "NICHT BEREIT", so expecting the first
    is satisfied by the second and the output check would prove nothing about
    `step0_check.py` beyond its exit code."""
    args: tuple[str, ...] = ()
    needs_clip: bool = True
    needs_out: bool = False
    """Gets `--out <temporary file>`, so a sweep never overwrites a deliverable
    that was produced under conditions it does not reproduce."""
    gui: bool = False
    timeout_s: float = 600.0

    @property
    def script(self) -> Path:
        return SCRIPTS / f"{self.name}.py"


STEPS: Final[tuple[Step, ...]] = (
    Step("step0_check", ("check.result", "check.ready"),
         forbid=("check.not_ready",), needs_clip=False),
    Step("step1_webcam", ("camera.source_ended",)),
    Step("step2_landmarks", ("camera.source_ended", "check.detection_rate")),
    Step("step3_ear", ("camera.source_ended", "calibration.done")),
    Step("step4_blinks", ("camera.source_ended", "blink.summary")),
    Step("step5_perclos",
         ("camera.source_ended", "blink.summary", "perclos.valid_frames")),
    Step("step6_gui",
         ("camera.source_ended", "blink.count", "sweep.threads_clean"),
         gui=True),
    Step("step7_export",
         ("camera.source_ended", "csv.exported"), needs_out=True),
    Step("step8_eval", ("eval.written", "eval.summary"),
         needs_clip=False, needs_out=True, timeout_s=2400.0),
    # The recordings predate the mouth phases, so on every one of them the
    # mouth calibration is refused and the fixed yawn threshold stays — which
    # step 9 has to *say*, not merely survive.
    Step("step9_calibration",
         ("calibration.result_title", "calibration.mouth_insufficient",
          "calibration.neutral_result")),
    Step("step10_robustness", ("robust.title", "robust.written", "robust.missing"),
         needs_clip=False, timeout_s=2400.0),
    Step("step11_features",
         ("camera.source_ended", "features.long_closures",
          "features.head_drops", "features.posture_title")),
    Step("step12_fatigue", ("camera.source_ended", "fatigue.maximum", "fatigue.components")),
    Step("step13_evaluation", ("eventeval.title", "eventeval.written", "eventeval.missing"),
         needs_clip=False, timeout_s=2400.0),
)


# ---------------------------------------------------------------------------
# checking a step's output
# ---------------------------------------------------------------------------

def fragments(key: str, language: Lang) -> list[str]:
    """The literal pieces of a message, with the placeholders removed.

    `"{blinks} Blinzler, {closures} lange Schließungen …"` cannot be matched as
    a prefix — it starts with a number. Splitting on the placeholders leaves
    the wording, which is what actually proves the sentence was printed rather
    than that the process merely exited quietly.
    """
    pieces = _PLACEHOLDER.split(MESSAGES[key][language])
    return [piece.strip() for piece in pieces
            if len(piece.strip()) >= _MIN_FRAGMENT]


def unmet_expectation(
    step: Step, output: str, language: Lang
) -> tuple[str, str] | None:
    """`(message key, the offending sentence)`, or `None` if all is well.

    A key with **no** usable fragment counts as unmet rather than as met. That
    is deliberate: a message too short to match on cannot verify anything, and
    a verification harness that quietly checks nothing is worse than one that
    fails. `tests/test_integration.py` catches such a key when the table is
    written; this catches it if the catalogue is shortened afterwards.
    """
    for key in step.expect:
        wanted = fragments(key, language)
        if not wanted or not all(piece in output for piece in wanted):
            return "sweep.failed_output", MESSAGES[key][language]
    for key in step.forbid:
        unwanted = fragments(key, language)
        if unwanted and all(piece in output for piece in unwanted):
            return "sweep.forbidden_output", MESSAGES[key][language]
    return None


# ---------------------------------------------------------------------------
# running one step
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Result:
    """What one step did. `problem` is the localized failure, or `None`."""

    step: Step
    seconds: float = 0.0
    output: str = ""
    problem: str | None = None
    skipped: bool = False

    @property
    def ok(self) -> bool:
        return self.problem is None and not self.skipped


def command(step: Step, clip: Path, language: Lang, out_dir: Path) -> list[str]:
    """The full argument vector for one step, `sys.executable` included."""
    if step.gui:
        # The window is driven by this same file in a child process, so the
        # driver and the table it belongs to cannot drift apart.
        return [sys.executable, str(Path(__file__).resolve()),
                "--drive-gui", "--clip", str(clip), "--lang", language]

    argv = [sys.executable, str(step.script), "--lang", language]
    if step.needs_clip:
        argv += ["--source", str(clip)]
    if step.needs_out:
        argv += ["--out", str(out_dir / f"{step.name}.csv")]
    return argv + list(step.args)


def run_step(
    step: Step, label: str, clip: Path, language: Lang, out_dir: Path,
    t: Translator,
) -> Result:
    """Runs one step to completion and judges it. Never raises."""
    started = time.perf_counter()
    argv = command(step, clip, language, out_dir)
    try:
        completed = subprocess.run(
            argv, cwd=str(REPO_ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=step.timeout_s,
            check=False)
    except subprocess.TimeoutExpired:
        return Result(step, time.perf_counter() - started, problem=t(
            "sweep.failed_timeout", name=label,
            seconds=f"{step.timeout_s:.0f}"))

    seconds = time.perf_counter() - started
    output = f"{completed.stdout}\n{completed.stderr}"
    if completed.returncode != 0:
        return Result(step, seconds, output, t(
            "sweep.failed_code", name=label, code=completed.returncode))

    unmet = unmet_expectation(step, output, language)
    if unmet is not None:
        key, sentence = unmet
        return Result(step, seconds, output,
                      t(key, name=label, expected=sentence))
    return Result(step, seconds, output)


# ---------------------------------------------------------------------------
# the Tk step, driven in a child process
# ---------------------------------------------------------------------------

def drive_gui(clip: Path, language: Lang, seconds: float = GUI_SECONDS) -> int:
    """Runs the real window against `clip` and closes it, with nobody watching.

    `mainloop()` is replaced by an `update()` loop for exactly one reason: it
    returns. Everything else is the window a supervisor gets — the same
    `BlinkApp`, the same `CaptureWorker`, the same pipeline — so this exercises
    Aufgabe 6 rather than a stand-in for it.
    """
    t = Translator(language)
    # Imported here: on a machine with no display the sweep still has to be
    # able to report the other eight steps.
    from blinkdetect.ui.app import BlinkApp

    app = BlinkApp(Settings.load(), source_spec=str(clip), language=language)
    deadline = time.perf_counter() + seconds
    before = {thread.ident for thread in threading.enumerate()}
    try:
        app.start_measuring()
        # Pressed for the driver, because it is what makes the window
        # comparable with `step5_perclos.py`: both then spend the first ten
        # seconds of the clip calibrating and judge the rest by this
        # recording's own thresholds. Without it the window would run on the
        # literature fallback and report a different, equally correct number.
        app.start_calibration()
        while app.measuring and time.perf_counter() < deadline:
            app.update()
            # The window schedules its own redraw; spinning on `update()`
            # would only saturate a core and take the GIL away from
            # `blinkdetect-capture` — the thread whose timing this step exists
            # to reproduce.
            time.sleep(PUMP_INTERVAL_S)
        ended = not app.measuring
        metrics = app.last_metrics
    finally:
        app.on_close()

    if not ended:
        print(t("sweep.failed_timeout", name="step6_gui",
                seconds=f"{seconds:.0f}"), file=sys.stderr)
        return 1

    # The same sentence the console steps print at the end of a clip, plus the
    # two numbers the window exists to show — a window that ran for 45 s and
    # counted nothing would otherwise pass on its exit code.
    print(t("camera.source_ended"))
    if metrics is not None:
        percent = metrics.perclos.percent
        print(f"{t('blink.count')}: {metrics.blink_count}")
        print(f"{t('perclos.label')}: "
              f"{t('perclos.unavailable') if percent is None else f'{percent:.1f} %'}")

    # A closed window that leaves its capture thread running holds the camera
    # and keeps the process alive. `tests/test_integration.py` proves the
    # mechanism on a `CaptureWorker`; this is the same property observed on
    # the real window, which is the only place it can actually be observed.
    leftover = sorted(thread.name for thread in threading.enumerate()
                      if thread.ident not in before and thread.is_alive())
    if leftover:
        print(t("sweep.threads_left", names=", ".join(leftover)),
              file=sys.stderr)
        return 1
    print(t("sweep.threads_clean"))
    return 0


# ---------------------------------------------------------------------------
# the sweep
# ---------------------------------------------------------------------------

def report(result: Result, label: str, t: Translator) -> None:
    """One step's verdict, in the `[OK  ]`/`[FEHL]` shape `step0_check` uses."""
    if result.skipped:
        print(f"  [{t('status.hint'):<4}] {t('sweep.skipped', name=label)}")
        return
    if result.ok:
        print(f"  [{t('status.ok'):<4}] "
              f"{t('sweep.passed', name=label, seconds=f'{result.seconds:.1f}')}")
        return

    print(f"  [{t('status.failed'):<4}] {result.problem}")
    tail = [line for line in result.output.splitlines() if line.strip()]
    if tail:
        print(f"    {t('sweep.tail')}")
        for line in tail[-TAIL_LINES:]:
            print(f"      {line}")


def sweep(
    t: Translator, clip: Path, language: Lang, skip_gui: bool
) -> list[Result]:
    results: list[Result] = []
    with tempfile.TemporaryDirectory(prefix="blinkdetect-sweep-") as raw:
        out_dir = Path(raw)
        for index, step in enumerate(STEPS, start=1):
            label = t("sweep.step", index=index, total=len(STEPS),
                      name=step.name)
            if step.gui and skip_gui:
                result = Result(step, skipped=True)
            else:
                result = run_step(step, label, clip, language, out_dir, t)
            report(result, label, t)
            results.append(result)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_all_steps.py",
        description="Runs every stepN demo against one recording and checks "
                    "that each still produces the output it is meant to.")
    parser.add_argument(
        "--clip", default=str(DEFAULT_CLIP),
        help="recording every step is run against "
             "(default: recordings/reference_normal.mp4)")
    parser.add_argument(
        "--lang", choices=list(LANGUAGES), default=DEFAULT_LANGUAGE,
        help="language of both the sweep's output and the steps' output")
    parser.add_argument(
        "--skip-gui", action="store_true",
        help="omit step6; it needs a display the other steps can do without")
    parser.add_argument(
        "--drive-gui", action="store_true",
        help=argparse.SUPPRESS)  # internal: the child process for step6
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    enable_utf8_output()
    args = parse_args(argv)
    language: Lang = args.lang
    t = Translator(language)
    clip = Path(args.clip)

    if args.drive_gui:
        return drive_gui(clip, language)

    print("=" * 62)
    print(t("sweep.title"))
    print("=" * 62)
    print(t("sweep.clip", path=str(clip)))
    if not args.skip_gui:
        print(t("sweep.gui_note", seconds=f"{GUI_SECONDS:.0f}"))
    print()

    started = time.perf_counter()
    results = sweep(t, clip, language, args.skip_gui)
    seconds = time.perf_counter() - started

    failed = [result for result in results
              if not result.ok and not result.skipped]
    print()
    print("=" * 62)
    if failed:
        print(t("sweep.summary_failed", failed=len(failed), total=len(results)))
    else:
        print(t("sweep.summary_ok", total=len(results), seconds=f"{seconds:.0f}"))
    print("=" * 62)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
