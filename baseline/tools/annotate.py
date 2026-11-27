"""Manual ground-truth marking: one keystroke per blink a human sees.

Developer tool — English output only, outside the i18n layer (see the language
policy in CLAUDE.md). It produces the reference the deliverable is measured
against, and is not part of the deliverable itself.

    .venv/Scripts/python.exe tools/annotate.py recordings/normal.mp4 --speed 0.5

    SPACE       mark a blink at the frame on screen
    p           pause and resume
    left/right  step one frame (a / d do the same)
    BACKSPACE   remove the last mark
    r           restart the clip from the beginning
    q or ESC    save and quit

The result is `recordings/<clip>.truth.json`, holding **video-relative** blink
times (`frame_index / fps`) — never wall-clock times. That is the one decision
in this file that cannot be changed later: this machine decodes a clip about
three times faster than it was recorded, so a wall-clock annotation would sit
somewhere else on every replay and at every playback speed, and the whole
evaluation would be comparing two different timelines. `blinkdetect.evaluation`
reads the same convention back.

Two smaller decisions worth stating:

**Annotate in slow motion.** A person marks a blink 200-300 ms after seeing it,
and that reaction time is why `evaluation.DEFAULT_TOLERANCE_S` is 300 ms. At
`--speed 0.5` the same physical lag covers half as much video time, so the
marks land closer to the eye actually closing and the tolerance is spent on the
detector rather than on the annotator.

**Re-running loads what is already there.** An annotation pass over a 50 s clip
is fifteen minutes of somebody's attention. Opening the file again to fix two
marks must not silently discard the other fifty, so existing marks are read,
shown and re-saved.

Reads the clip with `cv2.VideoCapture` directly rather than through
`camera.VideoFileSource`: that class is a *stream*, exactly like a camera, and
stepping one frame backwards is the one thing a stream cannot do. Frame-exact
stepping is what makes an annotation defensible, so this tool needs the seek.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from blinkdetect.console import enable_utf8_output
from blinkdetect.evaluation import (
    GroundTruth,
    now_iso,
    read_truth,
    truth_path,
    write_truth,
)
from blinkdetect.overlay import draw_text_block

WINDOW = "annotate"
ESCAPE = 27
SPACE = 32
BACKSPACE = 8

ARROW_LEFT = (2424832, 65361, 81)
ARROW_RIGHT = (2555904, 65363, 83)
"""Windows, X11 and the codes some OpenCV builds report for the arrow keys.

`waitKeyEx` reports a platform-specific extended code for keys that carry no
character, and the value differs between builds. Accepting all three plus the
`a` / `d` aliases is cheaper than making the operator find out which one this
installation produces."""

FALLBACK_FPS = 30.0
RECENT_MARKS = 6
"""Marks shown on screen. Enough to see what was just pressed and to notice a
double press; the full list is in the file."""

DEFAULT_NOTE = "marked with tools/annotate.py"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="annotate.py",
        description="Mark blinks on a recorded clip and write "
                    "<clip>.truth.json next to it.")
    parser.add_argument("clip", help="path to the recording")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed; 0.5 is half speed (default: 1.0)")
    parser.add_argument("--note", default=None,
                        help="free-text note stored in the annotation file")
    parser.add_argument("--start", type=float, default=0.0,
                        help="start at this position in the clip, in seconds")
    return parser.parse_args(argv)


class Annotation:
    """The marks, kept sorted, with the two operations the keyboard offers.

    A list plus two methods rather than a bare list: "remove the last mark"
    means the most recently *pressed* one, which after a backwards step is not
    the last one in time order. Keeping the pressing order here is what makes
    BACKSPACE do what the operator expects.
    """

    def __init__(self, times: list[float] | None = None) -> None:
        self._order: list[float] = list(times or [])

    def add(self, moment: float) -> None:
        self._order.append(float(moment))

    def undo(self) -> float | None:
        """Removes and returns the most recently added mark."""
        return self._order.pop() if self._order else None

    @property
    def count(self) -> int:
        return len(self._order)

    @property
    def sorted(self) -> tuple[float, ...]:
        return tuple(sorted(self._order))

    @property
    def recent(self) -> list[float]:
        return self._order[-RECENT_MARKS:]


class IntervalAnnotation:
    """L/Y/H toggle intervals; unfinished marks must never be silently lost."""

    KEYS = {ord("l"): "long_closures", ord("y"): "yawns", ord("h"): "head_drops"}

    def __init__(self, truth: GroundTruth | None = None) -> None:
        self.intervals = {name: list(getattr(truth, name)) if truth else []
                          for name in self.KEYS.values()}
        self.open: dict[str, float] = {}
        self._order: list[str] = []

    def key(self, code: int, moment: float) -> bool:
        name = self.KEYS.get(code)
        if name is None:
            return False
        if name in self.open:
            start = self.open[name]
            if moment < start:
                raise ValueError("Interval end precedes start")
            self.intervals[name].append((start, moment))
            del self.open[name]
        else:
            self.open[name] = moment
        self._order.append(name)
        return True

    def undo(self) -> None:
        if not self._order:
            return
        name = self._order.pop()
        if name in self.open:
            del self.open[name]
        elif self.intervals[name]:
            self.open[name] = self.intervals[name].pop()[0]

    def finish(self) -> dict[str, tuple[tuple[float, float], ...]]:
        if self.open:
            raise ValueError("Unfinished intervals: " + ", ".join(self.open))
        return {name: tuple(sorted(pairs)) for name, pairs in self.intervals.items()}


def existing(path: Path) -> tuple[list[float], str]:
    """The marks already in `<clip>.truth.json`, and its note. Empty if none."""
    target = truth_path(path)
    if not target.exists():
        return [], ""
    truth = read_truth(target)
    return list(truth.blinks), truth.annotator_note


def hud(
    clip: str,
    frame_index: int,
    frames: int,
    fps: float,
    speed: float,
    paused: bool,
    marks: Annotation,
) -> list[str]:
    """What the operator needs on screen: where they are and what they marked."""
    moment = frame_index / fps if fps > 0 else 0.0
    recent = "  ".join(f"{value:.2f}" for value in marks.recent) or "-"
    return [
        f"{clip}  frame {frame_index} / {frames}   {moment:6.2f} s",
        f"speed {speed:.2f}x   {'PAUSED' if paused else 'playing'}",
        f"marks: {marks.count}",
        f"last: {recent}",
        "SPACE mark   BACKSPACE undo   p pause   left/right step",
        "r restart   q save and quit",
    ]


def draw(image: np.ndarray, lines: list[str], flash: bool) -> np.ndarray:
    """The frame with the overlay, and a green border on the frame just marked.

    The border is not decoration: at half speed a marked blink is still on
    screen for several frames, and without it an operator cannot tell whether
    the key registered — which is how a clip acquires double marks.
    """
    canvas = draw_text_block(image, lines, max_width=image.shape[1] - 24)
    if flash:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, canvas.shape[0] - 1),
                      (0, 220, 0), 4)
    return canvas


class Reader:
    """Random access over a clip that stays sequential while it can.

    Seeking an mp4 costs a jump back to the previous key frame and a re-decode
    of everything in between, which at 30 requests a second turns smooth
    playback into a slide show. So the capture's own position is tracked and a
    seek is issued only when the requested frame is not the next one — which is
    exactly when the operator stepped backwards.
    """

    def __init__(self, capture: cv2.VideoCapture) -> None:
        self._capture = capture
        self._next = 0

    def at(self, index: int) -> np.ndarray | None:
        """The frame at `index`, or `None` past the end of the clip."""
        wanted = max(0, int(index))
        if wanted != self._next:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, wanted)
            self._next = wanted
        read_ok, image = self._capture.read()
        if not read_ok or image is None:
            return None
        self._next = wanted + 1
        return image


def run(args: argparse.Namespace) -> int:
    clip = Path(args.clip)
    if not clip.exists():
        print(f"ERROR: no such file: {clip}", file=sys.stderr)
        return 1

    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        print(f"ERROR: could not open {clip}", file=sys.stderr)
        return 1

    fps = float(capture.get(cv2.CAP_PROP_FPS)) or FALLBACK_FPS
    frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    speed = max(0.05, float(args.speed))
    delay_ms = max(1, int(round(1000.0 / (fps * speed))))

    marks_before, note_before = existing(clip)
    marks = Annotation(marks_before)
    old_truth = read_truth(truth_path(clip)) if truth_path(clip).exists() else None
    intervals = IntervalAnnotation(old_truth)
    history: list[str] = []
    note = args.note if args.note is not None else (note_before or DEFAULT_NOTE)

    print(f"Clip   : {clip}")
    print(f"Frames : {frames} at {fps:.3f} FPS ({frames / fps:.1f} s)")
    print(f"Loaded : {marks.count} existing marks")
    print("SPACE = blink, L/Y/H = interval, BACKSPACE = undo, p = pause, arrows = step, q = save")

    index = max(0, int(round(args.start * fps)))
    paused = False
    flash = 0
    reader = Reader(capture)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            image = reader.at(index)
            if image is None:
                if intervals.open:
                    print("ERROR: unfinished interval at EOF: " + ", ".join(intervals.open), file=sys.stderr)
                    return 1
                # End of clip: hold on the last frame instead of closing, so a
                # blink in the final second can still be marked.
                paused = True
                index = max(0, min(index - 1, frames - 1))
                image = reader.at(index)
                if image is None:
                    break

            cv2.imshow(WINDOW, draw(
                image, hud(clip.name, index, frames, fps, speed, paused, marks) +
                ["L long closure / Y yawn / H head drop (start/end)",
                 "open: " + ", ".join(intervals.open),
                 "intervals: " + ", ".join(f"{name}={len(pairs)}" for name, pairs in intervals.intervals.items())],
                flash > 0))
            flash = max(0, flash - 1)

            key = cv2.waitKeyEx(0 if paused else delay_ms)
            code = key & 0xFF if key > 0 else -1

            if code in (ord("q"), ESCAPE):
                break
            if code == SPACE:
                marks.add(index / fps)
                history.append("blink")
                flash = 3
                print(f"  mark {marks.count:3d} at {index / fps:7.3f} s "
                      f"(frame {index})")
            elif code == BACKSPACE:
                kind = history.pop() if history else "blink"
                if kind == "interval":
                    intervals.undo()
                    continue
                removed = marks.undo()
                if removed is not None:
                    print(f"  removed mark at {removed:7.3f} s")
            elif code in (ord("l"), ord("L"), ord("y"), ord("Y"), ord("h"), ord("H")):
                try:
                    intervals.key(ord(chr(code).lower()), index / fps)
                    history.append("interval")
                except ValueError as exc:
                    print("ERROR: " + str(exc), file=sys.stderr)
            elif code == ord("p"):
                paused = not paused
            elif code == ord("r"):
                index, paused = 0, False
                continue
            elif key in ARROW_LEFT or code == ord("a"):
                paused = True
                index = max(0, index - 1)
                continue
            elif key in ARROW_RIGHT or code == ord("d"):
                paused = True
                index = min(index + 1, max(0, frames - 1))
                continue

            if not paused:
                index += 1
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    try:
        completed = intervals.finish()
    except ValueError as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 1
    truth = GroundTruth(
        clip=clip.name,
        fps=fps,
        frame_count=frames,
        blinks=marks.sorted,
        annotated_at=now_iso(),
        annotator_note=note,
        version=2,
        sequence=old_truth.sequence if old_truth else (clip.stem.split("_")[1] if clip.stem.startswith("seq_") else ""),
        person=old_truth.person if old_truth else "P1",
        **completed,
    )
    written = write_truth(truth, truth_path(clip))
    print(f"\nWrote  : {written}")
    print(f"Marks  : {marks.count}")
    if marks.count:
        span = marks.sorted[-1] - marks.sorted[0]
        rate = 60.0 * marks.count / span if span > 0 else 0.0
        print(f"Rate   : {rate:.1f} blinks per minute over {span:.1f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    enable_utf8_output()
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
