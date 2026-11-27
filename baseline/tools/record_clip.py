"""Records the reference clips every later task package is tested against.

Developer tool — English output only, outside the i18n layer (see the language
policy in CLAUDE.md). It is not part of the deliverable; it produces the input
the deliverable is verified with.

    .venv/Scripts/python.exe tools/record_clip.py reference_normal --seconds 45

The one thing that makes this more than three lines of OpenCV: the frame rate
written into the container is **measured**, not assumed. `CAP_PROP_FPS` reports
0 on this camera, and a clip written at a wrong nominal rate replays at the
wrong speed — which would silently corrupt every duration-based test built on
it later (blink length, PERCLOS windows). The achieved rate is measured again
during the recording and reported, so a mismatch is visible instead of quiet.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from blinkdetect.camera import CameraSource
from blinkdetect.config import CameraSettings, Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.errors import LocalizedError
from blinkdetect.i18n import Translator
from blinkdetect.overlay import draw_text_block

RECORDINGS = Path(__file__).resolve().parents[1] / "recordings"
WARMUP_FRAMES = 30
"""Discarded before measuring: auto-exposure and auto-gain are still ramping,
and those first frames arrive at an irregular rate."""

MEASURE_SECONDS = 2.0
FALLBACK_FPS = 30.0
WINDOW = "record_clip"
ESCAPE = 27


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="record_clip.py",
        description="Record a reference clip into recordings/.")
    parser.add_argument("name", help="file name without extension")
    parser.add_argument("--seconds", type=float, default=45.0,
                        help="recording length in seconds (default: 45)")
    parser.add_argument("--index", type=int, default=0,
                        help="camera index (default: 0)")
    parser.add_argument("--countdown", type=int, default=5,
                        help="seconds of preview before recording starts")
    return parser.parse_args(argv)


def show(source: CameraSource, lines: list[str]) -> int:
    """Displays one frame with an overlay; returns the pressed key."""
    frame = source.read()
    if frame is not None:
        cv2.imshow(WINDOW, draw_text_block(frame.image, lines))
    return cv2.waitKey(1) & 0xFF


def measure_fps(source: CameraSource) -> float:
    """Frames per second actually delivered, over `MEASURE_SECONDS`."""
    for _ in range(WARMUP_FRAMES):
        source.read()

    frames = 0
    start = time.perf_counter()
    while (elapsed := time.perf_counter() - start) < MEASURE_SECONDS:
        if source.read() is not None:
            frames += 1
    return frames / elapsed if elapsed > 0 and frames else FALLBACK_FPS


def countdown(source: CameraSource, seconds: int) -> bool:
    """Live preview so the person can frame themselves. False = aborted."""
    start = time.perf_counter()
    while (remaining := seconds - (time.perf_counter() - start)) > 0:
        print(f"  starting in {remaining:4.1f} s ", end="\r", flush=True)
        key = show(source, [f"recording starts in {remaining:.0f} s",
                            "sit at normal distance, blink naturally",
                            "q = abort"])
        if key in (ord("q"), ESCAPE):
            print()
            return False
    print("  starting in  0.0 s ")
    return True


def record(source: CameraSource, target: Path, fps: float,
           seconds: float) -> tuple[int, float]:
    """Writes frames until `seconds` have passed. Returns (frames, elapsed)."""
    writer = cv2.VideoWriter(
        str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps,
        (source.width, source.height))
    if not writer.isOpened():
        raise RuntimeError(f"could not open a writer for {target}")

    frames = 0
    start = time.perf_counter()
    try:
        while (elapsed := time.perf_counter() - start) < seconds:
            frame = source.read()
            if frame is None:
                break
            writer.write(frame.image)
            frames += 1
            cv2.imshow(WINDOW, draw_text_block(
                frame.image,
                [f"REC  {elapsed:5.1f} / {seconds:.0f} s",
                 f"frames: {frames}", "q = stop early"],
                color=(255, 255, 255), background=(0, 0, 160)))
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ESCAPE):
                break
            if frames % 30 == 0:
                print(f"  {elapsed:5.1f} / {seconds:.0f} s, "
                      f"{frames} frames ", end="\r", flush=True)
    finally:
        writer.release()
    return frames, time.perf_counter() - start


def main(argv: list[str] | None = None) -> int:
    enable_utf8_output()
    args = parse_args(argv)
    RECORDINGS.mkdir(parents=True, exist_ok=True)
    target = RECORDINGS / f"{args.name}.mp4"

    defaults = Settings.load().camera
    settings = CameraSettings(index=args.index, width=defaults.width,
                              height=defaults.height, backends=defaults.backends)

    print(f"Opening camera {args.index} (MSMF needs about 3.5 s) ...")
    try:
        source = CameraSource.open(settings)
    except LocalizedError as exc:
        # English on purpose: this is a developer tool, not a deliverable.
        print(f"ERROR: {exc.localize(Translator('en'))}", file=sys.stderr)
        return 1

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        with source:
            print(f"  {source.backend_used} {source.width}x{source.height}")
            print(f"Measuring the real frame rate over {MEASURE_SECONDS:.0f} s ...")
            fps = measure_fps(source)
            print(f"  measured: {fps:.2f} FPS")

            if not countdown(source, args.countdown):
                print("Aborted, nothing written.")
                return 1

            frames, elapsed = record(source, target, fps, args.seconds)
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    if not frames:
        print("ERROR: no frames were recorded.", file=sys.stderr)
        target.unlink(missing_ok=True)
        return 1

    achieved = frames / elapsed if elapsed > 0 else 0.0
    print(f"\nWrote  : {target}")
    print(f"Frames : {frames}")
    print(f"Length : {elapsed:.1f} s wall clock, "
          f"{frames / fps:.1f} s at the written rate")
    print(f"Rate   : {fps:.2f} FPS written, {achieved:.2f} FPS achieved")
    if fps > 0 and abs(achieved - fps) / fps > 0.05:
        # Above 5 % the clip replays noticeably faster or slower than reality,
        # which would bias every duration measured from it.
        print("WARNING: written and achieved rate differ by more than 5 %. "
              "Re-record with the preview closed, or expect timings from this "
              "clip to be off by that factor.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
