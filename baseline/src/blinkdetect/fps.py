"""Measured frame rate — never the one the driver reports.

`CAP_PROP_FPS` returns `0` under DSHOW and a meaningless media-subtype enum
under MSMF on the target machine, so the only honest frame rate is the one we
observe ourselves. The frame rate is not cosmetic here: every temporal
threshold in the prototype is expressed in milliseconds precisely because the
frame rate drifts with the lighting, and the HUD has to tell the user when it
has dropped far enough to start losing short blinks.

    meter = FpsMeter()
    while frame := source.read():
        meter.tick(frame.timestamp)
        hud = f"{meter.fps:.1f} FPS"

The clock is injectable and the class calls `perf_counter()` in exactly one
place, which is what makes the behaviour testable without real time passing.
"""
from __future__ import annotations

from collections import deque
from time import perf_counter

DEFAULT_WINDOW = 30
"""Roughly one second at 30 FPS: long enough to be steady on screen, short
enough to react to a drop within a second."""


class FpsMeter:
    """Rolling frame rate over the last `window` timestamps.

    A mean over the interval *span* rather than over individual intervals: with
    `n` timestamps there are `n - 1` intervals, and dividing by the total span
    keeps a single long interval from dominating a reciprocal average.
    """

    def __init__(self, window: int = DEFAULT_WINDOW) -> None:
        if window < 2:
            raise ValueError(f"window must be at least 2, got {window}")
        self._window = window
        self._samples: deque[float] = deque(maxlen=window)

    @property
    def window(self) -> int:
        return self._window

    @property
    def samples(self) -> int:
        """How many timestamps are currently in the window."""
        return len(self._samples)

    def tick(self, now: float | None = None) -> None:
        """Records one frame. `now` is seconds from any monotonic clock."""
        self._samples.append(perf_counter() if now is None else now)

    @property
    def fps(self) -> float:
        """Frames per second, or `0.0` before two frames have been seen.

        Zero is also returned when the span is not positive, which happens only
        with duplicated timestamps from a coarse clock — reporting `0.0` there
        is preferable to dividing by zero or inventing an infinite rate.
        """
        span = self._span()
        if span <= 0.0:
            return 0.0
        return (len(self._samples) - 1) / span

    @property
    def frame_interval_ms(self) -> float:
        """Mean time between frames in milliseconds, `0.0` before two frames."""
        span = self._span()
        if span <= 0.0:
            return 0.0
        return span / (len(self._samples) - 1) * 1000.0

    def reset(self) -> None:
        """Drops all samples — call it after re-opening a source, so the old
        rate does not bleed into the new one."""
        self._samples.clear()

    def _span(self) -> float:
        if len(self._samples) < 2:
            return 0.0
        return self._samples[-1] - self._samples[0]
