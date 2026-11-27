"""PERCLOS — the share of time the eyes were closed, not the share of frames.

PERCLOS (Wierwille et al. / NHTSA) is the percentage of a sliding window during
which the eyes are closed. Three decisions turn that one sentence into a number
that can be defended, and all three are visible in this module.

**Its own definition of "closed".** PERCLOS does not reuse the blink threshold.
The industry variant is **P80**: the eye counts as closed once the lid covers
80 % of the pupil, i.e. once the normalised openness has fallen to 0.20 or
below. The blink detector asks a different question — "has a closure begun?" —
and answers it with a hysteresis pair placed higher up the same scale:

    ear_closed  <  perclos_closed  <  t_close  <  t_open  <  ear_open

Sharing one threshold between the two would silently redefine one of them. The
ordering is asserted in `tests/test_calibration.py`, and the openness a frame
is judged on comes from `Thresholds.openness()`, so both definitions are
anchored to the same calibration.

**Time-weighted, never frame-counted.** Each sample carries the interval to the
sample that follows it. The frame rate on this machine moves between 12 and
30 FPS with the room light, so counting frames would weight a brightly lit
stretch nearly three times as heavily as a dim one and quietly report the
lighting rather than the eyelids. `tests/test_perclos.py` runs the identical
physical timeline sampled uniformly and sampled irregularly: the time-weighted
answer is the same 20.0 % in both cases, while a frame count over the irregular
data gives 2.4 %.

**Invalid frames leave the denominator.** A frame with no face, or with the
head turned too far for the eye geometry to be trusted, is passed in as
`closed=None`. It counts towards `total_frames` — so the user can see how much
of the window was blind — and towards neither `closed_seconds` nor
`valid_seconds`. Nothing is substituted for it. Once less than half the window
is valid the calculator refuses to report a number at all: a percentage
computed from a mostly blind window looks exactly as trustworthy as a real one,
which is what makes it dangerous.

    calculator = PerclosCalculator(settings.perclos)
    for timestamp, closed in stream:          # closed: True / False / None
        calculator.update(timestamp, closed)
    result = calculator.result(now)
    text = "-" if result.percent is None else f"{result.percent:.1f} %"

Like `blink.py`, this module never reads a clock. Every timestamp arrives as an
argument, which is what lets a test drive a sixty-second window in microseconds
and lets the same code run against a live camera, a recorded clip in media time
and a synthetic sequence.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

from blinkdetect.config import PerclosSettings

Sample = Tuple[float, Optional[bool]]
"""One frame: when it was taken, and whether the eye was closed in it.

`None` is not "unknown enough to guess" — it is the explicit statement that
this frame carries no measurement, and it is the only value that keeps a frame
out of the denominator."""


@dataclass(frozen=True)
class PerclosResult:
    """One evaluation of the window, with the evidence it rests on.

    The numbers behind the percentage travel with it deliberately. A PERCLOS
    figure on its own is unfalsifiable; `valid_frames` out of `total_frames`
    and `closed_seconds` out of `valid_seconds` let a reader see how much of
    the window was actually measured, which is what the reliability gate is
    about and what the CSV export has to record.
    """

    percent: float | None
    window_s: float
    valid_frames: int
    total_frames: int
    closed_seconds: float
    valid_seconds: float
    reliable: bool

    @property
    def validity(self) -> float:
        """Share of the window's frames that carried a measurement, 0.0 … 1.0.

        `0.0` for an empty window rather than a division by zero — an empty
        window is the normal state during the first frames of a session and
        while the calibration is still running.
        """
        if self.total_frames <= 0:
            return 0.0
        return self.valid_frames / self.total_frames


def empty_result(window_s: float) -> PerclosResult:
    """The result of a window that holds nothing worth reporting."""
    return PerclosResult(
        percent=None,
        window_s=float(window_s),
        valid_frames=0,
        total_frames=0,
        closed_seconds=0.0,
        valid_seconds=0.0,
        reliable=False,
    )


class PerclosCalculator:
    """A sliding window of `(timestamp, closed)` samples, weighted by time.

    Feed it one sample per frame and ask it for a result whenever something
    needs displaying. It owns no clock, no camera and no thresholds: whoever
    owns the frame loop decides what "closed" means for a frame and hands the
    verdict in.
    """

    def __init__(self, settings: PerclosSettings | None = None) -> None:
        self._settings = settings if settings is not None else PerclosSettings()
        self._window_s = float(self._settings.window_s)
        self._samples: Deque[Sample] = deque()

    # -- configuration -------------------------------------------------------

    @property
    def settings(self) -> PerclosSettings:
        return self._settings

    @property
    def window_s(self) -> float:
        """Length of the sliding window in seconds — 30 or 60 in the UI."""
        return self._window_s

    def set_window(self, seconds: float) -> None:
        """Changes the window and prunes immediately.

        Narrowing takes effect at once rather than at the next sample: the user
        pressed a button and expects the number to answer for the last thirty
        seconds, not to converge on that over the following thirty.
        """
        value = float(seconds)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"window must be a positive number, got {seconds!r}")
        self._window_s = value
        if self._samples:
            self._prune(self._samples[-1][0])

    # -- measurement ---------------------------------------------------------

    @property
    def sample_count(self) -> int:
        """Samples currently inside the window."""
        return len(self._samples)

    def update(self, timestamp: float, closed: bool | None) -> None:
        """Records one frame.

        `closed=None` marks an **invalid frame** — no face was found, or the
        head pose was outside the limits within which the eye geometry means
        anything. It is stored rather than dropped, because the share of the
        window that could not be measured is itself a reported number.

        A non-finite timestamp and a timestamp older than the newest sample are
        ignored: both would corrupt the interval weights, and neither can be
        recovered from by guessing.
        """
        moment = float(timestamp)
        if not math.isfinite(moment):
            return
        if self._samples and moment < self._samples[-1][0]:
            return
        self._samples.append((moment, None if closed is None else bool(closed)))
        self._prune(moment)

    def result(self, now: float) -> PerclosResult:
        """PERCLOS over the window ending at `now`.

        Prunes first, so a window that has gone quiet — the source ended, the
        GUI is idle — reports the last `window_s` seconds and not the last
        `window_s` seconds of *data*.
        """
        moment = float(now)
        if math.isfinite(moment):
            self._prune(moment)

        samples = list(self._samples)
        if len(samples) < 2:
            # One sample spans no time at all, so there is nothing to weight.
            # Reporting 0 % here would put a confident number on the screen
            # before the first two frames have been seen.
            return PerclosResult(
                percent=None,
                window_s=self._window_s,
                valid_frames=sum(1 for _, closed in samples if closed is not None),
                total_frames=len(samples),
                closed_seconds=0.0,
                valid_seconds=0.0,
                reliable=False,
            )

        closed_seconds = 0.0
        valid_seconds = 0.0
        valid_frames = 0
        last = len(samples) - 1
        for index, (moment_i, closed_i) in enumerate(samples):
            if closed_i is not None:
                valid_frames += 1
            if index == last:
                # The newest sample has no successor yet, so it carries no
                # weight. Extending it to `now` instead would let a frozen
                # stream keep inflating whichever state it happened to stop in.
                break
            if closed_i is None:
                continue  # invalid: out of both sums, never substituted
            span = samples[index + 1][0] - moment_i
            if span <= 0.0:
                continue
            valid_seconds += span
            if closed_i:
                closed_seconds += span

        total_frames = len(samples)
        validity = valid_frames / total_frames
        reliable = validity >= self._settings.min_validity and valid_seconds > 0.0
        percent = (closed_seconds / valid_seconds * 100.0) if reliable else None
        return PerclosResult(
            percent=percent,
            window_s=self._window_s,
            valid_frames=valid_frames,
            total_frames=total_frames,
            closed_seconds=closed_seconds,
            valid_seconds=valid_seconds,
            reliable=reliable,
        )

    def reset(self) -> None:
        """Empties the window.

        Called when the measurement is restarted and when a recalibration
        replaces the thresholds: every sample still in the window was judged
        against the old definition of "closed", and mixing two definitions into
        one percentage would be a number nobody can interpret.
        """
        self._samples.clear()

    # -- internals -----------------------------------------------------------

    def _prune(self, now: float) -> None:
        """Drops everything strictly older than `now - window_s`.

        The sample sitting exactly on the boundary is kept, so a window fed at
        an exact rate contains the full span rather than one interval less.
        """
        cutoff = now - self._window_s
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()
