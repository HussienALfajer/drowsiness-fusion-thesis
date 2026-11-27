"""Counting blinks: a four-state machine, and nothing that reads a clock.

This is the smallest module in the project and the one the Aufgabe is actually
graded on, because it is where three requirements meet that an `if` cannot
satisfy at the same time:

* a blink is counted **exactly once**,
* a long closure is counted **once and not as a blink**,
* a value dithering around the threshold counts **nothing at all**.

Three ideas do the work, and each one answers a specific failure.

**Hysteresis — two thresholds, never one.** `t_close` starts a closure,
`t_open` (the higher of the two) ends it. Between them nothing happens. A
single threshold makes the state flip on every sample that grazes it, and each
flip is a blink: a person holding their eyes half open collects blinks by the
dozen. `tests/test_blink_fsm.py` runs exactly that experiment twice, once with
the hysteresis and once with it collapsed, and the collapsed run is the one
that produces the phantom blinks.

**Milliseconds, never frame counts.** Every gate is a duration against the
timestamp the caller supplies. The frame rate on this machine moves between
12 and 30 FPS with the room light, so "closed for three frames" would mean
100 ms in good light and 250 ms in bad light — the same eye judged differently
by the lamp. The frame-rate independence test drives the identical blink at
15, 30 and 60 FPS and gets the same count and the same duration.

**A long closure is one uninterrupted `CLOSED` episode.** It cannot be
double-counted, not because a guard forbids it but because there is only one
event to emit: the machine leaves `CLOSED` once, at the end. The requirement
is met by the shape of the state graph rather than by a condition somebody
could delete during a refactor.

The detector never calls `time.perf_counter()`. Every timestamp arrives as an
argument, which is what makes a three-second closure testable in microseconds
and what lets the same code run against a live camera, against a recorded clip
in media time, and against a synthetic sequence in a test.

    detector = BlinkDetector(thresholds)
    for ear, timestamp in stream:
        event = detector.update(ear, timestamp)
        if event is not None and event.is_blink:
            ...

It also does no filtering. `ear.MedianFilter` has already run; filtering twice
would round the flanks off a 100 ms blink until it disappears, and that is the
one signal the prototype exists to measure.

## The long-closure warning (Aufgabe 11)

Two thresholds, deliberately separate. `max_blink_ms` (500) decides what is
*classified* as a long closure — physiology: a blink does not last longer.
`long_closure_warn_ms` (1000, editable in the window) decides when the
*warning* fires — a user choice. The warning is raised **during** the closure,
as soon as `closure_ms` reaches the limit, and stays up until the closure is
over: a warning that arrives when the eyes are open again is useless. Whether
it was reached is recorded on the `BlinkEvent`, so the event file can say
which long closures were long enough to warn about.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Final

from blinkdetect.calibration import Thresholds
from blinkdetect.config import BlinkSettings

RATE_WINDOW_S: Final[float] = 60.0
"""The window `blinks_per_minute` counts in.

Not a tunable: it is the definition of "per minute". It lives here rather than
in `config.py` for the same reason `calibration.MIN_SAMPLES` does — changing it
would not tune the prototype, it would make the reported unit a lie."""

_EPSILON_S: Final[float] = 1e-9
_EPSILON_MS: Final[float] = 1e-6
"""One nanosecond, and one nanosecond expressed in milliseconds.

Every duration gate here is inclusive: a closure lasting exactly
`min_closed_ms` is a blink. Timestamps are differences of absolute
`perf_counter()` values in the 10^5-second range, so `0.27 - 0.20` comes back
as `0.06999999999999995` and an exact boundary would fall on either side of
`>=` depending on where the session happened to start. A nanosecond is six
orders of magnitude below anything a 30 FPS camera can resolve, so it changes
no decision that was not already a tie."""


class EyeState(Enum):
    """Where the eyelid is, as far as the machine can tell.

    `CLOSING` and `REOPENING` are not cosmetic. They are the two waiting rooms
    in which a candidate transition has to survive for a while before it is
    believed: `CLOSING` rejects a one-frame dip caused by a slipped landmark,
    `REOPENING` rejects a flicker in the middle of a long closure that would
    otherwise split it into two events.
    """

    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"
    REOPENING = "reopening"

    @property
    def message_key(self) -> str:
        """The `i18n` key naming this state.

        The core returns a key and never a sentence, so the GUI and the
        scripts decide the language. Built from the value rather than
        tabulated, so a state added here without a translation shows up as
        `<state.x>` on screen and fails `tests/test_i18n.py`.
        """
        return f"state.{self.value}"


@dataclass(frozen=True)
class BlinkEvent:
    """One completed closure, blink or not.

    Emitted once, when the eye has demonstrably reopened — not when it closed.
    A closure has no duration until it is over, and a counter incremented at
    the start of one would have to be corrected afterwards when the closure
    turned out to last three seconds.

    `is_blink` is a classification, not a filter: a long closure is still
    reported, still carries its duration, and is counted in
    `long_closure_count`. A drowsiness episode is data, not noise.
    """

    start: float
    end: float
    duration_ms: float
    min_ear: float
    is_blink: bool
    warning_reached: bool = False
    """Whether the long-closure warning was raised during this closure.
    Appended with a default, so every consumer that builds an event by hand
    keeps working."""


class BlinkDetector:
    """The state machine. Feed it one EAR value and one timestamp per frame.

    Thresholds come from `calibration.Thresholds`, so they belong to this
    person; durations come from `config.BlinkSettings`, so they belong to the
    project. The detector owns neither and invents neither.
    """

    def __init__(
        self,
        thresholds: Thresholds,
        settings: BlinkSettings | None = None,
    ) -> None:
        self._thresholds = thresholds
        self._settings = settings if settings is not None else BlinkSettings()
        self._warn_ms = float(self._settings.long_closure_warn_ms)
        self.reset()

    # -- configuration -------------------------------------------------------

    @property
    def thresholds(self) -> Thresholds:
        return self._thresholds

    @property
    def settings(self) -> BlinkSettings:
        return self._settings

    @property
    def long_closure_warn_ms(self) -> float:
        return self._warn_ms

    def set_long_closure_warn_ms(self, milliseconds: float) -> None:
        """`LONG_CLOSURE_WARN_MS` from the threshold panel. A closure in
        progress is judged against the new limit from its next frame on."""
        self._warn_ms = float(milliseconds)

    def update_thresholds(self, thresholds: Thresholds) -> None:
        """Adopts a fresh calibration without disturbing the count.

        Recalibration happens while the machine is running, possibly in the
        middle of a closure. State and counters are deliberately left alone:
        the person did blink, and a new threshold does not unblink them. Only
        `update()` ever emits an event, so a swap cannot manufacture one — the
        closure in progress simply finishes against the new numbers.
        """
        self._thresholds = thresholds

    # -- state ---------------------------------------------------------------

    @property
    def state(self) -> EyeState:
        return self._state

    @property
    def is_closed(self) -> bool:
        """Whether the eye counts as shut *now*.

        `REOPENING` is included: the lid has begun to rise but the closure is
        not yet confirmed as over, and reporting "open" for a state the machine
        may still revoke would make the label flicker at exactly the moment
        somebody is watching it.
        """
        return self._state in (EyeState.CLOSED, EyeState.REOPENING)

    @property
    def blink_count(self) -> int:
        return self._blink_count

    @property
    def long_closure_count(self) -> int:
        return self._long_closure_count

    @property
    def last_event(self) -> BlinkEvent | None:
        """The most recent closure of any kind."""
        return self._last_event

    @property
    def last_blink_duration_ms(self) -> float | None:
        """Duration of the last closure that *was* a blink, or `None`.

        Deliberately not `last_event.duration_ms`: after a five-second closure
        the display would otherwise report "last blink: 5000 ms", which is the
        one number that is certainly not a blink duration.
        """
        return None if self._last_blink is None else self._last_blink.duration_ms

    @property
    def closure_duration_ms(self) -> float:
        """How long the closure in progress has lasted, `0.0` when open.

        Measured to the last timestamp seen, not to a clock — the detector has
        none. This is what lets a HUD show a long closure growing instead of
        showing nothing at all until it ends.
        """
        if self._state is EyeState.OPEN:
            return 0.0
        return max(0.0, (self._last_timestamp - self._start) * 1000.0)

    @property
    def closure_ms(self) -> float:
        """The closure in progress in milliseconds — `closure_duration_ms`
        under the name `Metrics.closure_ms` carries."""
        return self.closure_duration_ms

    @property
    def long_closure_warning(self) -> bool:
        """True while the closure in progress has lasted `long_closure_warn_ms`.

        Raised during the closure and held through `REOPENING`, until the
        event is emitted — never during a blink, which cannot reach the limit
        before it is over.
        """
        if self._state is EyeState.OPEN:
            return False
        return self.closure_duration_ms >= self._warn_ms - _EPSILON_MS

    @property
    def is_extrapolated(self) -> bool:
        """Whether `blinks_per_minute` is an estimate rather than a count.

        True until a full `RATE_WINDOW_S` of measurement has passed, judged at
        the last frame handed to `update()`. The UI marks the value
        accordingly: three blinks in the first ten seconds extrapolate to 18
        per minute, and presenting that as a measured rate would be an invented
        number.
        """
        if self._first_timestamp is None:
            return True
        return (self._last_timestamp - self._first_timestamp) < RATE_WINDOW_S

    # -- measurement ---------------------------------------------------------

    def update(self, ear: float, timestamp: float) -> BlinkEvent | None:
        """One frame. Returns the completed closure on the frame that ends it.

        `None` on every other frame — including all ninety frames of a
        three-second closure, which is what "must not be counted repeatedly"
        means in code.

        Samples that cannot advance the machine are ignored rather than acted
        on: a non-finite EAR (a lost landmark) and a timestamp older than the
        last one (a clock the caller restarted). Acting on either would produce
        a negative duration or freeze the machine in a state it never entered.
        """
        value = float(ear)
        moment = float(timestamp)
        if not math.isfinite(value) or not math.isfinite(moment):
            return None
        if self._first_timestamp is not None and moment < self._last_timestamp:
            return None

        if self._first_timestamp is None:
            self._first_timestamp = moment
        self._last_timestamp = moment
        if self.long_closure_warning:
            self._warned = True

        t_close = self._thresholds.t_close
        t_open = self._thresholds.t_open

        if self._state is EyeState.OPEN:
            if value < t_close:
                self._state = EyeState.CLOSING
                self._start = moment
                self._min_ear = value
                self._warned = False
            return None

        # Everything below is inside a closure, and every sample of it counts
        # towards the depth reached — CLOSING, CLOSED and REOPENING alike.
        self._min_ear = min(self._min_ear, value)

        if self._state is EyeState.CLOSING:
            if moment - self._start >= self._min_closed_s:
                # Confirmed, and confirmed *before* looking at this sample's
                # value. The eye has by now been shut for `min_closed_ms`, so
                # the closure is real even when this very frame is the one on
                # which the lid comes back up — which is exactly the case that
                # makes the boundary inclusive instead of a matter of where the
                # frames happened to fall.
                self._state = EyeState.CLOSED
            elif value >= t_open:
                # Too short to be anything but noise: a slipped landmark, one
                # dark frame. Discarded without a trace.
                self._state = EyeState.OPEN
                self._min_ear = math.inf
                return None
            else:
                # Still below `t_close`, or drifting in the band between the
                # two thresholds. Either way the closure is still a candidate.
                return None

        if self._state is EyeState.CLOSED:
            if value >= t_open:
                self._state = EyeState.REOPENING
                self._reopen_start = moment
            return None

        # REOPENING — the lid is up, but the closure is not yet closed off.
        if value < t_close:
            # It went down again. The rise was a flicker inside one closure and
            # not the end of it, so the episode continues with its original
            # start and will still be reported as a single event.
            self._state = EyeState.CLOSED
            return None
        if moment - self._reopen_start >= self._reopen_s:
            return self._emit()
        return None

    def blinks_per_minute(self, now: float) -> float:
        """Blink rate at `now`, in blinks per minute.

        Two regimes, and `is_extrapolated` says which one produced the number.
        Once a full minute of measurement exists this is a plain count over the
        last `RATE_WINDOW_S` seconds — blinks older than that leave the window,
        so the value follows a change in rate instead of averaging it away over
        the whole session. Before that it is `count / elapsed * 60`, which is
        the only honest thing to do with twenty seconds of data and is labelled
        as an extrapolation wherever it is shown.
        """
        moment = float(now)
        cutoff = moment - RATE_WINDOW_S
        while self._blink_times and self._blink_times[0] <= cutoff:
            self._blink_times.popleft()

        if self._first_timestamp is None:
            return 0.0
        elapsed = moment - self._first_timestamp
        if elapsed >= RATE_WINDOW_S:
            return float(len(self._blink_times))
        if elapsed <= 0.0:
            return 0.0
        return len(self._blink_times) * RATE_WINDOW_S / elapsed

    def reset(self) -> None:
        """Clears the measurement and keeps the calibration.

        The distinction matters: `r` on the HUD means "start counting again",
        not "forget who is sitting in front of the camera". Recalibrating is a
        separate action on a separate key, because it costs ten seconds.
        """
        self._state: EyeState = EyeState.OPEN
        self._blink_count: int = 0
        self._long_closure_count: int = 0
        self._last_event: BlinkEvent | None = None
        self._last_blink: BlinkEvent | None = None
        self._blink_times: Deque[float] = deque()
        self._first_timestamp: float | None = None
        self._last_timestamp: float = 0.0
        # Meaningful only while a closure is in progress; `state` is the single
        # source of truth for whether that is the case.
        self._start: float = 0.0
        self._reopen_start: float = 0.0
        self._min_ear: float = math.inf
        self._warned: bool = False

    # -- internals -----------------------------------------------------------

    @property
    def _min_closed_s(self) -> float:
        return self._settings.min_closed_ms / 1000.0 - _EPSILON_S

    @property
    def _reopen_s(self) -> float:
        return self._settings.reopen_ms / 1000.0 - _EPSILON_S

    def _emit(self) -> BlinkEvent:
        """Closes the episode off and classifies it.

        The closure is measured from the first frame below `t_close` to the
        first frame back above `t_open` — not to the frame on which the reopen
        was *confirmed*. `reopen_ms` is a confidence delay, and charging it to
        the blink would add 40 ms to every duration the prototype reports.
        """
        duration_ms = (self._reopen_start - self._start) * 1000.0
        # The lower bound is already guaranteed by the CLOSING gate: a closure
        # that never reached `min_closed_ms` is discarded and never gets here.
        # It is written out anyway so that the definition of a blink reads in
        # one place instead of having to be inferred from two.
        is_blink = (
            self._settings.min_closed_ms - _EPSILON_MS
            <= duration_ms
            <= self._settings.max_blink_ms + _EPSILON_MS
        )
        event = BlinkEvent(
            start=self._start,
            end=self._reopen_start,
            duration_ms=duration_ms,
            min_ear=self._min_ear,
            is_blink=is_blink,
            warning_reached=self._warned,
        )
        if is_blink:
            self._blink_count += 1
            self._blink_times.append(event.end)
            self._last_blink = event
        else:
            self._long_closure_count += 1
        self._last_event = event

        self._state = EyeState.OPEN
        self._min_ear = math.inf
        self._warned = False
        return event
