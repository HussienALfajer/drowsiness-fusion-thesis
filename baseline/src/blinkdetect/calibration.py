"""Per-user thresholds, measured instead of assumed.

There is no EAR value that means "closed" for everybody. Eye shape, glasses,
the angle of the head and the lighting all shift the whole distribution, and
the published constants (0.20, 0.25, 0.21 …) each describe the person the
paper was written about. A fixed threshold therefore does not fail loudly —
it works for some users and silently miscounts for others, which is worse.

So the prototype measures the person in front of it. Ten seconds of normal
blinking gives a distribution with two modes; the thresholds are derived from
*where that person's* modes lie, and every later stage reads them from
`Thresholds` rather than owning a constant of its own.

    calibrator = Calibrator(settings.signal)
    calibrator.start()
    while calibrator.progress < 1.0:
        calibrator.add(ear_of_this_frame)
    thresholds = calibrator.finish()      # CalibrationError if unusable

Three thresholds come out of the same two numbers, and they are deliberately
different from one another:

    ear_closed < perclos_closed < t_close < t_open < ear_open

* `t_close` / `t_open` are the **hysteresis pair** of the blink detector. One
  threshold would make the state chatter every time the value grazes it, and a
  chattering state machine counts one blink several times.
* `perclos_closed` is the **P80 criterion** and is stricter than either: the
  industry definition of PERCLOS counts an eye as closed once the lid covers
  80 % of the pupil, which is a different question from "has a blink begun".

`tests/test_calibration.py` asserts that ordering directly, because it is the
kind of relationship that survives a refactor only if something checks it.

## The guided calibration (Aufgabe 9)

The eye calibration above is phase one of four. `GuidedCalibrator` runs it
unchanged and then asks for two more things, each after a one-second gap in
which the person reads the next prompt and moves:

| phase | length | what is collected |
|---|---|---|
| `EYES` | `signal.calibration_seconds` (10 s) | EAR (as before), yaw and pitch |
| `MOUTH_CLOSED` | `calibration.mouth_closed_s` (3 s) | mouth aspect ratio |
| `MOUTH_OPEN` | `calibration.mouth_open_s` (3 s) | mouth aspect ratio |
| `DONE` | — | — |

Its result is a `PersonalCalibration`: the eye `Thresholds`, the
`MouthThresholds` the yawn detector decides against, and the `NeutralPose` the
head posture is judged relative to — each with a flag saying whether it is this
person's or a fallback. A part that cannot be measured falls back on its own
and does not take the others with it: every recording of this project was made
before the mouth phases existed, so on all of them the mouth falls back to the
fixed threshold while the eyes calibrate exactly as they always did.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, Deque, Final, Sequence

import numpy as np

from blinkdetect.config import CalibrationSettings, SignalSettings
from blinkdetect.errors import CalibrationError, LocalizedError

MIN_SAMPLES: Final[int] = 30
"""Fewer samples than this and the percentiles are not percentiles.

Thirty is about one second at 30 FPS, which is short enough to be a floor
rather than a policy — the actual length of a calibration is
`SignalSettings.calibration_seconds`. It lives here and not in `config.py`
because it is a statistical validity limit of this estimator, not a value
anybody should be tuning from a settings file."""

FALLBACK_OPEN: Final[float] = 0.30
FALLBACK_CLOSED: Final[float] = 0.10
"""Literature values for the classic EAR, used only when calibration is
skipped. They are the one place in the project where an EAR number is written
down, and a session running on them is flagged `calibrated = False` so the HUD
and the CSV can say the measurement is not tailored to this person."""

OPEN_PERCENTILE: Final[float] = 85.0
CLOSED_PERCENTILE: Final[float] = 25.0
"""Percentiles, not min and max: a single mislocated landmark produces one
absurd frame per few hundred, and min/max would hand the entire scale over to
exactly those frames.

**Taken inside each mode, not across the whole sample** — and that distinction
is the difference between a working calibration and a broken one. A global
percentile cannot reach the closed mode, because the closed mode is tiny: a
person blinks 15–20 times a minute, so in ten seconds the eye is shut for
roughly 2–5 % of the frames. Measured over simulated ten-second calibrations
at 23 FPS against a true closed EAR of 0.085:

| blinks in 10 s | global 5th percentile | inside the closed mode |
|---|---|---|
| 2 | 0.257 | **0.089** |
| 3 | 0.222 | **0.087** |
| 5 | 0.147 | 0.085 |
| 8 | 0.093 | 0.086 |

At a *normal* blink rate the global percentile lands in the transition between
the modes rather than in the closed one, which pushes `t_close` up to 0.28
against an open eye of 0.31 — so a wide-open eye reads as closed. That is not
hypothetical: it is what the live camera did, and what
`recordings/reference_normal.mp4` could never show, because that clip was
recorded with deliberate heavy blinking (18 % closed frames)."""

MIN_CLUSTER_SAMPLES: Final[int] = 5
"""Frames each mode needs before it counts as a mode at all. Below this the
person did not blink and there is nothing to measure a closed eye from."""

MAX_CLOSED_OPEN_RATIO: Final[float] = 0.72
"""A closed eye has to be markedly smaller than an open one.

The guard that catches a calibration in which nobody blinked. `min_separation`
cannot do it: the natural 5th-to-85th-percentile span of an *open-only* eye is
about 0.067 (2.7 standard deviations at a typical sd of 0.025), which is below
the 0.08 minimum — the absolute guard sits at the noise floor and accepts a
distribution with one mode as readily as one with two.

A ratio is scale-free, so it does not penalise somebody whose EAR is small
overall. The first value, 0.5, was placed on simulated calibrations alone:

| blinks in 10 s (simulated) | closed / open |
|---|---|
| 0 | 0.79 … 0.84 |
| 2 … 15 | 0.22 … 0.32 |

**Real recordings showed that the simulation's blink mode was too deep.**
Measured on the first ten seconds of every annotated clip:

| recording | closed / open | under 0.5 |
|---|---|---|
| reference_normal, dim, headmove, occlusion, glasses_off | 0.25 … 0.42 | accepted |
| **glasses_on** | **0.616** | rejected |
| **sidelight** | **0.645** | rejected |

Both rejected sessions contain genuine blinks — shallow ones, because a lens
or a one-sided light flattens the lid contour the landmarks follow — and both
fell back to the literature values. For `glasses_on` those do not fit the
person and recall collapsed to 0.083.

The other side of the gap was measured on real data too: ten-second samples
built only from frames at least 0.5 s away from any annotated blink, i.e.
calibrations in which nobody blinked, give **0.857 … 0.939** on
reference_normal, glasses_on, glasses_off and occlusion — above the simulated
0.79 … 0.84, not below it.

0.72 sits between the deepest shallow blink mode (0.645) and the lowest
no-blink value ever seen (0.79, simulated), a factor of ~1.1 from either side.
That margin is narrower than 0.5's was, and the table says why it has to be:
a real blink mode can lie at 0.65. Effect over the annotated matrix, same code
otherwise: glasses_on F1 0.154 → 0.979; sidelight recall 0.706 → 1.000 at
precision 1.000 → 0.607 (CHANGELOG v1.4: the eleven new detections coincide
with a model blink coefficient of 0.37 … 0.66 and are candidates for
re-annotation, not confirmed errors); every other row unchanged.

A valley-depth test was measured as the alternative and rejected: at 230
samples its ranges overlap completely (0.38–1.63 against 0.00–3.00) and it
decides nothing."""

HISTOGRAM_BINS: Final[int] = 128
"""Resolution of the histogram the mode split is computed on. Fine enough to
place the split inside the valley, coarse enough that 200-odd samples still
fill the bins that matter."""


@dataclass(frozen=True)
class Thresholds:
    """The decision boundaries for one session, plus how they were obtained.

    Immutable, and carried through the pipeline as one object rather than as
    loose floats — a frame is then guaranteed to have been judged by a
    consistent set, and the CSV can record which set that was.
    """

    ear_open: float
    ear_closed: float
    signal: SignalSettings = field(default_factory=SignalSettings)
    calibrated: bool = True
    t_close_manual: float | None = None
    t_open_manual: float | None = None
    """Values typed into the threshold panel (`thresholds.ThresholdSet`).

    When set they replace the derived value of the same name and nothing else:
    `openness()`, `perclos_closed` and the modes stay the calibration's. They
    live on this object because it is what the blink machine reads, so a frame
    cannot be judged by a manual `t_close` and an automatic `t_open` taken from
    two different moments."""

    @property
    def separation(self) -> float:
        """Distance between the open and the closed mode — the signal the
        whole prototype works with. Everything below is a fraction of it."""
        return self.ear_open - self.ear_closed

    @property
    def t_close(self) -> float:
        """Falling below this enters the CLOSED state."""
        if self.t_close_manual is not None:
            return self.t_close_manual
        return self.auto_t_close

    @property
    def t_open(self) -> float:
        """Rising above this leaves it. Strictly the higher of the two: the gap
        between them is the hysteresis, and it is what stops one blink from
        being counted three times as the value crosses back and forth."""
        if self.t_open_manual is not None:
            return self.t_open_manual
        return self.auto_t_open

    @property
    def auto_t_close(self) -> float:
        """`t_close` as the calibration derives it, whatever was typed in."""
        return self.ear_closed + self.signal.t_close_factor * self.separation

    @property
    def auto_t_open(self) -> float:
        """`t_open` as the calibration derives it, whatever was typed in."""
        return self.ear_closed + self.signal.t_open_factor * self.separation

    @property
    def overridden(self) -> bool:
        """Whether either half of the hysteresis pair was typed in by hand."""
        return self.t_close_manual is not None or self.t_open_manual is not None

    def with_manual(
        self, t_close: float | None, t_open: float | None
    ) -> "Thresholds":
        """The same calibration with the manual pair replaced (`None` clears).

        Returns `self` when nothing changes, so an untouched calibration stays
        the very object the pipeline hands out as `thresholds`."""
        if t_close == self.t_close_manual and t_open == self.t_open_manual:
            return self
        return replace(self, t_close_manual=t_close, t_open_manual=t_open)

    @property
    def perclos_closed(self) -> float:
        """P80: normalised openness at or below 0.20 counts as closed."""
        return self.ear_closed + self.signal.perclos_closed_factor * self.separation

    def openness(self, ear: float) -> float:
        """`ear` mapped onto 0..1 between the closed and the open mode.

        Clipped at both ends, so a wider-than-calibrated eye reads 1.0 rather
        than 1.3. The normalised value is what the P80 criterion is defined on
        and what the UI shows, because "62 % open" is a statement a person can
        check against their own face and "EAR 0.27" is not.
        """
        span = self.separation
        if span <= 0.0:
            # Only reachable through a hand-built `Thresholds`; `from_samples`
            # rejects this case. Returning 0.0 keeps the caller from having to
            # guard a division it did not cause.
            return 0.0
        return float(np.clip((ear - self.ear_closed) / span, 0.0, 1.0))

    def with_open(self, ear_open: float) -> "Thresholds | None":
        """The same calibration with the open mode moved to `ear_open`.

        `ear_closed` is kept: closed is closed, and a lower value tracked
        during a long closure would run away. `None` when the moved open mode
        would fail either guard `from_samples` applies to a fresh calibration
        — an open eye that has sunk to within `min_separation` of the closed
        one, or to a ratio no real blink mode produced, is not a baseline to
        place a threshold on, and the caller keeps what it had.
        """
        value = float(ear_open)
        if not math.isfinite(value) or value <= 0.0:
            return None
        if self.ear_closed / value > MAX_CLOSED_OPEN_RATIO:
            return None
        if value - self.ear_closed < self.signal.min_separation:
            return None
        return replace(self, ear_open=value)

    @classmethod
    def from_samples(
        cls, samples: Sequence[float], signal: SignalSettings
    ) -> "Thresholds":
        """Thresholds for the person those samples came from.

        Raises `CalibrationError` rather than returning something plausible
        when the samples cannot support a decision — see `MIN_SAMPLES` and
        `SignalSettings.min_separation`.
        """
        values = np.asarray(list(samples), dtype=np.float64)
        values = values[np.isfinite(values)]
        if len(values) < MIN_SAMPLES:
            raise CalibrationError("calibration.too_few", count=int(len(values)))

        # Split into the two modes first, then take a percentile inside each.
        # See CLOSED_PERCENTILE for why a percentile over the whole sample
        # cannot find a closed eye at a normal blink rate.
        split = mode_split(values)
        closed_mode = values[values <= split]
        open_mode = values[values > split]

        if (len(closed_mode) < MIN_CLUSTER_SAMPLES
                or len(open_mode) < MIN_CLUSTER_SAMPLES):
            # One mode only: the eye never changed state during the ten
            # seconds. There is no closed eye to measure.
            raise CalibrationError("calibration.insufficient", separation=0.0)

        ear_open = float(np.percentile(open_mode, OPEN_PERCENTILE))
        ear_closed = float(np.percentile(closed_mode, CLOSED_PERCENTILE))
        separation = ear_open - ear_closed

        # Two guards, and they catch different failures. The ratio catches a
        # calibration in which nobody blinked — the split then cuts one mode in
        # half and both halves look alike. The absolute separation catches an
        # eye whose range is too small to place a threshold in at all.
        if ear_open <= 0.0 or ear_closed / ear_open > MAX_CLOSED_OPEN_RATIO:
            raise CalibrationError(
                "calibration.insufficient", separation=round(separation, 3))
        if separation < signal.min_separation:
            raise CalibrationError(
                "calibration.insufficient", separation=round(separation, 3))

        return cls(ear_open=ear_open, ear_closed=ear_closed, signal=signal)

    @classmethod
    def fallback(cls, signal: SignalSettings | None = None) -> "Thresholds":
        """Literature defaults for a session that skipped calibration.

        Usable, but not tailored to anyone: `calibrated` is `False` so that
        every consumer can mark the measurement accordingly.
        """
        return cls(
            ear_open=FALLBACK_OPEN,
            ear_closed=FALLBACK_CLOSED,
            signal=signal or SignalSettings(),
            calibrated=False,
        )


def mode_split(values: Sequence[float], bins: int = HISTOGRAM_BINS) -> float:
    """The EAR value that separates the closed mode from the open one.

    Otsu's method: the split that minimises the variance *inside* the two
    groups it creates. It knows nothing about eyes or blinking, which is what
    makes it a genuine second opinion when `tools/ear_study.py` cross-checks
    the calibrated thresholds against it.

    **The search is restricted to values at or below the median**, and that is
    not a detail. In any usable calibration the eye is open for the large
    majority of the time, so the closed mode is by construction the minority
    mode and lies below the median. Without that restriction a handful of
    frames *above* the open mode — a raised eyebrow, a glitched landmark —
    forms its own group, and the unrestricted split happily cuts there
    instead: with 9 % of samples at 0.9, the between-class variance of that cut
    is nearly six times the correct one, and the calibration would come back
    reporting the open eye as closed.
    """
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if len(array) < 2:
        return float(array[0]) if len(array) else 0.0

    counts, edges = np.histogram(array, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2.0
    weight_below = np.cumsum(counts)
    weight_above = weight_below[-1] - weight_below

    total_below = np.cumsum(counts * centres)
    mean_below = np.divide(total_below, weight_below,
                           out=np.zeros_like(total_below), where=weight_below > 0)
    mean_above = np.divide(total_below[-1] - total_below, weight_above,
                           out=np.zeros_like(total_below), where=weight_above > 0)
    between = weight_below * weight_above * (mean_below - mean_above) ** 2

    usable = (weight_below > 0) & (weight_above > 0)
    usable &= edges[1:] <= float(np.median(array))
    if not usable.any():
        return float(np.median(array))
    between = np.where(usable, between, -1.0)
    return float(edges[int(np.argmax(between)) + 1])


class Calibrator:
    """Collects EAR samples for a fixed time and turns them into `Thresholds`.

    It never sleeps, never opens a camera and never draws anything: it is fed
    one value per frame by whoever owns the frame loop, and reports how far
    along it is so that a caller can draw a countdown. The clock is injected,
    which is what lets the tests drive a full ten-second calibration in
    microseconds.
    """

    def __init__(
        self,
        signal: SignalSettings,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._signal = signal
        self._clock = clock
        self._samples: list[float] = []
        self._started: float | None = None
        self._now: float | None = None

    @property
    def signal(self) -> SignalSettings:
        return self._signal

    @property
    def running(self) -> bool:
        return self._started is not None

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def samples(self) -> tuple[float, ...]:
        """The collected values, for a study or an export. A copy — a caller
        cannot reach in and change what `finish()` will be computed from."""
        return tuple(self._samples)

    def start(self) -> None:
        """Begins a run, discarding anything collected before.

        Restarting is the normal way to recover from a failed calibration, so
        it resets rather than complaining about state.
        """
        self._samples.clear()
        self._started = self._clock()
        self._now = None

    def add(self, ear: float, timestamp: float | None = None) -> None:
        """Records one frame's EAR.

        A `timestamp` takes over from the clock as "now", which is what makes a
        calibration driven by a recorded file advance at the file's pace and a
        calibration in a test advance at no pace at all. Without one the
        injected clock is read instead, so a run in which the face is lost for
        a while still finishes on time rather than waiting forever for samples.

        Non-finite values are dropped: a lost landmark must not become a
        percentile. Calling this before `start()` starts the run, so a caller
        that forgets cannot lose the first second of data.
        """
        if self._started is None:
            self.start()
        if timestamp is not None:
            self._now = float(timestamp)
        if np.isfinite(ear):
            self._samples.append(float(ear))

    @property
    def elapsed(self) -> float:
        """Seconds since `start()`, never negative."""
        if self._started is None:
            return 0.0
        now = self._now if self._now is not None else self._clock()
        return max(0.0, now - self._started)

    @property
    def progress(self) -> float:
        """0.0 .. 1.0 of `SignalSettings.calibration_seconds`, for a countdown."""
        total = self._signal.calibration_seconds
        if total <= 0.0:
            return 1.0
        return float(min(1.0, self.elapsed / total))

    def finish(self) -> Thresholds:
        """The thresholds for this run; raises `CalibrationError` if unusable.

        The run stays open afterwards, so `samples` can still be inspected and
        a failed attempt can be diagnosed instead of having vanished.
        """
        return Thresholds.from_samples(self._samples, self._signal)


BASELINE_MIN_COVERAGE: Final[float] = 0.5
"""Share of `SignalSettings.baseline_window_s` the tracker has to hold before
it reports anything. Half a window of open-eye frames is the floor below which
an 85th percentile describes the last few seconds rather than the eye."""


class BaselineTracker:
    """A rolling estimate of the open eye, for thresholds that follow it.

    The calibration measures the open eye **once**, in its first ten seconds,
    and a session can last much longer. On `recordings/dim.mp4` the open EAR
    fell by 0.058 (-18 %) right after the calibration window; `t_open` stayed
    where it was, ended up 2.5 standard deviations below the open eye instead
    of six, and a squint produced that recording's only false alarm.

    Fed with open-eye frames only — the caller decides what that means, and
    `pipeline.py` passes a frame only while the blink machine is `OPEN` — it
    reports the same statistic the calibration uses for `ear_open`, the
    `OPEN_PERCENTILE` of the open mode, over the last `window_s` seconds. It
    owns no clock: every sample carries its own timestamp, like everything
    else in the decision path.

    **What it must never be used for is PERCLOS.** A baseline that follows a
    slowly closing eye hides exactly the drowsiness PERCLOS exists to measure,
    so the tracked value serves the blink thresholds only; the openness a
    frame is judged on stays anchored to the calibration.
    """

    def __init__(self, window_s: float) -> None:
        value = float(window_s)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"window must be a positive number, got {window_s!r}")
        self._window_s = value
        self._samples: Deque[tuple[float, float]] = deque()

    @property
    def window_s(self) -> float:
        return self._window_s

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    def add(self, timestamp: float, ear: float) -> None:
        """Records one open-eye frame. Non-finite values and timestamps older
        than the newest sample are ignored, as everywhere in this pipeline."""
        moment = float(timestamp)
        value = float(ear)
        if not math.isfinite(moment) or not math.isfinite(value):
            return
        if self._samples and moment < self._samples[-1][0]:
            return
        self._samples.append((moment, value))
        cutoff = moment - self._window_s
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def ear_open(self) -> float | None:
        """The tracked open mode, or `None` while there is too little to go on.

        Too little is fewer than `MIN_SAMPLES` frames, or frames spanning less
        than `BASELINE_MIN_COVERAGE` of the window.
        """
        if len(self._samples) < MIN_SAMPLES:
            return None
        span = self._samples[-1][0] - self._samples[0][0]
        if span < BASELINE_MIN_COVERAGE * self._window_s:
            return None
        values = np.fromiter((value for _, value in self._samples), dtype=np.float64)
        return float(np.percentile(values, OPEN_PERCENTILE))

    def reset(self) -> None:
        """Forgets everything — a new calibration is a new starting point."""
        self._samples.clear()


# ---------------------------------------------------------------------------
# the guided calibration (Aufgabe 9)
# ---------------------------------------------------------------------------

MOUTH_OPEN_PERCENTILE: Final[float] = 90.0
"""`mar_open` is the 90th percentile of the open-mouth phase, not its median:
the phase contains the ramp up and the ramp down of a deliberate opening, and
what the yawn threshold is placed against is the widest part of it."""

MIN_MOUTH_SAMPLES: Final[int] = 5
"""Frames each mouth phase needs before a median or a percentile over it means
anything. A face lost for most of a three-second phase leaves fewer."""

MIN_POSE_SHARE: Final[float] = 0.5
"""Share of the eye phase's frames that must carry a head pose for the median
to be this person's neutral pose. Below it the neutral pose is `(0, 0)` and
flagged as a fallback — the same "half a window before it is a statistic" the
baseline tracker applies with `BASELINE_MIN_COVERAGE`."""


class CalibrationPhase(Enum):
    """Where a guided calibration is.

    A gap belongs to the phase it leads into: the prompt of the next phase is
    already on screen, its samples are not yet collected.
    """

    EYES = "eyes"
    MOUTH_CLOSED = "mouth_closed"
    MOUTH_OPEN = "mouth_open"
    DONE = "done"

    @property
    def message_key(self) -> str:
        """The prompt shown during this phase.

        Tabulated rather than built from the value, so every key is a literal
        the catalogue's usage test can find in the source.
        """
        return PHASE_KEYS[self]


PHASE_KEYS: Final[dict[CalibrationPhase, str]] = {
    CalibrationPhase.EYES: "calibration.phase.eyes",
    CalibrationPhase.MOUTH_CLOSED: "calibration.phase.mouth_closed",
    CalibrationPhase.MOUTH_OPEN: "calibration.phase.mouth_open",
    CalibrationPhase.DONE: "calibration.done",
}


@dataclass(frozen=True)
class MouthThresholds:
    """The yawn threshold for one person, from a closed and a wide-open mouth.

    `mar_closed` is the median of the relaxed, closed phase; `mar_open` the
    `MOUTH_OPEN_PERCENTILE` of the wide-open one. The threshold sits
    `yawn_factor` of the way from the first to the second: above the opening
    of normal speech — which the Aufgabe's "normal geöffneter Mund" must not
    be mistaken for — and below the widest part of a yawn.
    """

    mar_closed: float
    mar_open: float
    yawn_factor: float = CalibrationSettings().yawn_factor

    @property
    def separation(self) -> float:
        return self.mar_open - self.mar_closed

    @property
    def yawn_threshold(self) -> float:
        return self.mar_closed + self.yawn_factor * self.separation

    @classmethod
    def from_samples(
        cls,
        closed: Sequence[float],
        opened: Sequence[float],
        settings: CalibrationSettings | None = None,
    ) -> "MouthThresholds":
        """The mouth thresholds, or `CalibrationError` when there are none.

        Refused with `calibration.mouth_insufficient` when either phase has
        fewer than `MIN_MOUTH_SAMPLES` frames or the mouth opened by less than
        `min_mouth_separation`. The caller then keeps the fixed threshold,
        exactly as a refused eye calibration keeps the literature values.
        """
        config = settings if settings is not None else CalibrationSettings()
        low = _finite(closed)
        high = _finite(opened)
        if len(low) < MIN_MOUTH_SAMPLES or len(high) < MIN_MOUTH_SAMPLES:
            raise CalibrationError("calibration.mouth_insufficient", separation=0.0)
        mar_closed = float(np.median(low))
        mar_open = float(np.percentile(high, MOUTH_OPEN_PERCENTILE))
        separation = mar_open - mar_closed
        if separation < config.min_mouth_separation:
            raise CalibrationError(
                "calibration.mouth_insufficient", separation=round(separation, 3))
        return cls(mar_closed=mar_closed, mar_open=mar_open,
                   yawn_factor=config.yawn_factor)


@dataclass(frozen=True)
class NeutralPose:
    """The head pose this person holds while looking at the screen.

    Posture is judged relative to it because people sit at different heights
    relative to the camera: on `recordings/headmove.mp4` a person looking
    straight at the screen reads pitch -5° to -9°, and an absolute "tilted
    down from -12°" would put that person's resting head half-way there.
    """

    yaw: float = 0.0
    pitch: float = 0.0
    fallback: bool = True

    @classmethod
    def from_samples(
        cls, yaws: Sequence[float], pitches: Sequence[float], frames: int
    ) -> "NeutralPose":
        """Median yaw and pitch, or the `(0, 0)` fallback when fewer than
        `MIN_POSE_SHARE` of the `frames` offered carried a pose."""
        yaw_values = _finite(yaws)
        pitch_values = _finite(pitches)
        count = min(len(yaw_values), len(pitch_values))
        if frames <= 0 or count == 0 or count < MIN_POSE_SHARE * frames:
            return cls()
        return cls(yaw=float(np.median(yaw_values)),
                   pitch=float(np.median(pitch_values)), fallback=False)


@dataclass(frozen=True)
class PersonalCalibration:
    """Everything the guided calibration measured, and what fell back.

    `mouth` is `None` when the mouth calibration was refused; the yawn detector
    then keeps the fixed `YawnSettings.mar_threshold`. The two errors carry the
    refusals, so the status line can say why a part fell back.
    """

    eyes: Thresholds
    mouth: MouthThresholds | None
    neutral: NeutralPose
    eyes_fallback: bool
    mouth_fallback: bool
    pose_fallback: bool
    eyes_error: LocalizedError | None = None
    mouth_error: LocalizedError | None = None
    mouth_frames: tuple[int, int] = (0, 0)
    """Frames collected in the `(closed, open)` mouth phases — the evidence
    that the phases ran, next to the verdict on what they measured."""

    def yawn_threshold(self, fixed: float) -> float:
        """The personal yawn threshold, or `fixed` when the mouth fell back."""
        return fixed if self.mouth is None else self.mouth.yawn_threshold


def uncalibrated(signal: SignalSettings | None = None) -> PersonalCalibration:
    """What a session has before any calibration: every part a fallback."""
    return PersonalCalibration(
        eyes=Thresholds.fallback(signal), mouth=None, neutral=NeutralPose(),
        eyes_fallback=True, mouth_fallback=True, pose_fallback=True)


class GuidedCalibrator:
    """The four phases, driven one frame at a time by whoever owns the loop.

    Like `Calibrator` it never sleeps and reads no clock of its own: the clock
    is injected, and the pipeline injects the frame timestamp. The eye phase
    *is* a `Calibrator`, fed exactly what the pipeline fed it before this class
    existed and closed off on exactly the same frame, so the eye thresholds
    come out identical — the reference clip still calibrates to open 0.299 /
    closed 0.080.

    The eye result is available the moment the eye phase ends
    (`finish_eyes()`), not when the whole sequence does: blink counting starts
    after ten seconds as it always has, while the mouth phases run on.
    """

    def __init__(
        self,
        signal: SignalSettings,
        settings: CalibrationSettings | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._signal = signal
        self._settings = settings if settings is not None else CalibrationSettings()
        self._clock = clock
        self._eyes = Calibrator(signal, clock=clock)
        self._started: float | None = None
        self._eyes_over = False
        self._closed: list[float] = []
        self._opened: list[float] = []
        self._yaws: list[float] = []
        self._pitches: list[float] = []
        self._eye_frames = 0
        self._eye_result: Thresholds | None = None
        self._eye_error: CalibrationError | None = None

    # -- the schedule --------------------------------------------------------

    @property
    def settings(self) -> CalibrationSettings:
        return self._settings

    @property
    def total_seconds(self) -> float:
        """Length of the whole sequence, gaps included — 18 s by default."""
        return self._windows()[-1][2]

    def _windows(self) -> tuple[tuple[CalibrationPhase, float, float], ...]:
        """`(phase, collect from, collect until)` in seconds since the start.

        The gap before a mouth phase is the time between the previous phase's
        end and this one's start. The eye phase's own end is the
        `Calibrator`'s, which is `signal.calibration_seconds`.
        """
        config = self._settings
        eyes_end = max(0.0, float(self._signal.calibration_seconds))
        closed_from = eyes_end + config.phase_gap_s
        closed_end = closed_from + config.mouth_closed_s
        open_from = closed_end + config.phase_gap_s
        open_end = open_from + config.mouth_open_s
        return (
            (CalibrationPhase.EYES, 0.0, eyes_end),
            (CalibrationPhase.MOUTH_CLOSED, closed_from, closed_end),
            (CalibrationPhase.MOUTH_OPEN, open_from, open_end),
        )

    @property
    def elapsed(self) -> float:
        """Seconds since `start()`, never negative."""
        if self._started is None:
            return 0.0
        return max(0.0, self._clock() - self._started)

    @property
    def phase(self) -> CalibrationPhase:
        """The phase whose prompt is on screen now."""
        if not self._eyes_over:
            return CalibrationPhase.EYES
        moment = self.elapsed
        for phase, _begin, end in self._windows()[1:]:
            if moment < end:
                return phase
        return CalibrationPhase.DONE

    @property
    def collecting(self) -> bool:
        """`False` inside a gap: the prompt has changed, the samples are
        discarded because they show the person reading and moving."""
        phase = self.phase
        if phase is CalibrationPhase.EYES:
            return True
        moment = self.elapsed
        for candidate, begin, end in self._windows():
            if candidate is phase:
                return begin <= moment < end
        return False

    @property
    def phase_progress(self) -> float:
        """0 … 1 through the current phase, its gap included, for a countdown."""
        phase = self.phase
        if phase is CalibrationPhase.EYES:
            return self._eyes.progress
        if phase is CalibrationPhase.DONE:
            return 1.0
        windows = self._windows()
        index = [item[0] for item in windows].index(phase)
        begin, end = windows[index - 1][2], windows[index][2]
        span = end - begin
        if span <= 0.0:
            return 1.0
        return float(min(1.0, max(0.0, (self.elapsed - begin) / span)))

    @property
    def progress(self) -> float:
        """0 … 1 through the whole guided sequence."""
        total = self.total_seconds
        if total <= 0.0 or self.phase is CalibrationPhase.DONE:
            return 1.0
        return float(min(1.0, self.elapsed / total))

    @property
    def eyes_progress(self) -> float:
        """The eye phase alone — what `calibration.running` has always shown."""
        return self._eyes.progress

    @property
    def eyes_complete(self) -> bool:
        return self._eyes_over

    @property
    def done(self) -> bool:
        return self.phase is CalibrationPhase.DONE

    # -- feeding -------------------------------------------------------------

    def start(self) -> None:
        """Begins the sequence now, discarding anything collected before."""
        self._started = self._clock()
        self._eyes.start()
        self._eyes_over = False
        self._closed.clear()
        self._opened.clear()
        self._yaws.clear()
        self._pitches.clear()
        self._eye_frames = 0
        self._eye_result = None
        self._eye_error = None

    def add(
        self,
        ear: float | None = None,
        mar: float | None = None,
        pose: tuple[float, float] | None = None,
    ) -> None:
        """One frame: its EAR, its MAR and its `(yaw, pitch)`, each `None` when
        the frame did not measure it.

        Called once per frame, including frames without a face — the eye phase
        counts them for the pose share. The eye phase is closed off *after*
        the frame that completes it has been added, which is the order the
        pipeline has always used, so its last sample is the same one as before.
        """
        if self._started is None:
            self.start()
        if not self._eyes_over:
            self._eye_frames += 1
            if ear is not None:
                self._eyes.add(ear)
            if pose is not None:
                self._yaws.append(float(pose[0]))
                self._pitches.append(float(pose[1]))
            if self._eyes.progress >= 1.0:
                self._eyes_over = True
            return
        if mar is None or not self.collecting:
            return
        phase = self.phase
        if phase is CalibrationPhase.MOUTH_CLOSED:
            self._closed.append(float(mar))
        elif phase is CalibrationPhase.MOUTH_OPEN:
            self._opened.append(float(mar))

    # -- results -------------------------------------------------------------

    @property
    def mouth_samples(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """`(closed, open)` MAR samples as collected — copies, for a test or a
        study, so nobody can change what `finish()` will compute from."""
        return tuple(self._closed), tuple(self._opened)

    def finish_eyes(self) -> Thresholds:
        """The eye thresholds; raises `CalibrationError` if unusable.

        Computed once and remembered, so the pipeline can adopt them the moment
        the eye phase ends and `finish()` reports the same object later rather
        than a second computation of it.
        """
        if self._eye_result is None and self._eye_error is None:
            try:
                self._eye_result = self._eyes.finish()
            except CalibrationError as exc:
                self._eye_error = exc
        if self._eye_error is not None:
            raise self._eye_error
        assert self._eye_result is not None
        return self._eye_result

    def neutral(self) -> NeutralPose:
        """The neutral pose over the eye phase — complete once it has ended."""
        return NeutralPose.from_samples(self._yaws, self._pitches, self._eye_frames)

    def finish(self) -> PersonalCalibration:
        """Everything measured, each part falling back on its own."""
        try:
            eyes = self.finish_eyes()
            eyes_fallback = False
        except CalibrationError:
            eyes = Thresholds.fallback(self._signal)
            eyes_fallback = True
        mouth: MouthThresholds | None
        mouth_error: CalibrationError | None = None
        try:
            mouth = MouthThresholds.from_samples(
                self._closed, self._opened, self._settings)
        except CalibrationError as exc:
            mouth, mouth_error = None, exc
        neutral = self.neutral()
        return PersonalCalibration(
            eyes=eyes, mouth=mouth, neutral=neutral,
            eyes_fallback=eyes_fallback, mouth_fallback=mouth is None,
            pose_fallback=neutral.fallback, eyes_error=self._eye_error,
            mouth_error=mouth_error,
            mouth_frames=(len(self._closed), len(self._opened)))


def _finite(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64)
    return array[np.isfinite(array)]
