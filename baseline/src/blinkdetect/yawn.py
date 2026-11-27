"""Yawning: the mouth aspect ratio, and a machine that counts long openings.

A yawn is to the mouth what a long closure is to the eye — an opening that
lasts, as opposed to the short ones speech and laughter produce all the time.
The module is built the same way `blink.py` is, for the same reasons:

* **One number per frame, scale-free.** The mouth aspect ratio (MAR) is the
  mean of three vertical inner-lip distances over the distance between the
  mouth corners. Like the EAR it is a ratio of two lengths on the same face,
  so the distance to the camera cancels out.
* **Milliseconds, never frame counts.** Every gate is a duration against the
  timestamp the caller supplies; the detector reads no clock. A yawn lasts
  seconds, and "36 frames" would mean 1.2 s at 30 FPS and 3 s at 12.
* **A yawn is counted once, when it is over.** An opening has no duration
  until it ends, so the event is emitted on the frame that confirms the mouth
  has closed again. Holding the mouth open for ten seconds is one event, not
  ten; a dip below the threshold shorter than `close_confirm_ms` does not end
  it, so one yawn whose MAR flickers for a frame is not split into two.

The detector is fed **valid frames only** — the pipeline's rule for the eyes
applies to the mouth as well: a turned head foreshortens the mouth corners and
inflates the ratio. A gap the pipeline could not bridge is reported with
`interrupt()`, which drops an opening in progress: the part that was not seen
cannot be vouched for, and a yawn stitched together across a lost face is a
guess.

    detector = YawnDetector(settings.yawn)
    for mar, timestamp in stream:
        event = detector.update(mar, timestamp)
        if event is not None:
            ...

**Where the threshold comes from.** Since PLAN-10 the mouth threshold is
personal: the guided calibration measures a closed and a wide-open mouth and
places it between them (`calibration.MouthThresholds`), the threshold panel
may override it, and `thresholds.ThresholdSet` decides which of the two is in
force. The pipeline hands the result in through `set_threshold()`. The fixed
`YawnSettings.mar_threshold` is only the value a detector starts with — the
fallback for a mouth calibration that was refused, and for a detector used on
its own.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Final

import numpy as np

from blinkdetect.config import YawnSettings

MOUTH_LEFT_CORNER: Final[int] = 291
MOUTH_RIGHT_CORNER: Final[int] = 61
"""The two mouth corners — anatomical labels, the person's own left and right,
as everywhere in this project."""

MOUTH_PAIRS: Final[tuple[tuple[int, int], ...]] = (
    (82, 87),    # inner lip, right of centre: upper, lower
    (13, 14),    # inner lip, centre
    (312, 317),  # inner lip, left of centre
)
"""Upper and lower inner-lip points, one pair per vertical distance.

The *inner* lip contour, not the outer one: the outer lips have a thickness
that differs from person to person and would put a floor under the ratio of a
closed mouth. Measured on this project's nine recordings, the inner-lip MAR of
a closed mouth is 0.003-0.02."""

MOUTH_OUTLINE: Final[tuple[int, ...]] = (
    MOUTH_RIGHT_CORNER, 82, 13, 312, MOUTH_LEFT_CORNER, 317, 14, 87)
"""The eight points above in drawing order, for `overlay.py`."""

_EPSILON_S: Final[float] = 1e-9
"""One nanosecond. Makes the duration gates inclusive against the rounding of
differences of large `perf_counter()` values, exactly as in `blink.py`."""

_MIN_WIDTH_PX: Final[float] = 1e-6
"""Below this the mouth corners coincide and the ratio is undefined."""


def mouth_aspect_ratio(points: np.ndarray) -> float:
    """MAR of one face: mean inner-lip opening over mouth width.

    `points` is the landmark array of `FaceResult.points`, in pixels. Raises
    `ValueError` for an array that cannot hold the indices and returns `nan`
    for a degenerate face whose mouth corners coincide — the pipeline treats
    both exactly like a frame without a face.
    """
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError(f"expected an (N, 2) landmark array, got {array.shape}")
    needed = max(max(pair) for pair in MOUTH_PAIRS)
    if array.shape[0] <= max(needed, MOUTH_LEFT_CORNER):
        raise ValueError(f"landmark array too short: {array.shape[0]} points")

    def distance(first: int, second: int) -> float:
        return float(np.hypot(*(array[first, :2] - array[second, :2])))

    width = distance(MOUTH_RIGHT_CORNER, MOUTH_LEFT_CORNER)
    if width < _MIN_WIDTH_PX:
        return math.nan
    opening = sum(distance(upper, lower) for upper, lower in MOUTH_PAIRS)
    return opening / (len(MOUTH_PAIRS) * width)


class MouthState(Enum):
    """Where the mouth is, as far as the machine can tell.

    `CLOSING` is the waiting room in which a candidate end of an opening has to
    survive `close_confirm_ms` before it is believed.
    """

    CLOSED = "closed"
    OPEN = "open"
    CLOSING = "closing"

    @property
    def message_key(self) -> str:
        """The `i18n` key naming this state; the core never formats text."""
        return f"mouth.{self.value}"


@dataclass(frozen=True)
class YawnEvent:
    """One completed yawn: an opening that lasted at least `min_open_ms`."""

    start: float
    end: float
    duration_ms: float
    max_mar: float


class YawnDetector:
    """The state machine. Feed it one MAR value and one timestamp per frame."""

    def __init__(
        self,
        settings: YawnSettings | None = None,
        threshold: float | None = None,
    ) -> None:
        self._settings = settings if settings is not None else YawnSettings()
        self._threshold = float(
            self._settings.mar_threshold if threshold is None else threshold)
        self.reset()

    # -- configuration -------------------------------------------------------

    @property
    def threshold(self) -> float:
        """The MAR at or above which the mouth counts as open."""
        return self._threshold

    def set_threshold(self, value: float) -> None:
        """`ThresholdSet.value(YAWN_MAR)`: calibrated, typed in, or fixed.

        An opening in progress is judged against the new value from its next
        frame on; nothing already counted changes.
        """
        self._threshold = float(value)

    # -- state ---------------------------------------------------------------

    @property
    def settings(self) -> YawnSettings:
        return self._settings

    @property
    def state(self) -> MouthState:
        return self._state

    @property
    def is_open(self) -> bool:
        """Whether the mouth counts as open *now*.

        `CLOSING` is included for the same reason `blink.py` counts
        `REOPENING` as closed: the machine may still revoke the end of the
        opening, and the label must not flicker at exactly that moment.
        """
        return self._state is not MouthState.CLOSED

    @property
    def yawn_count(self) -> int:
        return self._yawn_count

    @property
    def last_event(self) -> YawnEvent | None:
        return self._last_event

    @property
    def last_yawn_duration_ms(self) -> float | None:
        return None if self._last_event is None else self._last_event.duration_ms

    @property
    def open_duration_ms(self) -> float:
        """How long the opening in progress has lasted, `0.0` when closed."""
        if self._state is MouthState.CLOSED:
            return 0.0
        return max(0.0, (self._last_timestamp - self._start) * 1000.0)

    # -- measurement ---------------------------------------------------------

    def update(self, mar: float, timestamp: float) -> YawnEvent | None:
        """One valid frame. Returns the yawn on the frame that completes it.

        A non-finite MAR and a timestamp older than the last one are ignored,
        as in every other state machine of this project.
        """
        value = float(mar)
        moment = float(timestamp)
        if not math.isfinite(value) or not math.isfinite(moment):
            return None
        if self._last_timestamp is not None and moment < self._last_timestamp:
            return None
        self._last_timestamp = moment

        is_open = value >= self._threshold

        if self._state is MouthState.CLOSED:
            if is_open:
                self._state = MouthState.OPEN
                self._start = moment
                self._max_mar = value
            return None

        if is_open:
            # Still open, or open again after a dip too short to end it.
            self._state = MouthState.OPEN
            self._max_mar = max(self._max_mar, value)
            return None

        if self._state is MouthState.OPEN:
            self._state = MouthState.CLOSING
            self._close_start = moment
            return None

        # CLOSING, and still below the threshold.
        if moment - self._close_start < self._close_confirm_s:
            return None
        return self._finish()

    def interrupt(self) -> None:
        """The face was lost for longer than the pipeline can bridge.

        An opening in progress is dropped rather than completed: how long it
        lasted is unknown, and counting it would count a guess. A closed mouth
        is unaffected.
        """
        self._state = MouthState.CLOSED
        self._max_mar = 0.0

    def reset(self) -> None:
        """Clears the count and any opening in progress."""
        self._state = MouthState.CLOSED
        self._yawn_count = 0
        self._last_event: YawnEvent | None = None
        self._last_timestamp: float | None = None
        self._start = 0.0
        self._close_start = 0.0
        self._max_mar = 0.0

    # -- internals -----------------------------------------------------------

    @property
    def _close_confirm_s(self) -> float:
        return self._settings.close_confirm_ms / 1000.0 - _EPSILON_S

    def _finish(self) -> YawnEvent | None:
        """Closes the opening off; a yawn only if it lasted long enough.

        The duration runs to the first frame back below the threshold, not to
        the frame on which the close was confirmed — `close_confirm_ms` is a
        confidence delay and must not be charged to the yawn.
        """
        duration_ms = (self._close_start - self._start) * 1000.0
        self._state = MouthState.CLOSED
        max_mar = self._max_mar
        self._max_mar = 0.0
        if duration_ms < self._settings.min_open_ms - _EPSILON_S * 1000.0:
            return None  # speech, a laugh: an opening, not a yawn
        event = YawnEvent(
            start=self._start, end=self._close_start,
            duration_ms=duration_ms, max_mar=max_mar)
        self._yawn_count += 1
        self._last_event = event
        return event
