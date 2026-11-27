"""Head posture relative to the person's own neutral pose, and the head drop.

Until PLAN-10 the head pose was used for one thing: the validity gate in
`pose.py`, which stops a downward gaze from being counted as a closed eye. This
module reads the same angles for what they say about the person — which way
the head is turned, and whether it has sunk and stayed down.

    classifier = PostureClassifier(settings.posture)
    drops = HeadDropDetector(settings.posture)
    posture = classifier.update(pose, neutral)
    event = drops.update(posture, pose.pitch - neutral.pitch, timestamp)

## Five classes, relative to neutral

`dyaw = yaw - neutral.yaw`, `dpitch = pitch - neutral.pitch`. `TURNED_LEFT` /
`TURNED_RIGHT` from `|dyaw| >= turn_deg` (15°), `TILTED_DOWN` / `TILTED_UP`
from `|dpitch| >= tilt_deg` (12°), otherwise `STRAIGHT`; no pose is `UNKNOWN`.
When both axes are past their limit, the larger of `|dyaw|/turn_deg` and
`|dpitch|/tilt_deg` wins. A class is left only once its deviation has fallen
`hysteresis_deg` (3°) back inside the limit, so a head held at 15° ± 1° does
not flicker between two labels — the same reason the blink machine has two
thresholds.

Relative, because people sit at different heights relative to the camera: on
`recordings/headmove.mp4` the person looking straight at the screen reads
pitch -5° to -9° (the camera sits above the eyes), and an absolute threshold
would put that resting head half-way to "tilted down".

## Sign conventions — measured on `recordings/headmove.mp4`

**Left and right are anatomical** — the person's own left, like the eye labels.

* `yaw > 0` is the head turned to the person's **left**. Frame 668 of the clip
  reads yaw +56°: the face points towards the larger image x of the unmirrored
  frame, which is the person's left, and the nose tip sits 0.77 eye-spans to
  that side of the eye midpoint. Frame 829 is the mirror case: yaw -55°, nose
  0.95 eye-spans to the smaller x, the person's right. Over all 1393 frames
  with a pose the correlation of yaw with that nose offset is +0.90.
* `pitch > 0` is the head tilted **up**. Frame 299 reads pitch +6.5° at
  yaw -3°: the chin is lifted, and the nose tip has risen to 0.32 eye-spans
  below the eye line against 0.65 at the neutral frame 150 (pitch -9°). The
  clip holds no deliberate downward tilt at a small yaw, so "down" is pinned
  as the other end of the same axis, not by a frame of its own.

`tests/test_head_posture.py` re-derives both from the clip (skipped when it
is absent), so a sign cannot drift out of this docstring unnoticed. Both agree
with the conventions `pose.py` derives from a synthetic camera.

## The head drop — and whether it is a fatigue feature

A head drop is the head more than `HEAD_DROP_DEG` (15°) below neutral for at
least `head_drop_min_ms` (2 s). It is counted **once, at its end**, after
`head_drop_release_ms` (300 ms) back above the threshold — the shape of the
yawn machine, for the same reason: a drop has no duration until it is over,
and a head that sinks for ten seconds is one event, not ten.

The Aufgabe asks to investigate whether this is usable as a fatigue feature.
The argument, before PLAN-12 measures it:

* *For*: nodding off is a head that sinks slowly and stays down, and it is
  visible even when the eyes cannot be measured at all — the pose gate
  (`pose.py`, ±20° pitch) invalidates exactly the frames in which the head
  hangs, so from the eyes' point of view a sleeping person simply disappears.
  The head drop is the feature that sees what the gate hides.
* *Against*: reading a document on the desk, looking at a phone and typing
  while watching the keyboard all tip the head down by the same angle and for
  as long. Duration separates a glance (under a second) from a sustained drop,
  but it cannot separate a person reading for two minutes from one asleep for
  two minutes. On its own the head drop therefore says "the head is down",
  not "the person is tired"; combined with the eyes (PLAN-11) it is only
  meaningful where both agree, and a head that is down *while* the eyes are
  still open is the case that argues against drowsiness.

**Not pose-gated.** The detector is fed every frame with a pose, including
frames the gate invalidates — they are precisely the frames of a drop. A face
lost for longer than `blink.gap_bridge_ms` **interrupts** a drop without
counting it: how long the head was down is then unknown, and a count must not
rest on a guess.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Final

from blinkdetect.calibration import NeutralPose
from blinkdetect.config import PostureSettings
from blinkdetect.pose import HeadPose

_EPSILON_S: Final[float] = 1e-9
"""One nanosecond: makes the duration gates inclusive against the rounding of
differences of large `perf_counter()` values, exactly as in `blink.py`."""


class HeadPosture(Enum):
    """The five posture classes plus "no pose in this frame"."""

    STRAIGHT = "straight"
    TURNED_LEFT = "turned_left"
    TURNED_RIGHT = "turned_right"
    TILTED_DOWN = "tilted_down"
    TILTED_UP = "tilted_up"
    UNKNOWN = "unknown"

    @property
    def message_key(self) -> str:
        """The catalogue key naming this class. Tabulated, not built, so the
        keys are literals the catalogue's usage test can find."""
        return POSTURE_KEYS[self]


POSTURE_KEYS: Final[dict[HeadPosture, str]] = {
    HeadPosture.STRAIGHT: "posture.straight",
    HeadPosture.TURNED_LEFT: "posture.turned_left",
    HeadPosture.TURNED_RIGHT: "posture.turned_right",
    HeadPosture.TILTED_DOWN: "posture.tilted_down",
    HeadPosture.TILTED_UP: "posture.tilted_up",
    HeadPosture.UNKNOWN: "posture.unknown",
}

YAW_LEFT_SIGN: Final[float] = 1.0
"""`yaw > 0` is the person's left — measured, see the module docstring."""

PITCH_UP_SIGN: Final[float] = 1.0
"""`pitch > 0` is up — measured, see the module docstring."""

_TURNS: Final[frozenset[HeadPosture]] = frozenset({
    HeadPosture.TURNED_LEFT, HeadPosture.TURNED_RIGHT})
_TILTS: Final[frozenset[HeadPosture]] = frozenset({
    HeadPosture.TILTED_DOWN, HeadPosture.TILTED_UP})


def deviation(pose: HeadPose | None, neutral: NeutralPose) -> tuple[float, float] | None:
    """`(dyaw, dpitch)` of `pose` from `neutral`, or `None` without a pose."""
    if pose is None:
        return None
    dyaw = float(pose.yaw) - float(neutral.yaw)
    dpitch = float(pose.pitch) - float(neutral.pitch)
    if not (math.isfinite(dyaw) and math.isfinite(dpitch)):
        return None
    return dyaw, dpitch


class PostureClassifier:
    """Names the posture of each frame, with hysteresis between the classes."""

    def __init__(self, settings: PostureSettings | None = None) -> None:
        self._settings = settings if settings is not None else PostureSettings()
        self._current = HeadPosture.UNKNOWN

    @property
    def current(self) -> HeadPosture:
        return self._current

    def reset(self) -> None:
        self._current = HeadPosture.UNKNOWN

    def update(self, pose: HeadPose | None, neutral: NeutralPose) -> HeadPosture:
        """The posture of this frame. `None` pose → `UNKNOWN`."""
        offsets = deviation(pose, neutral)
        if offsets is None:
            self._current = HeadPosture.UNKNOWN
            return self._current
        self._current = self.classify(*offsets)
        return self._current

    def classify(self, dyaw: float, dpitch: float) -> HeadPosture:
        """The class for these deviations, given the class held so far."""
        candidate = self._enter(dyaw, dpitch)
        current = self._current
        if current in _TURNS or current in _TILTS:
            if self._holds(current, dyaw, dpitch):
                # Held — unless the *other* axis has crossed its own limit by
                # more. A head turned 16° that then drops 20° is tilted down.
                if (candidate not in (HeadPosture.STRAIGHT, current)
                        and self._score(candidate, dyaw, dpitch)
                        > self._score(current, dyaw, dpitch)):
                    return candidate
                return current
        return candidate

    # -- internals -----------------------------------------------------------

    def _enter(self, dyaw: float, dpitch: float) -> HeadPosture:
        turn = abs(dyaw) / self._settings.turn_deg
        tilt = abs(dpitch) / self._settings.tilt_deg
        if max(turn, tilt) < 1.0:
            return HeadPosture.STRAIGHT
        if turn >= tilt:
            return (HeadPosture.TURNED_LEFT if dyaw * YAW_LEFT_SIGN > 0.0
                    else HeadPosture.TURNED_RIGHT)
        return (HeadPosture.TILTED_UP if dpitch * PITCH_UP_SIGN > 0.0
                else HeadPosture.TILTED_DOWN)

    def _holds(self, posture: HeadPosture, dyaw: float, dpitch: float) -> bool:
        """Whether `posture` is still within its release margin."""
        margin = self._settings.hysteresis_deg
        if posture is HeadPosture.TURNED_LEFT:
            return dyaw * YAW_LEFT_SIGN >= self._settings.turn_deg - margin
        if posture is HeadPosture.TURNED_RIGHT:
            return -dyaw * YAW_LEFT_SIGN >= self._settings.turn_deg - margin
        if posture is HeadPosture.TILTED_UP:
            return dpitch * PITCH_UP_SIGN >= self._settings.tilt_deg - margin
        if posture is HeadPosture.TILTED_DOWN:
            return -dpitch * PITCH_UP_SIGN >= self._settings.tilt_deg - margin
        return False

    def _score(self, posture: HeadPosture, dyaw: float, dpitch: float) -> float:
        if posture in _TURNS:
            return abs(dyaw) / self._settings.turn_deg
        if posture in _TILTS:
            return abs(dpitch) / self._settings.tilt_deg
        return 0.0


@dataclass(frozen=True)
class HeadDropEvent:
    """One completed head drop.

    `max_pitch_deg` is the deepest point, in degrees **below** neutral — a
    positive number, so "20°" reads as what it is.
    """

    start: float
    end: float
    duration_ms: float
    max_pitch_deg: float


class HeadDropDetector:
    """A sustained head drop, counted once at its end. Reads no clock."""

    def __init__(self, settings: PostureSettings | None = None) -> None:
        self._settings = settings if settings is not None else PostureSettings()
        self._threshold_deg = float(self._settings.head_drop_deg)
        self.reset()

    # -- configuration -------------------------------------------------------

    @property
    def threshold_deg(self) -> float:
        return self._threshold_deg

    def set_threshold(self, degrees: float) -> None:
        """`HEAD_DROP_DEG` from the threshold panel; takes effect next frame."""
        self._threshold_deg = float(degrees)

    # -- state ---------------------------------------------------------------

    @property
    def active(self) -> bool:
        """Whether a drop is in progress (including its release wait)."""
        return self._start is not None

    @property
    def count(self) -> int:
        return self._count

    @property
    def last_event(self) -> HeadDropEvent | None:
        return self._last_event

    @property
    def duration_ms(self) -> float:
        """How long the drop in progress has lasted, `0.0` when there is none."""
        if self._start is None or self._last is None:
            return 0.0
        return max(0.0, (self._last - self._start) * 1000.0)

    # -- measurement ---------------------------------------------------------

    def update(
        self, posture: HeadPosture, dpitch: float | None, timestamp: float
    ) -> HeadDropEvent | None:
        """One frame. Returns the drop on the frame that completes it.

        A frame without a pose (`UNKNOWN`, or `dpitch` `None`) neither starts
        nor ends anything — a single failed fit is not a movement of the head.
        A face lost for longer than the pipeline can bridge is `interrupt()`.
        """
        moment = float(timestamp)
        if posture is HeadPosture.UNKNOWN or dpitch is None:
            return None
        value = float(dpitch)
        if not (math.isfinite(value) and math.isfinite(moment)):
            return None
        if self._last is not None and moment < self._last:
            return None
        self._last = moment

        below = -value * PITCH_UP_SIGN
        down = below >= self._threshold_deg
        if self._start is None:
            if down:
                self._start = moment
                self._deepest = below
                self._release = None
            return None

        if down:
            self._deepest = max(self._deepest, below)
            self._release = None
            return None
        if self._release is None:
            self._release = moment
            return None
        if moment - self._release < self._release_s:
            return None
        return self._finish()

    def interrupt(self) -> None:
        """The face was lost beyond the bridge: drop the episode uncounted."""
        self._start = None
        self._release = None
        self._deepest = 0.0

    def reset(self) -> None:
        self._count = 0
        self._last_event: HeadDropEvent | None = None
        self._start: float | None = None
        self._release: float | None = None
        self._last: float | None = None
        self._deepest = 0.0

    # -- internals -----------------------------------------------------------

    @property
    def _release_s(self) -> float:
        return self._settings.head_drop_release_ms / 1000.0 - _EPSILON_S

    def _finish(self) -> HeadDropEvent | None:
        """Closes the episode; an event only if it lasted `head_drop_min_ms`.

        The duration runs to the first frame back above the threshold, not to
        the frame that confirmed the release — the release wait is a
        confidence delay and must not be charged to the drop.
        """
        start, end = self._start, self._release
        deepest = self._deepest
        self.interrupt()
        assert start is not None and end is not None
        duration_ms = (end - start) * 1000.0
        if duration_ms < self._settings.head_drop_min_ms - _EPSILON_S * 1000.0:
            return None  # a glance at the keyboard, not a drop
        event = HeadDropEvent(start=start, end=end, duration_ms=duration_ms,
                              max_pitch_deg=deepest)
        self._count += 1
        self._last_event = event
        return event
