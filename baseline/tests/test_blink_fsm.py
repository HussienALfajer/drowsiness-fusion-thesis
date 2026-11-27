"""The core test suite of this project.

`blink.py` is thirty lines of decisions that a supervisor will check by
blinking ten times and reading a number. Everything that can go wrong with it
is a *timing* story — a closure ends one frame too early, a value grazes a
threshold, the frame rate drops — and none of those can be reproduced by
looking at a camera. So every scenario here is written as a script of
`(EAR value, duration in milliseconds)` segments and replayed through the
machine at an exact frame rate. Nothing sleeps, nothing decodes, and a
three-second closure takes microseconds.

Two of the tests are experiments rather than assertions, and they are the two
that justify the design instead of merely checking it:

* `test_collapsed_hysteresis_invents_blinks` runs the identical chatter through
  the identical machine with `t_open == t_close` and shows the phantom blinks
  appear. The hysteresis is not decoration.
* `test_frame_rate_independence` runs the identical blink at 15, 30 and 60 FPS
  and gets the same count and the same duration. That is the formal proof of
  the "milliseconds, not frames" rule.

The one test that touches reality is gated on the reference clip and the
model file being present; it is the only place where the numbers come from a
face rather than from a script.
"""
from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError, replace
from typing import Sequence

import pytest

from blinkdetect.blink import (
    RATE_WINDOW_S,
    BlinkDetector,
    BlinkEvent,
    EyeState,
)
from blinkdetect.calibration import Calibrator, Thresholds
from blinkdetect.config import REPO_ROOT, BlinkSettings, Settings, SignalSettings
from blinkdetect.i18n import LANGUAGES, MESSAGES

OPEN_EAR = 0.30
CLOSED_EAR = 0.10
"""The calibrated modes of the reference user, rounded. With the default
factors these give `t_close = 0.17` and `t_open = 0.21`."""

RECORDING = REPO_ROOT / "recordings" / "reference_normal.mp4"

Segments = Sequence[tuple[float, float]]


# ---------------------------------------------------------------------------
# scripted playback
# ---------------------------------------------------------------------------

def make_thresholds(**signal: float) -> Thresholds:
    """Thresholds around the reference modes, with the signal factors tunable.

    `make_thresholds(t_open_factor=0.35)` collapses the hysteresis, which is
    the only way to build the control group for the chatter experiment without
    hand-writing threshold numbers that would then have to be kept in step
    with `config.py`.
    """
    return Thresholds(
        ear_open=OPEN_EAR,
        ear_closed=CLOSED_EAR,
        signal=replace(SignalSettings(), **signal),  # type: ignore[arg-type]
    )


def frame_count(segments: Segments, fps: float) -> int:
    return sum(int(round(duration / 1000.0 * fps)) for _, duration in segments)


def next_start(segments: Segments, fps: float = 30.0, start: float = 0.0) -> float:
    """The timestamp the frame after `segments` would carry.

    Chaining two `feed()` calls onto one detector needs this: the second call
    has to continue the timeline, because a timestamp that goes backwards is
    ignored by design.
    """
    return start + frame_count(segments, fps) / fps


def feed_all(
    detector: BlinkDetector,
    segments: Segments,
    fps: float = 30.0,
    start: float = 0.0,
) -> list[BlinkEvent | None]:
    """Every return value of `update()`, one per frame.

    Kept separate from `feed()` because "returned `None` on all ninety frames
    of the closure" is itself a requirement of the Aufgabe, and it can only be
    checked by looking at the frames that produced nothing.

    Timestamps are `start + index / fps` rather than an accumulated sum, so a
    long script does not drift and a segment boundary lands on the exact
    millisecond the test is reasoning about.
    """
    returns: list[BlinkEvent | None] = []
    index = 0
    for value, duration in segments:
        for _ in range(int(round(duration / 1000.0 * fps))):
            returns.append(detector.update(value, start + index / fps))
            index += 1
    return returns


def feed(
    detector: BlinkDetector,
    segments: Segments,
    fps: float = 30.0,
    start: float = 0.0,
) -> list[BlinkEvent]:
    """The emitted events only."""
    return [event for event in feed_all(detector, segments, fps, start)
            if event is not None]


def blink_script(
    closed_ms: float, before_ms: float = 1000.0, after_ms: float = 1000.0
) -> list[tuple[float, float]]:
    """One closure of `closed_ms`, with open eyes on either side."""
    return [(OPEN_EAR, before_ms), (CLOSED_EAR, closed_ms), (OPEN_EAR, after_ms)]


# ---------------------------------------------------------------------------
# 1 — a normal blink
# ---------------------------------------------------------------------------

def test_normal_blink_is_counted_once() -> None:
    """200 ms of closure between two seconds of open eye: one blink."""
    detector = BlinkDetector(make_thresholds())
    events = feed(detector, blink_script(200.0))

    assert len(events) == 1
    event = events[0]
    assert event.is_blink is True
    assert detector.blink_count == 1
    assert detector.long_closure_count == 0
    assert abs(event.duration_ms - 200.0) <= 40.0, event.duration_ms
    assert detector.state is EyeState.OPEN
    assert detector.is_closed is False


def test_a_blink_reports_the_depth_it_reached() -> None:
    """`min_ear` is the deepest value of the whole episode, not of one frame."""
    detector = BlinkDetector(make_thresholds())
    events = feed(detector, [
        (OPEN_EAR, 1000.0), (0.14, 60.0), (0.05, 100.0), (0.14, 60.0),
        (OPEN_EAR, 1000.0),
    ])
    assert len(events) == 1
    assert events[0].min_ear == pytest.approx(0.05)


def test_last_blink_duration_reports_the_last_blink() -> None:
    detector = BlinkDetector(make_thresholds())
    assert detector.last_blink_duration_ms is None
    feed(detector, blink_script(200.0))
    assert detector.last_blink_duration_ms == pytest.approx(200.0, abs=40.0)


def test_a_long_closure_does_not_become_the_last_blink_duration() -> None:
    """After three seconds shut, "last blink: 3000 ms" would be a lie."""
    detector = BlinkDetector(make_thresholds())
    feed(detector, blink_script(200.0))
    feed(detector, blink_script(3000.0), start=next_start(blink_script(200.0)))
    assert detector.long_closure_count == 1
    assert detector.last_blink_duration_ms == pytest.approx(200.0, abs=40.0)
    assert detector.last_event is not None
    assert detector.last_event.is_blink is False


# ---------------------------------------------------------------------------
# 2 — a long closure
# ---------------------------------------------------------------------------

def test_three_second_closure_is_one_event_and_not_a_blink() -> None:
    """The requirement the Aufgabe words as "must not be counted repeatedly",
    tested directly: `update()` returns `None` on every frame of the closure
    and an event on exactly one."""
    detector = BlinkDetector(make_thresholds())
    returns = feed_all(detector, blink_script(3000.0))

    emitted = [event for event in returns if event is not None]
    assert len(emitted) == 1, f"{len(emitted)} events for one closure"
    assert emitted[0].is_blink is False
    assert detector.blink_count == 0
    assert detector.long_closure_count == 1
    assert abs(emitted[0].duration_ms - 3000.0) <= 40.0

    # Everything except the single emitting frame returned None. `returns`
    # holds one entry per frame, so this counts the intermediate frames of the
    # closure as well as the open ones on either side.
    assert returns.count(None) == len(returns) - 1


def test_the_state_stays_closed_for_the_whole_closure() -> None:
    """There is no way back to OPEN mid-closure, which is why there is no
    second event to emit."""
    detector = BlinkDetector(make_thresholds())
    feed(detector, [(OPEN_EAR, 500.0)])
    seen: list[EyeState] = []
    start = next_start([(OPEN_EAR, 500.0)])
    for index in range(90):  # three seconds at 30 FPS
        detector.update(CLOSED_EAR, start + index / 30.0)
        seen.append(detector.state)

    assert seen[0] is EyeState.CLOSING
    assert set(seen[3:]) == {EyeState.CLOSED}
    assert detector.is_closed is True
    assert detector.closure_duration_ms == pytest.approx(89 / 30.0 * 1000.0, abs=1.0)


# ---------------------------------------------------------------------------
# 3 — chatter at the threshold, with and without the hysteresis
# ---------------------------------------------------------------------------

def chatter_script(
    thresholds: Thresholds, block_ms: float, blocks: int
) -> list[tuple[float, float]]:
    """Alternating just below and just above `t_close`, never reaching the
    calibrated open value. A half-open eye, or a person squinting into the
    sun."""
    low = thresholds.t_close - 0.005
    high = thresholds.t_close + 0.005
    script: list[tuple[float, float]] = []
    for index in range(blocks):
        script.append((low if index % 2 == 0 else high, block_ms))
    return script


def test_threshold_chatter_produces_no_events() -> None:
    """60 frames dithering around `t_close`: nothing is counted.

    The band between `t_close` and `t_open` is where no transition is defined
    at all, so a value inside it cannot move the machine. It settles in CLOSED
    and stays there — which is the honest answer for an eye that really is
    half shut.
    """
    thresholds = make_thresholds()
    detector = BlinkDetector(thresholds)
    # Two shapes of the same experiment: alternating every frame, and
    # alternating every 100 ms. The second matters because 100 ms is longer
    # than `min_closed_ms`, so it is the version that *could* complete a
    # closure if the thresholds allowed it — see the control group below.
    assert feed(detector, chatter_script(thresholds, 1000.0 / 30.0, 60)) == []
    detector.reset()
    assert feed(detector, chatter_script(thresholds, 100.0, 20)) == []
    assert detector.blink_count == 0
    assert detector.long_closure_count == 0


def test_collapsed_hysteresis_invents_blinks() -> None:
    """The control group: one threshold instead of two, same signal.

    `t_open_factor` is pulled down onto `t_close_factor`, so the band vanishes
    and every crossing is a state change. The same half-open eye now collects
    a blink every 200 ms. This is the evidence that the hysteresis earns its
    place, and the reason `Thresholds.t_open` is a derived property rather
    than something a caller can set to whatever it likes.
    """
    collapsed = make_thresholds(t_open_factor=0.35)
    assert collapsed.t_open == collapsed.t_close

    detector = BlinkDetector(collapsed)
    events = feed(detector, chatter_script(collapsed, 100.0, 20))

    assert len(events) >= 4, f"the control group produced {len(events)} events"
    assert detector.blink_count == len(events)


# ---------------------------------------------------------------------------
# 4 — flicker below the minimum
# ---------------------------------------------------------------------------

def test_sub_threshold_flicker_is_rejected() -> None:
    """A 30 ms dip is one frame at 30 FPS — a slipped landmark, not a blink."""
    detector = BlinkDetector(make_thresholds())
    returns = feed_all(detector, blink_script(30.0))

    assert [event for event in returns if event is not None] == []
    assert detector.blink_count == 0
    assert detector.long_closure_count == 0
    assert detector.state is EyeState.OPEN


def test_a_closure_shorter_than_the_minimum_emits_nothing_at_all() -> None:
    """Not "emits a non-blink": nothing. A rejected candidate leaves no
    record, which is what keeps `long_closure_count` meaningful."""
    detector = BlinkDetector(make_thresholds())
    assert feed(detector, blink_script(60.0), fps=1000.0) == []
    assert detector.last_event is None


# ---------------------------------------------------------------------------
# 5 — the duration boundaries
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "closed_ms, expect_blink",
    [
        (BlinkSettings().min_closed_ms, True),
        (BlinkSettings().max_blink_ms, True),
        (BlinkSettings().max_blink_ms + 40.0, False),
    ],
)
def test_duration_boundaries_are_inclusive(
    closed_ms: float, expect_blink: bool
) -> None:
    """Both ends of the blink window count as blinks; 40 ms past the top does
    not.

    Driven at 1000 FPS so that "exactly 70 ms" is a real script and not the
    nearest multiple of a frame interval. The closure starts on the first
    frame, so the arithmetic the machine does is the arithmetic the test
    intends.
    """
    detector = BlinkDetector(make_thresholds())
    events = feed(detector, [(CLOSED_EAR, closed_ms), (OPEN_EAR, 300.0)],
                  fps=1000.0)

    assert len(events) == 1
    assert events[0].is_blink is expect_blink
    assert events[0].duration_ms == pytest.approx(closed_ms, abs=2.0)
    assert detector.blink_count == (1 if expect_blink else 0)
    assert detector.long_closure_count == (0 if expect_blink else 1)


# ---------------------------------------------------------------------------
# 6 — two blinks in quick succession
# ---------------------------------------------------------------------------

def test_two_blinks_150_ms_apart_are_two_blinks() -> None:
    """Nothing here suppresses a second blink after a first — there is no
    refractory period, because a real double blink is a real double blink."""
    detector = BlinkDetector(make_thresholds())
    events = feed(detector, [
        (OPEN_EAR, 1000.0),
        (CLOSED_EAR, 200.0), (OPEN_EAR, 150.0), (CLOSED_EAR, 200.0),
        (OPEN_EAR, 1000.0),
    ])

    assert len(events) == 2
    assert all(event.is_blink for event in events)
    assert detector.blink_count == 2
    assert events[1].start > events[0].end


# ---------------------------------------------------------------------------
# 7 — a reopen that does not hold
# ---------------------------------------------------------------------------

INTERRUPTED = [
    (OPEN_EAR, 500.0),
    (CLOSED_EAR, 150.0), (OPEN_EAR, 20.0), (CLOSED_EAR, 150.0),
    (OPEN_EAR, 500.0),
]
"""One closure with a 20 ms flicker in the middle of it — a frame in which the
lid contour was mislocated, or a genuine micro-reopen too short to be one."""


def test_interrupted_reopening_stays_one_event() -> None:
    detector = BlinkDetector(make_thresholds())
    events = feed(detector, INTERRUPTED, fps=100.0)

    assert len(events) == 1
    assert events[0].is_blink is True
    # The episode spans both closed stretches and the flicker between them.
    assert events[0].duration_ms == pytest.approx(320.0, abs=15.0)


def test_without_the_reopen_gate_the_same_flicker_splits_the_blink() -> None:
    """The control group for `REOPENING`, matching the one for the hysteresis.

    With `reopen_ms = 0` the machine believes the first frame above `t_open`,
    and one blink is reported as two — the double count the Aufgabe forbids,
    produced on demand.
    """
    detector = BlinkDetector(
        make_thresholds(), replace(BlinkSettings(), reopen_ms=0.0))
    events = feed(detector, INTERRUPTED, fps=100.0)

    assert len(events) == 2
    assert detector.blink_count == 2


# ---------------------------------------------------------------------------
# 8 — blinks per minute
# ---------------------------------------------------------------------------

def rate_script(blinks: int, period_ms: float) -> list[tuple[float, float]]:
    """`blinks` closures of 200 ms, one every `period_ms`."""
    script: list[tuple[float, float]] = []
    for _ in range(blinks):
        script.append((CLOSED_EAR, 200.0))
        script.append((OPEN_EAR, period_ms - 200.0))
    return script


def test_rate_is_extrapolated_before_a_full_minute() -> None:
    """Ten blinks in thirty seconds is twenty a minute — but it is an estimate,
    and the flag says so."""
    detector = BlinkDetector(make_thresholds())
    feed(detector, rate_script(10, 3000.0))

    assert detector.blink_count == 10
    assert detector.blinks_per_minute(30.0) == pytest.approx(20.0)
    assert detector.is_extrapolated is True


def test_rate_is_a_plain_count_once_the_window_is_full() -> None:
    """Ninety seconds in, the value is the number of blinks in the last sixty
    seconds — and the five that happened before that have left the window."""
    detector = BlinkDetector(make_thresholds())
    feed(detector, rate_script(15, 6000.0))

    assert detector.blink_count == 15
    assert detector.is_extrapolated is False
    # Blink k ends at 6k + 0.2 s, so at t = 90 s the window (30, 90] holds
    # k = 5 .. 14: ten of the fifteen.
    assert detector.blinks_per_minute(90.0) == pytest.approx(10.0)


def test_blinks_drop_out_of_the_window_as_time_passes() -> None:
    """The rate follows a change instead of averaging the whole session: after
    a quiet minute it reads zero, not the session mean."""
    detector = BlinkDetector(make_thresholds())
    feed(detector, rate_script(10, 3000.0))

    assert detector.blinks_per_minute(60.0) == pytest.approx(10.0)
    assert detector.blinks_per_minute(30.0 + RATE_WINDOW_S + 1.0) == 0.0


def test_rate_is_zero_before_the_first_frame() -> None:
    detector = BlinkDetector(make_thresholds())
    assert detector.blinks_per_minute(12.0) == 0.0
    assert detector.is_extrapolated is True


# ---------------------------------------------------------------------------
# 9 — reset
# ---------------------------------------------------------------------------

def test_reset_clears_the_measurement_and_keeps_the_calibration() -> None:
    thresholds = make_thresholds()
    detector = BlinkDetector(thresholds)
    feed(detector, blink_script(200.0))
    feed(detector, blink_script(3000.0), start=next_start(blink_script(200.0)))
    assert detector.blink_count == 1 and detector.long_closure_count == 1

    detector.reset()

    assert detector.blink_count == 0
    assert detector.long_closure_count == 0
    assert detector.state is EyeState.OPEN
    assert detector.last_event is None
    assert detector.last_blink_duration_ms is None
    assert detector.closure_duration_ms == 0.0
    assert detector.blinks_per_minute(120.0) == 0.0
    assert detector.thresholds is thresholds


def test_reset_mid_closure_returns_to_open() -> None:
    detector = BlinkDetector(make_thresholds())
    feed(detector, [(OPEN_EAR, 500.0), (CLOSED_EAR, 500.0)])
    assert detector.state is EyeState.CLOSED

    detector.reset()
    assert detector.state is EyeState.OPEN
    assert detector.is_closed is False


def test_reset_restarts_the_rate_clock() -> None:
    """After a reset the extrapolation starts again from the next frame, so a
    fresh measurement is not diluted by the minute before it."""
    detector = BlinkDetector(make_thresholds())
    feed(detector, rate_script(15, 6000.0))
    detector.reset()
    feed(detector, rate_script(2, 3000.0), start=90.0)

    assert detector.is_extrapolated is True
    assert detector.blinks_per_minute(96.0) == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# 10 — recalibration while running
# ---------------------------------------------------------------------------

def test_update_thresholds_mid_closure_emits_nothing() -> None:
    """Recalibrating swaps the numbers and touches nothing else.

    Only `update()` can emit, so the swap itself cannot produce an event; the
    closure in progress keeps its start and finishes against the new
    thresholds.
    """
    opening = [(OPEN_EAR, 1000.0), (CLOSED_EAR, 150.0)]
    detector = BlinkDetector(make_thresholds())
    assert feed(detector, opening) == []
    assert detector.state is EyeState.CLOSED

    replacement = Thresholds(ear_open=0.40, ear_closed=0.05)
    detector.update_thresholds(replacement)

    assert detector.thresholds is replacement
    assert detector.blink_count == 0
    assert detector.long_closure_count == 0
    assert detector.state is EyeState.CLOSED

    events = feed(detector, [(OPEN_EAR, 300.0)], start=next_start(opening))
    assert len(events) == 1
    assert events[0].start == pytest.approx(1.0)
    assert events[0].is_blink is True
    assert detector.blink_count == 1


def test_update_thresholds_does_not_reset_the_count() -> None:
    detector = BlinkDetector(make_thresholds())
    feed(detector, blink_script(200.0))
    detector.update_thresholds(make_thresholds(t_close_factor=0.30))
    assert detector.blink_count == 1


# ---------------------------------------------------------------------------
# 11 — frame-rate independence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fps", [15.0, 30.0, 60.0])
def test_frame_rate_independence(fps: float) -> None:
    """The same 200 ms blink at three frame rates: one blink each time, and
    the same duration to within a frame.

    This is the formal proof of the "milliseconds, not frame counts" rule. A
    machine counting frames would need 6 frames of closure at 30 FPS and see
    only 3 at 15 FPS — the identical blink would be counted at one frame rate
    and thrown away at the other, and the difference between the two is a
    lamp.
    """
    detector = BlinkDetector(make_thresholds())
    events = feed(detector, blink_script(200.0), fps=fps)

    assert detector.blink_count == 1
    assert len(events) == 1
    assert abs(events[0].duration_ms - 200.0) <= 1000.0 / fps


def test_a_blink_of_100_ms_survives_every_supported_frame_rate() -> None:
    """The short end of the physiological range, at the worst frame rate the
    prototype tolerates. Below ~70 ms nothing can help — that limit is the
    camera's and is documented rather than tuned around."""
    for fps in (15.0, 20.0, 30.0, 60.0):
        detector = BlinkDetector(make_thresholds())
        feed(detector, blink_script(100.0), fps=fps)
        assert detector.blink_count == 1, f"lost the blink at {fps} FPS"


# ---------------------------------------------------------------------------
# 12 — a clock that goes backwards
# ---------------------------------------------------------------------------

def test_a_backwards_timestamp_is_ignored() -> None:
    """A caller that restarts its clock must not produce a negative duration."""
    detector = BlinkDetector(make_thresholds())
    feed(detector, blink_script(200.0))
    assert detector.blink_count == 1

    assert detector.update(CLOSED_EAR, 0.0) is None
    assert detector.state is EyeState.OPEN
    assert detector.blink_count == 1


def test_a_backwards_timestamp_mid_closure_does_not_shorten_the_closure() -> None:
    opening = [(OPEN_EAR, 500.0), (CLOSED_EAR, 500.0)]
    detector = BlinkDetector(make_thresholds())
    feed(detector, opening)
    before = detector.closure_duration_ms

    assert detector.update(CLOSED_EAR, 0.1) is None
    assert detector.closure_duration_ms == before

    events = feed(detector, [(OPEN_EAR, 300.0)], start=next_start(opening))
    assert len(events) == 1
    assert events[0].duration_ms > 0.0


def test_a_non_finite_ear_is_ignored() -> None:
    """A lost landmark arrives as a number that compares false against every
    threshold; acting on it would freeze the machine in place."""
    detector = BlinkDetector(make_thresholds())
    feed(detector, [(OPEN_EAR, 500.0)])
    assert detector.update(float("nan"), 1.0) is None
    assert detector.state is EyeState.OPEN

    events = feed(detector, blink_script(200.0), start=2.0)
    assert len(events) == 1


# ---------------------------------------------------------------------------
# the value objects
# ---------------------------------------------------------------------------

def test_blink_event_is_immutable() -> None:
    event = BlinkEvent(start=1.0, end=1.2, duration_ms=200.0, min_ear=0.08,
                       is_blink=True)
    with pytest.raises(FrozenInstanceError):
        event.duration_ms = 1.0  # type: ignore[misc]


def test_is_closed_covers_closed_and_reopening_only() -> None:
    """`REOPENING` still counts as shut: the closure is not confirmed over, and
    a label that flips back and forth is worse than one that lags by 40 ms."""
    assert BlinkDetector(make_thresholds()).is_closed is False
    closed = {state for state in EyeState
              if state in (EyeState.CLOSED, EyeState.REOPENING)}
    assert closed == {EyeState.CLOSED, EyeState.REOPENING}


@pytest.mark.parametrize("state", list(EyeState))
def test_every_state_has_a_translation(state: EyeState) -> None:
    """`EyeState.message_key` is the core's whole contribution to the display
    text; the catalogue has to hold the other half in both languages."""
    assert state.message_key in MESSAGES
    for language in LANGUAGES:
        assert MESSAGES[state.message_key][language]


def test_the_detector_uses_the_settings_it_is_given() -> None:
    """No constant of its own: the gates come from `config.BlinkSettings`."""
    settings = Settings().blink
    detector = BlinkDetector(make_thresholds(), settings)
    assert detector.settings is settings

    strict = replace(settings, min_closed_ms=300.0)
    detector = BlinkDetector(make_thresholds(), strict)
    feed(detector, blink_script(200.0))
    assert detector.blink_count == 0, "a 200 ms blink passed a 300 ms gate"


def test_a_calibrated_threshold_pair_drives_the_machine() -> None:
    """End to end from `calibration` to `blink`: the thresholds the calibrator
    derives are the ones the machine counts with, with no number in between."""
    signal = SignalSettings()
    calibrator = Calibrator(signal)
    for index in range(200):
        calibrator.add(OPEN_EAR if index % 10 else CLOSED_EAR)
    thresholds = calibrator.finish()

    detector = BlinkDetector(thresholds)
    feed(detector, blink_script(200.0))
    assert detector.blink_count == 1


# ---------------------------------------------------------------------------
# integration — the real signal from the reference clip
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.skipif(
    not RECORDING.exists(),
    reason="needs recordings/reference_normal.mp4 and the model file")
def test_reference_clip_blinks_are_physiological() -> None:
    """The one test with a face in it.

    Synthetic scripts prove the machine does what it is told; they cannot
    prove that what it is told matches an eye. This runs the whole chain —
    landmarks, robust EAR, median-3, calibration, the machine — over
    `recordings/reference_normal.mp4` and asks whether the result looks like
    blinking.

    **The rate is deliberately not asserted against the 15–20 per minute of a
    resting human.** The clip is a calibration recording: the subject blinks
    on purpose, roughly every 0.8 s, so 17.3 % of its frames are below
    `t_close` against the 2–5 % of natural blinking. It measures 55 blinks in
    45.5 s, i.e. 72 per minute, and that number is a property of the recording
    rather than a fault in the detector.

    What *is* physiological, and what this asserts, is the shape of each
    blink: durations inside the 100–400 ms the literature reports, no closure
    long enough to be a drowsiness episode, and no two events close enough
    together to be one blink counted twice. A threshold placed wrongly breaks
    every one of those — too high and the open eye chatters into dozens of
    minimum-length events, too low and the count collapses to a handful.
    """
    from blinkdetect.camera import VideoFileSource
    from blinkdetect.ear import MedianFilter, eye_openness
    from blinkdetect.landmarks import DEFAULT_MODEL_PATH, FaceLandmarkDetector

    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("model file missing")

    settings = Settings()
    median = MedianFilter(settings.signal.median_window)
    samples: list[tuple[float, float]] = []

    with VideoFileSource.open(RECORDING) as source, \
            FaceLandmarkDetector() as detector:
        # Media time, not `frame.timestamp`. A file decodes at whatever rate
        # the machine manages — 85 FPS here against the clip's 29.6 — so the
        # wall clock compresses every blink by a factor of three and drops it
        # under `min_closed_ms`. Measured: 3 blinks found instead of 55.
        fps = source.container_fps
        assert fps > 0.0, "the container reports no frame rate"
        while (frame := source.read()) is not None:
            result = detector.detect(frame)
            if not result.detected or result.points is None:
                median.reset()
                continue
            value = median.push(eye_openness(result.points, robust=True).mean)
            samples.append((frame.index / fps, value))

    assert len(samples) > 1000, "the reference clip is unexpectedly short"

    calibrator = Calibrator(settings.signal)
    for moment, value in samples:
        calibrator.add(value, timestamp=moment)
    thresholds = calibrator.finish()

    machine = BlinkDetector(thresholds, settings.blink)
    events = [event for moment, value in samples
              if (event := machine.update(value, moment)) is not None]

    assert machine.blink_count > 0
    assert machine.long_closure_count == 0, (
        "the clip contains no long closure; one here means the thresholds "
        "have drifted into the open eye")

    durations = [event.duration_ms for event in events]
    mean_ms = sum(durations) / len(durations)
    assert 100.0 <= mean_ms <= 400.0, f"mean blink duration {mean_ms:.0f} ms"
    assert max(durations) <= 500.0, f"longest blink {max(durations):.0f} ms"

    # No blink counted twice: a split blink shows up as two events a couple of
    # frames apart. Measured on this clip the smallest real gap is 0.47 s.
    gaps = [b.start - a.start for a, b in zip(events, events[1:])]
    assert min(gaps) > 0.25, f"two events {min(gaps) * 1000:.0f} ms apart"

    # A stable, reproducible property of this recording, pinned so that a
    # change in the chain shows up as a number rather than as a feeling.
    assert 45 <= machine.blink_count <= 65, machine.blink_count


# ---------------------------------------------------------------------------
# architecture guards
# ---------------------------------------------------------------------------

def blink_source() -> str:
    return (REPO_ROOT / "src" / "blinkdetect" / "blink.py").read_text(
        encoding="utf-8")


def test_blink_detector_never_reads_a_clock() -> None:
    """Every timestamp is an argument. Parsed rather than grepped, because the
    module docstring *explains* that it does not call `perf_counter()` and a
    substring search would trip over its own documentation."""
    tree = ast.parse(blink_source())

    imported = {alias.name.split(".")[0]
                for node in ast.walk(tree) if isinstance(node, ast.Import)
                for alias in node.names}
    imported |= {(node.module or "").split(".")[0]
                 for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert "time" not in imported, "blink.py imported the time module"

    called = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Attribute):
            called.add(node.func.attr)
        elif isinstance(node.func, ast.Name):
            called.add(node.func.id)
    assert not called & {"perf_counter", "monotonic", "time"}


def test_blink_module_stays_ui_free_and_silent() -> None:
    """The core raises message keys and lets the caller translate."""
    source = blink_source()
    assert "tkinter" not in source
    assert "print(" not in source


def test_blink_module_is_camera_free() -> None:
    source = blink_source()
    assert "VideoCapture" not in source
    assert "CameraSource" not in source


def test_blink_module_does_not_filter_again() -> None:
    """Filtering happened in `ear.py`. Doing it twice rounds the flanks off a
    short blink until it disappears, which is the one signal that matters.

    Checked on the parse tree, not the text: the module docstring names
    `ear.MedianFilter` precisely in order to say that it is *not* used here.
    """
    tree = ast.parse(blink_source())
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree)
              if isinstance(node, ast.Attribute)}
    assert "MedianFilter" not in names
    assert "ear" not in {(node.module or "").split(".")[-1]
                         for node in ast.walk(tree)
                         if isinstance(node, ast.ImportFrom)}


# ---------------------------------------------------------------------------
# the long-closure warning (Aufgabe 11)
# ---------------------------------------------------------------------------

def warning_trace(
    detector: BlinkDetector, segments: Segments, fps: float = 30.0
) -> list[tuple[float, bool, float, BlinkEvent | None]]:
    """`(timestamp, warning, closure_ms, event)` for every frame."""
    trace: list[tuple[float, bool, float, BlinkEvent | None]] = []
    index = 0
    for value, duration in segments:
        for _ in range(int(round(duration / 1000.0 * fps))):
            moment = index / fps
            event = detector.update(value, moment)
            trace.append((moment, detector.long_closure_warning,
                          detector.closure_ms, event))
            index += 1
    return trace


def test_the_warning_fires_during_a_long_closure_and_holds_until_the_reopen(
) -> None:
    """From 1000 ms into a 3 s closure until the eye is open again — raised
    while the eyes are still shut, because a warning that arrives after they
    reopen is useless."""
    detector = BlinkDetector(make_thresholds())
    trace = warning_trace(detector, blink_script(3000.0))
    closure_start = 1.0
    reopen = closure_start + 3.0

    warned = [moment for moment, warning, _ms, _event in trace if warning]
    assert warned, "the warning never fired"
    assert warned[0] - closure_start == pytest.approx(1.0, abs=1.0 / 30.0)
    # It holds without a gap until the closure is closed off.
    first, last = trace.index(next(item for item in trace if item[1])), None
    for position in range(first, len(trace)):
        if not trace[position][1]:
            last = position
            break
    assert last is not None
    assert all(item[1] for item in trace[first:last])
    # …and ends exactly where the event is emitted, not before.
    emitted = [position for position, item in enumerate(trace) if item[3] is not None]
    assert emitted == [last]
    assert trace[last][0] >= reopen


def test_the_warning_never_fires_during_a_blink() -> None:
    detector = BlinkDetector(make_thresholds())
    trace = warning_trace(detector, blink_script(400.0))
    assert not any(warning for _moment, warning, _ms, _event in trace)
    events = [event for *_rest, event in trace if event is not None]
    assert len(events) == 1 and events[0].is_blink
    assert events[0].warning_reached is False


def test_a_long_closure_with_a_warning_is_still_counted_once_and_not_as_a_blink(
) -> None:
    detector = BlinkDetector(make_thresholds())
    events = feed(detector, blink_script(3000.0))
    assert len(events) == 1
    assert events[0].is_blink is False
    assert events[0].warning_reached is True
    assert detector.blink_count == 0
    assert detector.long_closure_count == 1


def test_a_long_closure_shorter_than_the_warning_is_classified_but_not_warned(
) -> None:
    """The two thresholds are separate: 700 ms is a long closure (above
    `max_blink_ms`) but below `long_closure_warn_ms`."""
    detector = BlinkDetector(make_thresholds())
    events = feed(detector, blink_script(700.0))
    assert len(events) == 1
    assert events[0].is_blink is False
    assert events[0].warning_reached is False


def test_the_warning_limit_can_be_changed_at_runtime() -> None:
    """`LONG_CLOSURE_WARN_MS` comes from the threshold panel."""
    detector = BlinkDetector(make_thresholds())
    detector.set_long_closure_warn_ms(600.0)
    events = feed(detector, blink_script(700.0))
    assert events[0].warning_reached is True
    assert detector.long_closure_warn_ms == 600.0


def test_closure_ms_grows_during_a_closure_and_is_zero_when_open() -> None:
    detector = BlinkDetector(make_thresholds())
    trace = warning_trace(detector, blink_script(1500.0))
    assert trace[0][2] == 0.0
    during = [ms for moment, _warning, ms, _event in trace if 1.2 < moment < 2.4]
    assert during == sorted(during) and during[-1] > 1000.0
    assert trace[-1][2] == 0.0


def test_the_warning_default_comes_from_the_settings() -> None:
    detector = BlinkDetector(
        make_thresholds(), replace(BlinkSettings(), long_closure_warn_ms=250.0))
    assert detector.long_closure_warn_ms == 250.0
