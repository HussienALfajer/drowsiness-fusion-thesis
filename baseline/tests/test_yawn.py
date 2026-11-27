"""The yawn detector, on synthetic mouths and a clock that never ticks.

The same shape as `tests/test_blink_fsm.py`: the machine reads no clock, so a
ten-second yawn runs in microseconds, and the properties that matter are
stated as experiments — an opening held for ten seconds is one yawn, a
flicker below the threshold does not split it, speech-length openings count
nothing, and the frame rate changes nothing.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from blinkdetect.config import YawnSettings
from blinkdetect.landmarks import NUM_LANDMARKS
from blinkdetect.yawn import (
    MOUTH_LEFT_CORNER,
    MOUTH_OUTLINE,
    MOUTH_PAIRS,
    MOUTH_RIGHT_CORNER,
    MouthState,
    YawnDetector,
    mouth_aspect_ratio,
)

SETTINGS = YawnSettings()
CLOSED_MAR = 0.01
"""A closed mouth, as measured on this project's recordings (0.003-0.02)."""
YAWN_MAR = 0.6
FPS = 30.0


def mouth_points(mar: float, width: float = 60.0) -> np.ndarray:
    """A landmark array whose inner-lip opening is exactly `mar` × width."""
    points = np.full((NUM_LANDMARKS, 2), 1000.0, dtype=np.float32)
    left_x, y = 300.0, 400.0
    points[MOUTH_RIGHT_CORNER] = (left_x, y)
    points[MOUTH_LEFT_CORNER] = (left_x + width, y)
    for position, (upper, lower) in enumerate(MOUTH_PAIRS):
        x = left_x + width * (position + 1) / (len(MOUTH_PAIRS) + 1)
        points[upper] = (x, y - mar * width / 2.0)
        points[lower] = (x, y + mar * width / 2.0)
    return points


def run(detector: YawnDetector, segments: list[tuple[float, float]],
        fps: float = FPS, start: float = 0.0) -> list:
    """`(mar, duration in ms)` segments, one sample per frame; returns events."""
    events = []
    moment = start
    for mar, duration_ms in segments:
        for _ in range(int(round(duration_ms / 1000.0 * fps))):
            event = detector.update(mar, moment)
            if event is not None:
                events.append(event)
            moment += 1.0 / fps
    return events


# ---------------------------------------------------------------------------
# the ratio
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mar", [0.0, 0.01, 0.32, 0.8])
def test_the_ratio_is_what_the_mouth_was_built_with(mar: float) -> None:
    assert mouth_aspect_ratio(mouth_points(mar)) == pytest.approx(mar, abs=1e-5)


def test_the_ratio_does_not_depend_on_the_distance_to_the_camera() -> None:
    """A ratio of two lengths on the same face: twice as close, same value."""
    near = mouth_aspect_ratio(mouth_points(0.4, width=120.0))
    far = mouth_aspect_ratio(mouth_points(0.4, width=30.0))
    assert near == pytest.approx(far, abs=1e-5)


def test_a_degenerate_mouth_is_not_a_number() -> None:
    points = mouth_points(0.3)
    points[MOUTH_LEFT_CORNER] = points[MOUTH_RIGHT_CORNER]
    assert math.isnan(mouth_aspect_ratio(points))


@pytest.mark.parametrize("shape", [(10, 2), (NUM_LANDMARKS,), (NUM_LANDMARKS, 1)])
def test_a_malformed_landmark_array_raises(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        mouth_aspect_ratio(np.zeros(shape))


def test_the_outline_contains_every_measured_point() -> None:
    measured = {MOUTH_LEFT_CORNER, MOUTH_RIGHT_CORNER}
    measured |= {index for pair in MOUTH_PAIRS for index in pair}
    assert set(MOUTH_OUTLINE) == measured
    assert len(MOUTH_OUTLINE) == len(measured)


# ---------------------------------------------------------------------------
# the machine
# ---------------------------------------------------------------------------

def test_a_yawn_is_counted_once_when_the_mouth_closes() -> None:
    detector = YawnDetector(SETTINGS)
    events = run(detector, [(CLOSED_MAR, 500), (YAWN_MAR, 2000), (CLOSED_MAR, 500)])
    assert len(events) == 1
    assert detector.yawn_count == 1
    assert events[0].duration_ms == pytest.approx(2000.0, abs=1000.0 / FPS)
    assert events[0].max_mar == pytest.approx(YAWN_MAR)


def test_the_duration_does_not_include_the_confirmation_delay() -> None:
    detector = YawnDetector(SETTINGS)
    event = run(detector, [(CLOSED_MAR, 100), (YAWN_MAR, 3000), (CLOSED_MAR, 1000)])[0]
    assert event.duration_ms == pytest.approx(3000.0, abs=1000.0 / FPS)


def test_a_ten_second_opening_is_one_yawn_not_ten() -> None:
    detector = YawnDetector(SETTINGS)
    during = run(detector, [(YAWN_MAR, 10_000)])
    assert during == []
    assert detector.yawn_count == 0
    assert detector.is_open
    after = run(detector, [(CLOSED_MAR, 500)], start=10.0)
    assert len(after) == 1 and detector.yawn_count == 1


@pytest.mark.parametrize("open_ms", [300, 800, 1100])
def test_speech_length_openings_are_not_yawns(open_ms: int) -> None:
    detector = YawnDetector(SETTINGS)
    events = run(detector, [(CLOSED_MAR, 200), (YAWN_MAR, open_ms), (CLOSED_MAR, 600)])
    assert events == []
    assert detector.yawn_count == 0
    assert detector.state is MouthState.CLOSED


def test_the_minimum_duration_is_inclusive() -> None:
    """Exactly `min_open_ms` is a yawn, as exactly 70 ms is a blink."""
    detector = YawnDetector(SETTINGS)
    detector.update(CLOSED_MAR, 0.0)
    detector.update(YAWN_MAR, 1.0)
    detector.update(CLOSED_MAR, 1.0 + SETTINGS.min_open_ms / 1000.0)
    event = detector.update(
        CLOSED_MAR, 1.0 + (SETTINGS.min_open_ms + SETTINGS.close_confirm_ms) / 1000.0)
    assert event is not None


def test_a_short_dip_does_not_split_one_yawn_into_two() -> None:
    """A frame or two below the threshold in the middle of a yawn — a landmark
    that slips — must not end it: the dip is shorter than `close_confirm_ms`."""
    detector = YawnDetector(SETTINGS)
    events = run(detector, [(YAWN_MAR, 1500), (CLOSED_MAR, 100),
                            (YAWN_MAR, 1500), (CLOSED_MAR, 600)])
    assert len(events) == 1
    assert events[0].duration_ms == pytest.approx(3100.0, abs=2000.0 / FPS)


def test_two_separate_yawns_are_two() -> None:
    detector = YawnDetector(SETTINGS)
    events = run(detector, [(YAWN_MAR, 1500), (CLOSED_MAR, 1000),
                            (YAWN_MAR, 1500), (CLOSED_MAR, 1000)])
    assert len(events) == 2


@pytest.mark.parametrize("fps", [12.0, 15.0, 30.0, 60.0])
def test_the_frame_rate_changes_nothing(fps: float) -> None:
    """Milliseconds, never frames: the same yawn at 12 and at 60 FPS."""
    detector = YawnDetector(SETTINGS)
    events = run(detector, [(CLOSED_MAR, 500), (YAWN_MAR, 2400),
                            (CLOSED_MAR, 800)], fps=fps)
    assert len(events) == 1
    assert events[0].duration_ms == pytest.approx(2400.0, abs=1000.0 / fps)


def test_an_interruption_drops_the_opening_in_progress() -> None:
    """A face lost beyond the bridge: how long the opening lasted is unknown,
    so it is not counted."""
    detector = YawnDetector(SETTINGS)
    run(detector, [(YAWN_MAR, 1000)])
    detector.interrupt()
    events = run(detector, [(YAWN_MAR, 500), (CLOSED_MAR, 500)], start=3.0)
    assert events == []
    assert detector.yawn_count == 0


def test_an_interruption_keeps_the_count() -> None:
    detector = YawnDetector(SETTINGS)
    run(detector, [(YAWN_MAR, 2000), (CLOSED_MAR, 500)])
    detector.interrupt()
    assert detector.yawn_count == 1


def test_samples_that_cannot_advance_the_machine_are_ignored() -> None:
    detector = YawnDetector(SETTINGS)
    detector.update(YAWN_MAR, 5.0)
    assert detector.update(float("nan"), 6.0) is None
    assert detector.update(CLOSED_MAR, float("inf")) is None
    assert detector.update(CLOSED_MAR, 4.0) is None  # older than the last one
    assert detector.state is MouthState.OPEN


def test_reset_clears_the_count_and_the_opening() -> None:
    detector = YawnDetector(SETTINGS)
    run(detector, [(YAWN_MAR, 2000), (CLOSED_MAR, 500), (YAWN_MAR, 400)])
    detector.reset()
    assert detector.yawn_count == 0
    assert detector.state is MouthState.CLOSED
    assert detector.last_yawn_duration_ms is None


def test_the_open_duration_grows_while_the_mouth_is_open() -> None:
    detector = YawnDetector(SETTINGS)
    run(detector, [(YAWN_MAR, 1000)])
    # 30 samples span 29 frame intervals: the last one is 967 ms after the first.
    assert detector.open_duration_ms == pytest.approx(1000.0 - 1000.0 / FPS, abs=1.0)
    run(detector, [(CLOSED_MAR, 500)], start=1.0)
    assert detector.open_duration_ms == 0.0


def test_the_threshold_comes_from_the_settings() -> None:
    lenient = YawnDetector(YawnSettings(mar_threshold=0.2))
    strict = YawnDetector(YawnSettings(mar_threshold=0.5))
    segments = [(0.3, 2000), (CLOSED_MAR, 500)]
    assert len(run(lenient, segments)) == 1
    assert run(strict, segments) == []


@pytest.mark.parametrize("state", list(MouthState))
def test_every_state_names_a_catalogue_key(state: MouthState) -> None:
    from blinkdetect.i18n import MESSAGES

    assert state.message_key in MESSAGES


# ---------------------------------------------------------------------------
# the threshold comes from the threshold set (PLAN-10)
# ---------------------------------------------------------------------------

def test_the_detector_uses_the_override_when_one_is_set() -> None:
    """A mouth opened to 0.25 is below the fixed 0.32 and above a manual 0.2:
    the same opening is a yawn only once the override is in force."""
    from blinkdetect.thresholds import ThresholdName, ThresholdSet

    autos = {name: 1.0 for name in ThresholdName}
    autos.update({ThresholdName.T_CLOSE: 0.17, ThresholdName.T_OPEN: 0.21,
                  ThresholdName.YAWN_MAR: SETTINGS.mar_threshold})
    thresholds = ThresholdSet.from_auto(autos)
    opening = [(CLOSED_MAR, 500.0), (0.25, 2000.0), (CLOSED_MAR, 1000.0)]

    detector = YawnDetector(SETTINGS)
    detector.set_threshold(thresholds.value(ThresholdName.YAWN_MAR))
    assert run(detector, opening) == []

    overridden = thresholds.with_override(ThresholdName.YAWN_MAR, 0.2)
    detector = YawnDetector(SETTINGS)
    detector.set_threshold(overridden.value(ThresholdName.YAWN_MAR))
    assert detector.threshold == pytest.approx(0.2)
    assert len(run(detector, opening)) == 1


def test_a_threshold_given_at_construction_wins_over_the_setting() -> None:
    detector = YawnDetector(SETTINGS, threshold=0.5)
    assert detector.threshold == 0.5
    assert run(detector, [(0.4, 2000.0), (CLOSED_MAR, 1000.0)]) == []
