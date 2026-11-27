"""Calibration on distributions whose answer is known, and a clock that never
actually ticks.

The samples here are drawn from two clusters — an open mode at 0.30 and a
closed mode at 0.10 — because that is the shape of a real ten seconds of
blinking: the eye is shut for a small fraction of the time, so the closed mode
is a thin tail under a broad open one. The tests then ask whether the derived
thresholds land where they have to land relative to each other, which is the
property every later stage depends on and the one most easily broken by an
edit that looks harmless.

Nothing sleeps. `Calibrator` takes its clock as a parameter, so a full
ten-second calibration runs in microseconds and the progress bar is testable.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from blinkdetect.calibration import (
    CLOSED_PERCENTILE,
    FALLBACK_CLOSED,
    FALLBACK_OPEN,
    MAX_CLOSED_OPEN_RATIO,
    MIN_CLUSTER_SAMPLES,
    MIN_SAMPLES,
    OPEN_PERCENTILE,
    BaselineTracker,
    Calibrator,
    Thresholds,
    mode_split,
)
from blinkdetect.config import Settings, SignalSettings
from blinkdetect.errors import CalibrationError, LocalizedError
from blinkdetect.i18n import Translator

OPEN = 0.30
CLOSED = 0.10


class FakeClock:
    """A clock that only moves when a test says so."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


def two_clusters(
    open_count: int = 180,
    closed_count: int = 20,
    spread: float = 0.01,
    seed: int = 7,
) -> list[float]:
    """A realistic calibration recording: mostly open, with real blinks in it."""
    rng = np.random.default_rng(seed)
    samples = list(rng.normal(OPEN, spread, open_count))
    samples += list(rng.normal(CLOSED, spread, closed_count))
    rng.shuffle(samples)
    return [float(value) for value in samples]


BLINK_SHAPE = (0.20, 0.09, 0.08, 0.15, 0.27)
"""One blink at ~23 FPS, transition frames included. A blink is not a square
wave, and the frames on its flanks are exactly what a global percentile
mistakes for the closed eye."""


def realistic_calibration(
    blinks: int, frames: int = 230, seed: int = 5
) -> list[float]:
    """Ten seconds at 23 FPS with `blinks` blinks in it.

    Three blinks is a *normal* rate — people blink 15–20 times a minute — which
    leaves the eye shut for about 5 % of the frames. The whole difficulty of
    calibration is in that number being small.
    """
    rng = np.random.default_rng(seed)
    values = list(rng.normal(OPEN, 0.025, frames))
    for index in range(blinks):
        start = int((index + 0.5) * frames / max(blinks, 1)) - len(BLINK_SHAPE) // 2
        for offset, value in enumerate(BLINK_SHAPE):
            if 0 <= start + offset < frames:
                values[start + offset] = value + float(rng.normal(0.0, 0.01))
    return [float(value) for value in values]


@pytest.fixture
def signal() -> SignalSettings:
    return Settings().signal


# --------------------------------------------------------------------------
# Thresholds.from_samples
# --------------------------------------------------------------------------

def test_the_two_modes_are_recovered(signal: SignalSettings) -> None:
    thresholds = Thresholds.from_samples(two_clusters(), signal)
    assert thresholds.ear_open == pytest.approx(OPEN, abs=0.02)
    assert thresholds.ear_closed == pytest.approx(CLOSED, abs=0.03)
    assert thresholds.calibrated


def test_the_hysteresis_pair_lies_between_the_modes(
    signal: SignalSettings
) -> None:
    thresholds = Thresholds.from_samples(two_clusters(), signal)
    assert thresholds.t_close < thresholds.t_open
    for level in (thresholds.t_close, thresholds.t_open):
        assert thresholds.ear_closed < level < thresholds.ear_open


def test_the_full_threshold_ordering_holds(signal: SignalSettings) -> None:
    """The relationship the rest of the project is built on.

    P80 is a stricter criterion than "a blink has begun", so `perclos_closed`
    has to sit below `t_close`. Every one of these is derived from the same two
    measured numbers, and an edit to any factor could silently reorder them.
    """
    thresholds = Thresholds.from_samples(two_clusters(), signal)
    assert (
        thresholds.ear_closed
        < thresholds.perclos_closed
        < thresholds.t_close
        < thresholds.t_open
        < thresholds.ear_open
    )


def test_outliers_do_not_define_the_scale(signal: SignalSettings) -> None:
    """The reason for percentiles rather than min and max.

    One in ten samples is a mislocated landmark reading 0.9. Against `max()`
    the open mode would become 0.9 and every threshold with it; against the
    85th percentile it barely moves.
    """
    clean = Thresholds.from_samples(two_clusters(), signal)
    contaminated = Thresholds.from_samples(
        two_clusters() + [0.9] * 20, signal)
    assert contaminated.ear_open == pytest.approx(clean.ear_open, abs=0.03)
    assert contaminated.ear_open < 0.5


def test_the_percentiles_are_taken_inside_each_mode(
    signal: SignalSettings
) -> None:
    """Not across the whole sample — that is the point of `mode_split`."""
    samples = two_clusters()
    values = np.asarray(samples)
    split = mode_split(values)
    thresholds = Thresholds.from_samples(samples, signal)

    assert thresholds.ear_open == pytest.approx(
        float(np.percentile(values[values > split], OPEN_PERCENTILE)))
    assert thresholds.ear_closed == pytest.approx(
        float(np.percentile(values[values <= split], CLOSED_PERCENTILE)))


def test_a_global_percentile_would_miss_the_closed_mode(
    signal: SignalSettings
) -> None:
    """The defect this estimator exists to avoid, stated as a comparison.

    At a realistic blink rate the closed mode holds only a few percent of the
    sample, so the old global 5th percentile landed in the transition between
    the modes. Splitting first reaches the mode itself.
    """
    samples = realistic_calibration(blinks=3)
    global_fifth = float(np.percentile(samples, 5.0))
    thresholds = Thresholds.from_samples(samples, signal)

    assert thresholds.ear_closed < global_fifth - 0.05
    assert thresholds.ear_closed == pytest.approx(CLOSED, abs=0.03)


def test_constant_samples_are_rejected(signal: SignalSettings) -> None:
    """Somebody who stared through the whole calibration. The separation is
    zero, so there is nothing to derive a threshold from."""
    with pytest.raises(CalibrationError) as caught:
        Thresholds.from_samples([0.28] * 200, signal)
    assert caught.value.key == "calibration.insufficient"


def test_a_too_small_separation_is_rejected(signal: SignalSettings) -> None:
    """Not just the degenerate case: anything under `min_separation`."""
    samples = list(np.linspace(0.25, 0.29, 200))
    with pytest.raises(CalibrationError) as caught:
        Thresholds.from_samples(samples, signal)
    assert caught.value.key == "calibration.insufficient"
    assert "separation" in caught.value.params


def test_the_insufficient_message_tells_the_person_to_blink(
    signal: SignalSettings
) -> None:
    """The usual cause is the person, not the software, so the message has to
    say what to do differently — in both languages."""
    with pytest.raises(CalibrationError) as caught:
        Thresholds.from_samples([0.28] * 200, signal)
    assert "blinzeln" in caught.value.localize(Translator("de"))
    assert "blink" in caught.value.localize(Translator("en"))


def test_too_few_samples_are_rejected(signal: SignalSettings) -> None:
    with pytest.raises(CalibrationError) as caught:
        Thresholds.from_samples([0.3, 0.1, 0.3, 0.1, 0.3], signal)
    assert caught.value.key == "calibration.too_few"
    assert caught.value.params["count"] == 5


def test_the_sample_floor_is_the_documented_one(signal: SignalSettings) -> None:
    """One below the floor fails, the floor itself passes."""
    samples = [OPEN] * (MIN_SAMPLES - 1)
    with pytest.raises(CalibrationError):
        Thresholds.from_samples(samples[: MIN_SAMPLES - 1], signal)

    enough = [OPEN] * (MIN_SAMPLES - MIN_CLUSTER_SAMPLES) + [CLOSED] * MIN_CLUSTER_SAMPLES
    assert Thresholds.from_samples(enough, signal).separation > 0.0


def test_non_finite_samples_are_dropped(signal: SignalSettings) -> None:
    """A lost landmark must not become a percentile."""
    thresholds = Thresholds.from_samples(
        two_clusters() + [float("nan"), float("inf")], signal)
    assert np.isfinite(thresholds.ear_open)
    assert np.isfinite(thresholds.ear_closed)


def test_calibration_error_is_localized(signal: SignalSettings) -> None:
    with pytest.raises(LocalizedError):
        Thresholds.from_samples([0.3] * 5, signal)


# --------------------------------------------------------------------------
# derived values
# --------------------------------------------------------------------------

def test_openness_spans_the_calibrated_range(signal: SignalSettings) -> None:
    thresholds = Thresholds(ear_open=0.30, ear_closed=0.10, signal=signal)
    assert thresholds.openness(0.10) == pytest.approx(0.0)
    assert thresholds.openness(0.30) == pytest.approx(1.0)
    assert thresholds.openness(0.20) == pytest.approx(0.5)


@pytest.mark.parametrize("ear,expected", [(-1.0, 0.0), (0.05, 0.0),
                                          (0.9, 1.0), (100.0, 1.0)])
def test_openness_is_clipped(
    signal: SignalSettings, ear: float, expected: float
) -> None:
    """A wider-than-calibrated eye reads 1.0, not 1.3 — the value is shown as a
    percentage and a percentage over 100 is a bug report waiting to happen."""
    thresholds = Thresholds(ear_open=0.30, ear_closed=0.10, signal=signal)
    assert thresholds.openness(ear) == pytest.approx(expected)


def test_openness_of_a_degenerate_range_is_zero(signal: SignalSettings) -> None:
    """Unreachable through `from_samples`, which rejects it — but a hand-built
    `Thresholds` must not divide by zero in the middle of a frame loop."""
    assert Thresholds(ear_open=0.2, ear_closed=0.2, signal=signal).openness(0.2) == 0.0


def test_perclos_closed_is_the_p80_criterion(signal: SignalSettings) -> None:
    """Normalised openness of 0.20 — a different question from "has a blink
    begun", and therefore a different threshold."""
    thresholds = Thresholds(ear_open=0.30, ear_closed=0.10, signal=signal)
    assert thresholds.openness(thresholds.perclos_closed) == pytest.approx(0.20)


def test_the_factors_come_from_the_settings() -> None:
    """No factor is written down in `calibration.py`; changing the settings
    changes the thresholds."""
    strict = SignalSettings(t_close_factor=0.10, t_open_factor=0.90)
    thresholds = Thresholds(ear_open=0.30, ear_closed=0.10, signal=strict)
    assert thresholds.t_close == pytest.approx(0.12)
    assert thresholds.t_open == pytest.approx(0.28)


def test_separation_is_the_distance_between_the_modes(
    signal: SignalSettings
) -> None:
    thresholds = Thresholds(ear_open=0.34, ear_closed=0.11, signal=signal)
    assert thresholds.separation == pytest.approx(0.23)


def test_thresholds_are_immutable(signal: SignalSettings) -> None:
    with pytest.raises(FrozenInstanceError):
        Thresholds(0.3, 0.1, signal).ear_open = 0.4  # type: ignore[misc]


# --------------------------------------------------------------------------
# fallback
# --------------------------------------------------------------------------

def test_fallback_uses_the_literature_values() -> None:
    thresholds = Thresholds.fallback()
    assert thresholds.ear_open == pytest.approx(FALLBACK_OPEN)
    assert thresholds.ear_closed == pytest.approx(FALLBACK_CLOSED)


def test_fallback_marks_the_session_as_uncalibrated() -> None:
    """So the HUD and the CSV can say the measurement is not this person's."""
    assert Thresholds.fallback().calibrated is False
    assert Thresholds(0.3, 0.1, SignalSettings()).calibrated is True


def test_fallback_still_orders_its_thresholds(signal: SignalSettings) -> None:
    thresholds = Thresholds.fallback(signal)
    assert (
        thresholds.ear_closed
        < thresholds.perclos_closed
        < thresholds.t_close
        < thresholds.t_open
        < thresholds.ear_open
    )


def test_fallback_separation_clears_the_minimum(signal: SignalSettings) -> None:
    """A fallback that its own calibration would reject would be indefensible."""
    assert Thresholds.fallback(signal).separation >= signal.min_separation


# --------------------------------------------------------------------------
# Calibrator
# --------------------------------------------------------------------------

def test_progress_runs_from_zero_to_one_without_sleeping(
    signal: SignalSettings
) -> None:
    clock = FakeClock()
    calibrator = Calibrator(signal, clock)
    calibrator.start()
    assert calibrator.progress == pytest.approx(0.0)

    clock.advance(signal.calibration_seconds / 2.0)
    assert calibrator.progress == pytest.approx(0.5)

    clock.advance(signal.calibration_seconds / 2.0)
    assert calibrator.progress == pytest.approx(1.0)


def test_progress_never_exceeds_one(signal: SignalSettings) -> None:
    clock = FakeClock()
    calibrator = Calibrator(signal, clock)
    calibrator.start()
    clock.advance(signal.calibration_seconds * 10.0)
    assert calibrator.progress == pytest.approx(1.0)
    assert calibrator.elapsed == pytest.approx(signal.calibration_seconds * 10.0)


def test_progress_is_zero_before_starting(signal: SignalSettings) -> None:
    calibrator = Calibrator(signal, FakeClock())
    assert calibrator.progress == pytest.approx(0.0)
    assert calibrator.elapsed == pytest.approx(0.0)
    assert not calibrator.running


def test_an_explicit_timestamp_takes_over_from_the_clock(
    signal: SignalSettings
) -> None:
    """What makes a calibration over a recorded file advance at the file's
    pace instead of at the wall clock's."""
    clock = FakeClock(100.0)
    calibrator = Calibrator(signal, clock)
    calibrator.start()
    calibrator.add(OPEN, timestamp=100.0 + signal.calibration_seconds * 0.25)
    assert calibrator.progress == pytest.approx(0.25)
    # The wall clock moving on does not overrule the timestamps.
    clock.advance(1000.0)
    assert calibrator.progress == pytest.approx(0.25)


def test_a_full_run_produces_usable_thresholds(signal: SignalSettings) -> None:
    clock = FakeClock()
    calibrator = Calibrator(signal, clock)
    calibrator.start()
    for value in two_clusters():
        calibrator.add(value)
        clock.advance(signal.calibration_seconds / 200.0)

    assert calibrator.progress == pytest.approx(1.0)
    thresholds = calibrator.finish()
    assert thresholds.ear_open == pytest.approx(OPEN, abs=0.02)
    assert thresholds.ear_closed == pytest.approx(CLOSED, abs=0.03)


def test_sample_count_and_samples_track_what_was_added(
    signal: SignalSettings
) -> None:
    calibrator = Calibrator(signal, FakeClock())
    calibrator.start()
    for value in (0.3, 0.2, 0.1):
        calibrator.add(value)
    assert calibrator.sample_count == 3
    assert calibrator.samples == (0.3, 0.2, 0.1)


def test_samples_cannot_be_changed_from_outside(signal: SignalSettings) -> None:
    calibrator = Calibrator(signal, FakeClock())
    calibrator.add(0.3)
    assert isinstance(calibrator.samples, tuple)


def test_non_finite_values_are_not_collected(signal: SignalSettings) -> None:
    calibrator = Calibrator(signal, FakeClock())
    calibrator.start()
    calibrator.add(float("nan"))
    calibrator.add(0.3)
    assert calibrator.sample_count == 1


def test_adding_before_starting_starts_the_run(signal: SignalSettings) -> None:
    """A caller that forgets `start()` must not lose its first second of data."""
    calibrator = Calibrator(signal, FakeClock())
    calibrator.add(0.3)
    assert calibrator.running
    assert calibrator.sample_count == 1


def test_restarting_discards_the_previous_attempt(signal: SignalSettings) -> None:
    """Restarting is how a failed calibration is recovered from, so it resets
    rather than complaining."""
    clock = FakeClock()
    calibrator = Calibrator(signal, clock)
    calibrator.start()
    for _ in range(50):
        calibrator.add(0.28)
    clock.advance(signal.calibration_seconds)

    calibrator.start()
    assert calibrator.sample_count == 0
    assert calibrator.progress == pytest.approx(0.0)


def test_finish_reports_too_few_samples_on_an_empty_run(
    signal: SignalSettings
) -> None:
    calibrator = Calibrator(signal, FakeClock())
    calibrator.start()
    with pytest.raises(CalibrationError) as caught:
        calibrator.finish()
    assert caught.value.key == "calibration.too_few"


def test_a_failed_run_keeps_its_samples_for_diagnosis(
    signal: SignalSettings
) -> None:
    calibrator = Calibrator(signal, FakeClock())
    calibrator.start()
    for _ in range(50):
        calibrator.add(0.28)
    with pytest.raises(CalibrationError):
        calibrator.finish()
    assert calibrator.sample_count == 50


def test_the_calibrator_uses_the_settings_it_was_given() -> None:
    signal = replace(SignalSettings(), calibration_seconds=4.0)
    clock = FakeClock()
    calibrator = Calibrator(signal, clock)
    calibrator.start()
    clock.advance(2.0)
    assert calibrator.signal is signal
    assert calibrator.progress == pytest.approx(0.5)


def test_a_zero_length_calibration_is_immediately_complete() -> None:
    """Not a configuration anybody should use, but it must not divide by zero."""
    signal = replace(SignalSettings(), calibration_seconds=0.0)
    calibrator = Calibrator(signal, FakeClock())
    calibrator.start()
    assert calibrator.progress == pytest.approx(1.0)


def test_the_default_clock_is_the_monotonic_one(signal: SignalSettings) -> None:
    """No injected clock — the real one, which must only ever move forwards."""
    calibrator = Calibrator(signal)
    calibrator.start()
    first = calibrator.elapsed
    assert first >= 0.0
    assert calibrator.elapsed >= first


# --------------------------------------------------------------------------
# the blink-rate defect the live camera exposed
# --------------------------------------------------------------------------

@pytest.mark.parametrize("blinks", [2, 3, 5, 8, 15])
def test_a_normal_blink_rate_calibrates_correctly(
    signal: SignalSettings, blinks: int
) -> None:
    """The regression test for the failure the webcam found.

    People blink 15–20 times a minute, so a ten-second calibration contains
    two or three blinks and the eye is shut for 2–5 % of the frames. The old
    global 5th percentile put `t_close` at 0.28 against an open eye of 0.31 —
    a wide-open eye reported as closed. `t_close` must stay a clear margin
    below the open mode at every one of these rates.
    """
    thresholds = Thresholds.from_samples(realistic_calibration(blinks), signal)

    assert thresholds.ear_closed == pytest.approx(CLOSED, abs=0.03)
    assert thresholds.ear_open == pytest.approx(OPEN, abs=0.05)
    # Two standard deviations of open-eye noise below the open mode.
    assert thresholds.t_close < OPEN - 2 * 0.025


@pytest.mark.parametrize("blinks", [0, 1])
def test_too_few_blinks_are_rejected_rather_than_guessed_at(
    signal: SignalSettings, blinks: int
) -> None:
    """Nobody blinked, so there is no closed eye in the sample.

    This has to be a rejection and not a best effort: thresholds derived from
    one mode classify an open eye as closed, and the person has no way of
    telling. `min_separation` alone cannot catch it — the natural spread of an
    open-only eye is about 0.067, below the 0.08 minimum.
    """
    samples = realistic_calibration(blinks, seed=17)
    with pytest.raises(CalibrationError) as caught:
        Thresholds.from_samples(samples, signal)
    assert caught.value.key == "calibration.insufficient"


def test_the_closed_open_ratio_is_what_separates_the_two_cases(
    signal: SignalSettings
) -> None:
    """The guard, stated directly: a closed eye is markedly smaller than an
    open one, and one mode cut in half is not."""
    good = Thresholds.from_samples(realistic_calibration(blinks=3), signal)
    assert good.ear_closed / good.ear_open < MAX_CLOSED_OPEN_RATIO

    open_only = list(np.random.default_rng(1).normal(OPEN, 0.025, 230))
    with pytest.raises(CalibrationError):
        Thresholds.from_samples(open_only, signal)


SHALLOW_OPEN = 0.312
SHALLOW_CLOSED = 0.192
"""The two modes `recordings/glasses_on.mp4` calibrates to: a ratio of 0.616,
real blinks behind a lens, which the first limit of 0.5 refused."""


def test_a_shallow_but_real_blink_mode_is_accepted(signal: SignalSettings) -> None:
    """The measured glasses case. Rejecting it put the session on the
    literature values and recall fell to 0.083."""
    rng = np.random.default_rng(11)
    samples = list(rng.normal(SHALLOW_OPEN, 0.008, 268))
    samples += list(rng.normal(SHALLOW_CLOSED, 0.008, 30))
    thresholds = Thresholds.from_samples(samples, signal)
    assert thresholds.calibrated
    assert 0.5 < thresholds.ear_closed / thresholds.ear_open < MAX_CLOSED_OPEN_RATIO
    assert thresholds.t_close < thresholds.t_open < SHALLOW_OPEN


@pytest.mark.parametrize("seed", range(20))
def test_open_only_samples_stay_rejected_under_the_raised_limit(
    signal: SignalSettings, seed: int
) -> None:
    """The other side of the gap. Blink-free samples from real clips measured
    0.857 … 0.939; noise alone must never pass for a blink mode, at the noise
    level of the noisiest real recording (sd 0.024, `dim`) either."""
    for spread in (0.008, 0.013, 0.024):
        open_only = list(np.random.default_rng(seed).normal(OPEN, spread, 298))
        with pytest.raises(CalibrationError):
            Thresholds.from_samples(open_only, signal)


def test_the_ratio_limit_sits_inside_the_measured_gap() -> None:
    """Deepest real shallow blink mode 0.645 (`sidelight`), lowest no-blink
    ratio 0.79 (simulated; real clips 0.857 and up)."""
    assert 0.645 < MAX_CLOSED_OPEN_RATIO < 0.79


# --------------------------------------------------------------------------
# mode_split
# --------------------------------------------------------------------------

def test_the_split_lands_between_the_two_modes() -> None:
    split = mode_split(two_clusters())
    assert CLOSED < split < OPEN


def test_the_split_stays_below_the_median() -> None:
    """The eye is open for most of any usable calibration, so the closed mode
    is the minority one. Without this restriction a high tail forms its own
    group and the split cuts there instead."""
    samples = two_clusters()
    assert mode_split(samples) <= float(np.median(samples))


def test_a_high_tail_does_not_capture_the_split() -> None:
    """9 % of samples at 0.9 — a raised eyebrow, or glitched landmarks.

    The unrestricted between-class variance of a cut above the open mode is
    nearly six times that of the correct cut, so an unconstrained Otsu split
    would take it and report the open eye as closed.
    """
    contaminated = two_clusters() + [0.9] * 20
    split = mode_split(contaminated)
    assert CLOSED < split < OPEN

    thresholds = Thresholds.from_samples(contaminated, Settings().signal)
    assert thresholds.ear_closed == pytest.approx(CLOSED, abs=0.03)
    assert thresholds.ear_open == pytest.approx(OPEN, abs=0.05)


def test_the_split_survives_degenerate_input() -> None:
    """No exception on inputs that cannot be split; the caller's guards then
    turn it into a `CalibrationError`."""
    assert mode_split([]) == 0.0
    assert mode_split([0.3]) == pytest.approx(0.3)
    assert np.isfinite(mode_split([0.3] * 50))


# --------------------------------------------------------------------------
# Thresholds.with_open and BaselineTracker — following the open eye
# --------------------------------------------------------------------------

def test_moving_the_open_mode_keeps_the_closed_one(signal: SignalSettings) -> None:
    calibrated = Thresholds(ear_open=OPEN, ear_closed=CLOSED, signal=signal)
    moved = calibrated.with_open(0.26)
    assert moved is not None
    assert moved.ear_open == pytest.approx(0.26)
    assert moved.ear_closed == CLOSED
    assert moved.calibrated
    assert moved.t_open < calibrated.t_open


@pytest.mark.parametrize("ear_open", [
    CLOSED + 0.05,      # separation below min_separation
    CLOSED / 0.8,       # ratio no real blink mode produced
    0.0, -0.2, float("nan"), float("inf"),
])
def test_an_open_mode_that_fails_the_calibration_guards_is_refused(
    signal: SignalSettings, ear_open: float
) -> None:
    calibrated = Thresholds(ear_open=OPEN, ear_closed=CLOSED, signal=signal)
    assert calibrated.with_open(ear_open) is None


def test_the_tracker_reports_nothing_until_half_a_window_is_covered() -> None:
    tracker = BaselineTracker(window_s=30.0)
    for index in range(int(14.0 * 30)):
        tracker.add(index / 30.0, 0.27)
    assert tracker.ear_open() is None
    for index in range(int(14.0 * 30), int(16.0 * 30)):
        tracker.add(index / 30.0, 0.27)
    assert tracker.ear_open() == pytest.approx(0.27)


def test_the_tracker_needs_the_sample_floor_too() -> None:
    tracker = BaselineTracker(window_s=30.0)
    for second in range(MIN_SAMPLES - 1):
        tracker.add(float(second), 0.27)
    assert tracker.ear_open() is None


def test_the_tracker_uses_the_calibrations_open_percentile() -> None:
    rng = np.random.default_rng(3)
    values = rng.normal(0.28, 0.02, 600)
    tracker = BaselineTracker(window_s=30.0)
    for index, value in enumerate(values):
        tracker.add(index / 30.0, float(value))
    assert tracker.ear_open() == pytest.approx(
        float(np.percentile(values[-tracker.sample_count:], OPEN_PERCENTILE)))


def test_the_tracker_forgets_what_left_the_window() -> None:
    tracker = BaselineTracker(window_s=10.0)
    for index in range(300):
        tracker.add(index / 30.0, 0.32)
    for index in range(300, 900):
        tracker.add(index / 30.0, 0.25)
    assert tracker.ear_open() == pytest.approx(0.25)


def test_the_tracker_ignores_what_would_corrupt_it() -> None:
    tracker = BaselineTracker(window_s=10.0)
    tracker.add(5.0, 0.3)
    tracker.add(4.0, 0.3)
    tracker.add(6.0, float("nan"))
    tracker.add(float("inf"), 0.3)
    assert tracker.sample_count == 1


def test_resetting_the_tracker_empties_it() -> None:
    tracker = BaselineTracker(window_s=10.0)
    for index in range(300):
        tracker.add(index / 30.0, 0.3)
    tracker.reset()
    assert tracker.sample_count == 0
    assert tracker.ear_open() is None


@pytest.mark.parametrize("window", [0.0, -1.0, float("nan")])
def test_the_tracker_rejects_a_meaningless_window(window: float) -> None:
    with pytest.raises(ValueError):
        BaselineTracker(window_s=window)


# ---------------------------------------------------------------------------
# the guided calibration (Aufgabe 9)
# ---------------------------------------------------------------------------

from typing import Callable  # noqa: E402 - grouped with the tests that use it

from blinkdetect.calibration import (  # noqa: E402
    MIN_MOUTH_SAMPLES,
    MOUTH_OPEN_PERCENTILE,
    PHASE_KEYS,
    CalibrationPhase,
    GuidedCalibrator,
    MouthThresholds,
    NeutralPose,
)
from blinkdetect.config import REPO_ROOT, CalibrationSettings  # noqa: E402

GUIDE_FPS = 30.0
REFERENCE_CLIP = REPO_ROOT / "recordings" / "reference_normal.mp4"

FrameScript = Callable[[float], tuple]
"""`t` in seconds → `(ear, mar, pose)` of the frame at that moment."""


def run_guided(
    frame: FrameScript,
    seconds: float = 19.0,
    settings: CalibrationSettings | None = None,
) -> GuidedCalibrator:
    """Drives a `GuidedCalibrator` at 30 FPS on a fake clock."""
    clock = FakeClock()
    guided = GuidedCalibrator(Settings().signal, settings, clock=clock)
    guided.start()
    for index in range(int(round(seconds * GUIDE_FPS))):
        clock.now = index / GUIDE_FPS
        ear, mar, pose = frame(clock.now)
        guided.add(ear=ear, mar=mar, pose=pose)
    return guided


def blinking(moment: float) -> float:
    """An eye that blinks for 150 ms every 1.2 s."""
    return CLOSED if (moment % 1.2) < 0.15 else OPEN


def test_the_mouth_thresholds_come_from_the_two_phases() -> None:
    closed = [0.01, 0.02, 0.03, 0.02, 0.01, 0.02, 0.02]
    opened = [float(value) for value in np.linspace(0.2, 0.7, 51)]
    mouth = MouthThresholds.from_samples(closed, opened, CalibrationSettings())
    assert mouth.mar_closed == pytest.approx(0.02)
    assert mouth.mar_open == pytest.approx(
        float(np.percentile(opened, MOUTH_OPEN_PERCENTILE)))
    assert mouth.mar_open == pytest.approx(0.65)
    assert mouth.yawn_threshold == pytest.approx(0.02 + 0.6 * (0.65 - 0.02))


def test_the_yawn_factor_comes_from_the_settings() -> None:
    settings = CalibrationSettings(yawn_factor=0.5)
    mouth = MouthThresholds.from_samples([0.0] * 10, [0.4] * 10, settings)
    assert mouth.yawn_threshold == pytest.approx(0.2)


def test_a_mouth_that_never_opened_is_refused() -> None:
    """Every recording of this project: a closed mouth throughout."""
    with pytest.raises(CalibrationError) as caught:
        MouthThresholds.from_samples([0.01] * 90, [0.03] * 90)
    assert caught.value.key == "calibration.mouth_insufficient"
    assert caught.value.params == {"separation": 0.02}


def test_the_separation_guard_is_the_setting() -> None:
    limit = CalibrationSettings().min_mouth_separation
    MouthThresholds.from_samples([0.0] * 10, [limit] * 10)
    with pytest.raises(CalibrationError):
        MouthThresholds.from_samples([0.0] * 10, [limit * 0.99] * 10)


def test_too_few_mouth_frames_are_refused() -> None:
    with pytest.raises(CalibrationError):
        MouthThresholds.from_samples([0.0] * (MIN_MOUTH_SAMPLES - 1), [0.5] * 50)


def test_the_phases_follow_the_schedule() -> None:
    """10 s eyes, 1 s gap, 3 s closed mouth, 1 s gap, 3 s open mouth."""
    seen: dict[CalibrationPhase, list[float]] = {}
    clock = FakeClock()
    guided = GuidedCalibrator(Settings().signal, clock=clock)
    guided.start()
    for index in range(int(19 * GUIDE_FPS)):
        clock.now = index / GUIDE_FPS
        guided.add(ear=blinking(clock.now), mar=0.01, pose=(0.0, 0.0))
        seen.setdefault(guided.phase, []).append(clock.now)
    assert min(seen[CalibrationPhase.MOUTH_CLOSED]) == pytest.approx(10.0, abs=0.05)
    assert min(seen[CalibrationPhase.MOUTH_OPEN]) == pytest.approx(14.0, abs=0.05)
    assert min(seen[CalibrationPhase.DONE]) == pytest.approx(18.0, abs=0.05)
    assert guided.total_seconds == pytest.approx(18.0)


def test_gap_samples_are_discarded() -> None:
    """A value present only in the gaps must reach neither mouth phase."""
    def frame(moment: float) -> tuple:
        in_gap = 10.0 <= moment < 11.0 or 14.0 <= moment < 15.0
        mar = 9.0 if in_gap else (0.02 if moment < 14.0 else 0.5)
        return blinking(moment), mar, (0.0, 0.0)

    guided = run_guided(frame)
    closed, opened = guided.mouth_samples
    assert 9.0 not in closed and 9.0 not in opened
    assert len(closed) == pytest.approx(3 * GUIDE_FPS, abs=1)
    assert len(opened) == pytest.approx(3 * GUIDE_FPS, abs=1)
    assert set(closed) == {0.02} and set(opened) == {0.5}


def test_a_full_guided_run_calibrates_every_part() -> None:
    def frame(moment: float) -> tuple:
        mar = 0.6 if 15.0 <= moment < 18.0 else 0.02
        return blinking(moment), mar, (4.0, -7.0)

    personal = run_guided(frame).finish()
    assert personal.eyes.calibrated and not personal.eyes_fallback
    assert personal.mouth is not None and not personal.mouth_fallback
    assert personal.mouth.yawn_threshold == pytest.approx(0.02 + 0.6 * 0.58)
    assert personal.neutral == NeutralPose(yaw=4.0, pitch=-7.0, fallback=False)
    assert personal.mouth_frames == (90, 90)
    assert personal.yawn_threshold(0.32) == personal.mouth.yawn_threshold


def test_a_refused_mouth_falls_back_on_its_own() -> None:
    """The eyes calibrate, the mouth does not: only the mouth falls back —
    which is what happens on every recording made before the mouth phases."""
    personal = run_guided(
        lambda moment: (blinking(moment), 0.01, (0.0, 0.0))).finish()
    assert not personal.eyes_fallback
    assert personal.mouth is None and personal.mouth_fallback
    assert personal.mouth_error is not None
    assert personal.mouth_error.key == "calibration.mouth_insufficient"
    assert personal.yawn_threshold(0.32) == 0.32


def test_the_neutral_pose_is_the_median_over_the_eye_phase() -> None:
    def frame(moment: float) -> tuple:
        # A turn during the mouth phases must not move the neutral pose.
        yaw = 3.0 + (moment % 1.0) if moment < 10.0 else 40.0
        return blinking(moment), 0.01, (yaw, -6.0 + (moment % 0.5))

    neutral = run_guided(frame).neutral()
    assert neutral.fallback is False
    assert neutral.yaw == pytest.approx(3.5, abs=0.05)
    assert neutral.pitch == pytest.approx(-5.75, abs=0.05)


def test_too_few_poses_give_the_fallback_neutral_pose() -> None:
    """Fewer than half the eye-phase frames with a pose: `(0, 0)`, flagged."""
    def frame(moment: float) -> tuple:
        has_pose = (moment % 1.0) < 0.4
        return blinking(moment), 0.01, (10.0, -10.0) if has_pose else None

    neutral = run_guided(frame).neutral()
    assert neutral == NeutralPose(0.0, 0.0, fallback=True)
    assert NeutralPose.from_samples([], [], 0).fallback


def test_the_eye_phase_matches_the_plain_calibrator_sample_for_sample() -> None:
    """The regression that matters: the eye phase *is* the old calibration,
    fed the same samples and closed off on the same frame."""
    clock = FakeClock()
    guided = GuidedCalibrator(Settings().signal, clock=clock)
    plain = Calibrator(Settings().signal, clock=clock)
    guided.start()
    plain.start()
    samples = realistic_calibration(3, frames=int(11 * GUIDE_FPS))
    for index, value in enumerate(samples):
        clock.now = index / GUIDE_FPS
        guided.add(ear=value)
        plain.add(value)
        if plain.progress >= 1.0:
            break
    assert guided.eyes_complete
    assert guided.finish_eyes() == plain.finish()


def test_the_eye_result_is_computed_once() -> None:
    guided = run_guided(lambda moment: (blinking(moment), 0.01, None), seconds=11.0)
    assert guided.finish_eyes() is guided.finish_eyes()


def test_a_failed_eye_phase_falls_back_and_keeps_its_reason() -> None:
    guided = run_guided(lambda moment: (OPEN, 0.01, None), seconds=11.0)
    with pytest.raises(CalibrationError):
        guided.finish_eyes()
    personal = guided.finish()
    assert personal.eyes_fallback and not personal.eyes.calibrated
    assert personal.eyes_error is not None


@pytest.mark.parametrize("phase", list(CalibrationPhase))
def test_every_phase_has_a_prompt_in_both_languages(phase: CalibrationPhase) -> None:
    from blinkdetect.i18n import LANGUAGES, MESSAGES

    assert phase.message_key == PHASE_KEYS[phase]
    assert all(MESSAGES[phase.message_key].get(lang) for lang in LANGUAGES)


@pytest.mark.slow
def test_the_reference_clip_still_calibrates_to_open_0_299_closed_0_080() -> None:
    """Nothing in the eye path may move: the guided calibration's eye phase
    gives the reference clip exactly the modes PLAN-03 measured."""
    model = REPO_ROOT / "models" / "face_landmarker.task"
    if not REFERENCE_CLIP.exists() or not model.exists():
        pytest.skip("reference clip or model missing")
    from blinkdetect.camera import VideoFileSource, frame_clock, stamp
    from blinkdetect.pipeline import BlinkPipeline

    pipeline = BlinkPipeline(Settings())
    pipeline.start_calibration()
    with VideoFileSource.open(REFERENCE_CLIP) as source, pipeline:
        clock = frame_clock(source)
        while (raw := source.read()) is not None:
            metrics = pipeline.process(stamp(raw, clock))
            if not metrics.calibrating:
                break
    thresholds = pipeline.thresholds
    assert thresholds.calibrated
    assert thresholds.ear_open == pytest.approx(0.2996, abs=1e-4)
    assert thresholds.ear_closed == pytest.approx(0.0801, abs=1e-4)
    assert thresholds.t_close == pytest.approx(0.157, abs=1e-3)
    assert thresholds.t_open == pytest.approx(0.201, abs=1e-3)
