"""PERCLOS against timelines whose answer is known before the code runs.

Every test here injects its own timestamps; nothing sleeps and nothing reads a
clock, so a sixty-second window is exercised in microseconds and an exact
boundary lands exactly on the boundary.

Two of these are experiments rather than assertions, and they are the ones that
justify the design instead of merely checking it:

* `test_irregular_sampling_matches_uniform_sampling` replays one physical
  timeline twice — sampled evenly, and sampled at ten times the rate during the
  open stretch — and gets the same percentage. The companion
  `test_frame_counting_would_get_the_irregular_timeline_wrong` runs the naive
  frame count over the identical data and gets 2.4 % instead of 20 %. That is
  the whole case for time weighting, produced on demand.
* `test_invalid_frames_leave_the_denominator` proves that thirty seconds of
  closed eyes followed by thirty seconds of blindness reports 100 %, not 50 %.
  Substituting "open" for a frame nobody measured would halve a drowsiness
  reading exactly when the camera lost the face.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest

from blinkdetect.config import PerclosSettings
from blinkdetect.perclos import PerclosCalculator, PerclosResult, empty_result

FPS = 30.0
STEP = 1.0 / FPS
WINDOW = 60.0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def feed(
    calculator: PerclosCalculator,
    verdicts,
    step: float = STEP,
    start: float = 0.0,
) -> float:
    """Pushes one sample per entry of `verdicts` and returns the last timestamp.

    Timestamps are `start + index * step` rather than an accumulated sum, so a
    long timeline does not drift and a boundary lands on the exact second the
    test is reasoning about.
    """
    moment = start
    for index, closed in enumerate(verdicts):
        moment = start + index * step
        calculator.update(moment, closed)
    return moment


def closed_until(seconds: float, total: float = WINDOW, step: float = STEP):
    """A timeline of `total` seconds, closed for the first `seconds` of it."""
    count = int(round(total / step)) + 1
    return [(index * step) < seconds for index in range(count)]


def make() -> PerclosCalculator:
    return PerclosCalculator(PerclosSettings())


# ---------------------------------------------------------------------------
# the plain cases
# ---------------------------------------------------------------------------

def test_all_open_is_zero_percent() -> None:
    calculator = make()
    end = feed(calculator, closed_until(0.0))
    result = calculator.result(end)
    assert result.percent == pytest.approx(0.0)
    assert result.reliable is True
    assert result.closed_seconds == pytest.approx(0.0)
    assert result.valid_seconds == pytest.approx(WINDOW)


def test_all_closed_is_one_hundred_percent() -> None:
    calculator = make()
    end = feed(calculator, closed_until(WINDOW + 1.0))
    result = calculator.result(end)
    assert result.percent == pytest.approx(100.0)
    assert result.closed_seconds == pytest.approx(result.valid_seconds)


def test_twelve_seconds_of_sixty_is_twenty_percent() -> None:
    """The Aufgabe's own example: a fifth of the window with the eyes shut."""
    calculator = make()
    end = feed(calculator, closed_until(12.0))
    result = calculator.result(end)
    assert result.percent == pytest.approx(20.0, abs=0.5)
    assert result.closed_seconds == pytest.approx(12.0, abs=0.1)
    assert result.valid_seconds == pytest.approx(60.0, abs=0.1)


def test_result_carries_the_window_it_was_computed_over() -> None:
    calculator = make()
    end = feed(calculator, closed_until(6.0))
    assert calculator.result(end).window_s == pytest.approx(WINDOW)


# ---------------------------------------------------------------------------
# time weighting — the experiment
# ---------------------------------------------------------------------------

def uniform_timeline(closed_for: float = 12.0, total: float = WINDOW):
    """`(timestamp, closed)` every 33 ms across the whole minute."""
    count = int(round(total / STEP)) + 1
    return [(index * STEP, (index * STEP) < closed_for) for index in range(count)]


def irregular_timeline(closed_for: float = 12.0, total: float = WINDOW):
    """The same physical minute, sampled ten times faster while the eye is open.

    Physically identical to `uniform_timeline`: the eye is shut for the first
    twelve seconds either way. Only the sampling rate differs, which is exactly
    what a frame rate that moves with the room light does.
    """
    samples: list[tuple[float, bool]] = []
    moment = 0.0
    while moment <= total + 1e-9:
        closed = moment < closed_for
        samples.append((moment, closed))
        moment += 0.1 if closed else 0.01
    return samples


def percent_of(samples) -> float:
    calculator = make()
    for moment, closed in samples:
        calculator.update(moment, closed)
    result = calculator.result(samples[-1][0])
    assert result.percent is not None
    return result.percent


def frame_count_percent(samples) -> float:
    """What a naive implementation would report: closed frames over all frames."""
    closed = sum(1 for _, value in samples if value)
    return closed / len(samples) * 100.0


def test_irregular_sampling_matches_uniform_sampling() -> None:
    """Same physical timeline, two sampling rates, one answer."""
    assert percent_of(irregular_timeline()) == pytest.approx(
        percent_of(uniform_timeline()), abs=0.5)


def test_frame_counting_would_get_the_irregular_timeline_wrong() -> None:
    """The control group: the same data, counted by frames instead of by time.

    Sampling the open stretch ten times faster gives it ten times the votes,
    and PERCLOS collapses from 20 % to about 2 %. The frame rate on this
    machine moves between 12 and 30 FPS with the lighting, so this is not a
    contrived input — it is what a dim room does to a frame-counted PERCLOS.
    """
    samples = irregular_timeline()
    naive = frame_count_percent(samples)
    weighted = percent_of(samples)
    assert weighted == pytest.approx(20.0, abs=0.5)
    assert naive < 5.0
    assert abs(naive - weighted) > 10.0


def test_frame_counting_agrees_when_the_sampling_is_uniform() -> None:
    """The weighting only changes the answer when the intervals differ — it is
    not a correction bolted on top of a correct number."""
    samples = uniform_timeline()
    assert frame_count_percent(samples) == pytest.approx(
        percent_of(samples), abs=0.5)


# ---------------------------------------------------------------------------
# invalid frames
# ---------------------------------------------------------------------------

def test_invalid_frames_leave_the_denominator() -> None:
    """Thirty seconds closed, then thirty seconds blind, is 100 % — not 50 %.

    The valid stretch runs to and including `t = 30`, so 901 of the 1801
    samples carry a measurement and the window is exactly on the right side of
    the 50 % reliability gate. One sample either way is the difference between
    a reported number and an em dash, which is why the boundary is inclusive.
    """
    calculator = make()
    count = int(round(WINDOW / STEP)) + 1
    for index in range(count):
        moment = index * STEP
        calculator.update(moment, True if moment <= 30.0 else None)
    result = calculator.result((count - 1) * STEP)

    assert result.percent == pytest.approx(100.0)
    assert result.valid_seconds == pytest.approx(30.0, abs=0.1)
    assert result.valid_frames == 901
    assert result.total_frames == 1801
    assert result.reliable is True


def test_invalid_frames_are_still_counted_as_frames() -> None:
    calculator = make()
    feed(calculator, [None] * 10)
    result = calculator.result(9 * STEP)
    assert result.total_frames == 10
    assert result.valid_frames == 0
    assert result.validity == 0.0


def test_a_blind_window_reports_no_number() -> None:
    """A number computed from a mostly blind window looks exactly as measured
    as a real one. That is what makes it dangerous, so there is none."""
    calculator = make()
    count = int(round(WINDOW / STEP)) + 1
    for index in range(count):
        moment = index * STEP
        calculator.update(moment, True if moment < 10.0 else None)
    result = calculator.result((count - 1) * STEP)

    assert result.percent is None
    assert result.reliable is False
    assert result.validity < 0.5
    # The evidence is still reported, so the UI can say how blind it was.
    assert result.closed_seconds == pytest.approx(10.0, abs=0.1)


def test_validity_exactly_at_the_limit_is_still_reported() -> None:
    """`validity < min_validity` fails, so equality passes. Written down because
    the two readings differ by one frame and by one em dash on screen."""
    settings = replace(PerclosSettings(), min_validity=0.5)
    calculator = PerclosCalculator(settings)
    verdicts = [True, True, None, None]
    end = feed(calculator, verdicts)
    result = calculator.result(end)
    assert result.validity == pytest.approx(0.5)
    assert result.reliable is True
    assert result.percent == pytest.approx(100.0)


def test_min_validity_is_read_from_the_settings() -> None:
    settings = replace(PerclosSettings(), min_validity=0.9)
    calculator = PerclosCalculator(settings)
    verdicts = [True, True, True, None]
    end = feed(calculator, verdicts)
    assert calculator.result(end).reliable is False


# ---------------------------------------------------------------------------
# the window
# ---------------------------------------------------------------------------

def test_samples_older_than_the_window_stop_counting() -> None:
    """Sixty seconds shut, then sixty seconds open, reports 0 % — the closure
    has left the window entirely rather than being averaged into it."""
    calculator = make()
    count = int(round(120.0 / STEP)) + 1
    for index in range(count):
        moment = index * STEP
        calculator.update(moment, moment < 60.0)
    result = calculator.result((count - 1) * STEP)
    assert result.percent == pytest.approx(0.0, abs=0.5)


def test_the_window_holds_at_most_its_own_length() -> None:
    calculator = make()
    feed(calculator, closed_until(0.0, total=300.0))
    assert calculator.sample_count <= int(round(WINDOW / STEP)) + 2


def test_set_window_narrows_the_result_immediately() -> None:
    """Twelve seconds shut out of sixty is 20 %; the last thirty of that minute
    contain no closure at all, so the same data reads 0 % at a 30 s window."""
    calculator = make()
    end = feed(calculator, closed_until(12.0))
    assert calculator.result(end).percent == pytest.approx(20.0, abs=0.5)

    calculator.set_window(30.0)
    result = calculator.result(end)
    assert result.window_s == pytest.approx(30.0)
    assert result.percent == pytest.approx(0.0, abs=0.5)


def test_set_window_prunes_without_waiting_for_a_sample() -> None:
    calculator = make()
    feed(calculator, closed_until(0.0))
    before = calculator.sample_count
    calculator.set_window(30.0)
    assert calculator.sample_count < before


def test_widening_the_window_does_not_invent_history() -> None:
    calculator = make()
    calculator.set_window(30.0)
    end = feed(calculator, closed_until(0.0, total=30.0))
    calculator.set_window(60.0)
    result = calculator.result(end)
    assert result.window_s == pytest.approx(60.0)
    assert result.valid_seconds == pytest.approx(30.0, abs=0.1)


@pytest.mark.parametrize("seconds", [0.0, -1.0, float("nan")])
def test_a_window_that_is_not_a_duration_is_rejected(seconds: float) -> None:
    calculator = make()
    with pytest.raises(ValueError):
        calculator.set_window(seconds)


def test_default_window_comes_from_the_settings() -> None:
    calculator = PerclosCalculator(replace(PerclosSettings(), window_s=30.0))
    assert calculator.window_s == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# degenerate states
# ---------------------------------------------------------------------------

def test_an_empty_window_reports_nothing_and_does_not_raise() -> None:
    result = make().result(0.0)
    assert result.percent is None
    assert result.reliable is False
    assert result.total_frames == 0
    assert result.validity == 0.0


def test_a_single_sample_spans_no_time() -> None:
    calculator = make()
    calculator.update(0.0, True)
    result = calculator.result(0.0)
    assert result.percent is None
    assert result.reliable is False
    assert result.total_frames == 1
    assert result.valid_frames == 1


def test_duplicate_timestamps_do_not_divide_by_zero() -> None:
    calculator = make()
    for _ in range(10):
        calculator.update(5.0, True)
    result = calculator.result(5.0)
    assert result.percent is None
    assert result.reliable is False


def test_a_timestamp_that_goes_backwards_is_ignored() -> None:
    """A caller that restarted its clock would otherwise produce a negative
    interval, and a negative weight is not a shorter closure."""
    calculator = make()
    calculator.update(10.0, True)
    calculator.update(9.0, False)
    assert calculator.sample_count == 1


def test_a_non_finite_timestamp_is_ignored() -> None:
    calculator = make()
    calculator.update(float("nan"), True)
    calculator.update(float("inf"), False)
    assert calculator.sample_count == 0


def test_reset_clears_everything() -> None:
    calculator = make()
    end = feed(calculator, closed_until(12.0))
    assert calculator.result(end).percent is not None
    calculator.reset()
    assert calculator.sample_count == 0
    assert calculator.result(end).percent is None


def test_result_does_not_extend_the_newest_sample_to_now() -> None:
    """A stream that stops must not keep inflating whatever state it stopped in.

    Ten seconds of open eyes, then the source freezes: the percentage stays 0 %
    and the *evidence* shrinks as the window slides past the last sample, which
    is the honest description of "no new data".
    """
    calculator = make()
    end = feed(calculator, closed_until(0.0, total=10.0))
    early = calculator.result(end)
    late = calculator.result(end + 55.0)
    assert early.percent == pytest.approx(0.0)
    assert early.valid_seconds == pytest.approx(10.0, abs=0.1)
    assert late.valid_seconds == pytest.approx(5.0, abs=0.1)


# ---------------------------------------------------------------------------
# the result object
# ---------------------------------------------------------------------------

def test_result_is_immutable() -> None:
    result = empty_result(60.0)
    with pytest.raises(FrozenInstanceError):
        result.percent = 5.0  # type: ignore[misc]


def test_empty_result_helper_matches_an_empty_calculator() -> None:
    calculator = PerclosCalculator(replace(PerclosSettings(), window_s=30.0))
    assert calculator.result(0.0) == empty_result(30.0)


def test_validity_is_the_share_of_measured_frames() -> None:
    result = PerclosResult(
        percent=None, window_s=60.0, valid_frames=3, total_frames=4,
        closed_seconds=0.0, valid_seconds=0.0, reliable=False)
    assert result.validity == pytest.approx(0.75)


def test_perclos_module_stays_ui_free_and_silent() -> None:
    """`src/blinkdetect/` knows nothing about Tkinter and formats no sentence
    for a human — it returns numbers, and the caller chooses the words."""
    from blinkdetect.config import REPO_ROOT
    source = (REPO_ROOT / "src" / "blinkdetect" / "perclos.py").read_text(
        encoding="utf-8")
    assert "tkinter" not in source
    assert "print(" not in source
