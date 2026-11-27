"""Frame-rate measurement, driven by injected timestamps.

No real time passes in this file. `FpsMeter.tick()` takes the clock as an
argument precisely so the behaviour under a frame-rate drop can be asserted
instead of hoped for.
"""
from __future__ import annotations

import pytest

from blinkdetect.fps import DEFAULT_WINDOW, FpsMeter


def feed(meter: FpsMeter, count: int, interval: float, start: float = 100.0) -> float:
    """Ticks `count` evenly spaced timestamps; returns the last one."""
    last = start
    for step in range(count):
        last = start + step * interval
        meter.tick(last)
    return last


def test_no_samples_reports_zero() -> None:
    meter = FpsMeter()
    assert meter.fps == 0.0
    assert meter.frame_interval_ms == 0.0
    assert meter.samples == 0


def test_single_sample_reports_zero() -> None:
    """One frame carries no interval, so there is nothing to average yet."""
    meter = FpsMeter()
    meter.tick(1.0)
    assert meter.fps == 0.0
    assert meter.frame_interval_ms == 0.0


def test_thirty_hertz_is_measured_as_thirty() -> None:
    meter = FpsMeter(window=DEFAULT_WINDOW)
    feed(meter, 31, 1 / 30)
    assert meter.fps == pytest.approx(30.0, abs=0.5)
    assert meter.frame_interval_ms == pytest.approx(1000 / 30, abs=0.5)


def test_two_samples_are_enough() -> None:
    meter = FpsMeter()
    meter.tick(0.0)
    meter.tick(0.05)
    assert meter.fps == pytest.approx(20.0)
    assert meter.frame_interval_ms == pytest.approx(50.0)


def test_window_truncates_old_samples() -> None:
    """A rate change must show up within one window, not be averaged for ever."""
    meter = FpsMeter(window=5)
    now = feed(meter, 10, 1 / 10)          # 10 FPS fills the window
    assert meter.fps == pytest.approx(10.0, abs=0.1)

    for step in range(1, 6):               # then 50 FPS pushes it out entirely
        meter.tick(now + step * (1 / 50))
    assert meter.fps == pytest.approx(50.0, abs=0.5)


def test_window_never_holds_more_than_its_size() -> None:
    meter = FpsMeter(window=4)
    feed(meter, 20, 0.01)
    assert meter.samples == 4


def test_irregular_intervals_average_over_the_span() -> None:
    """Five frames spanning 1.0 s are 4 FPS, however unevenly they arrived."""
    meter = FpsMeter(window=10)
    for stamp in (0.0, 0.1, 0.6, 0.65, 1.0):
        meter.tick(stamp)
    assert meter.fps == pytest.approx(4.0)
    assert meter.frame_interval_ms == pytest.approx(250.0)


def test_duplicate_timestamps_do_not_divide_by_zero() -> None:
    meter = FpsMeter()
    meter.tick(7.0)
    meter.tick(7.0)
    assert meter.fps == 0.0
    assert meter.frame_interval_ms == 0.0


def test_reset_returns_to_the_empty_state() -> None:
    meter = FpsMeter(window=8)
    feed(meter, 8, 1 / 25)
    assert meter.fps > 0.0

    meter.reset()
    assert meter.samples == 0
    assert meter.fps == 0.0

    feed(meter, 5, 1 / 50, start=500.0)
    assert meter.fps == pytest.approx(50.0, abs=0.5)


def test_tick_without_argument_uses_the_real_clock() -> None:
    """The default path still has to work — it is the one production uses."""
    meter = FpsMeter()
    meter.tick()
    meter.tick()
    assert meter.samples == 2
    assert meter.fps >= 0.0


def test_window_below_two_is_rejected() -> None:
    """A window of one could never produce an interval; fail loudly instead."""
    with pytest.raises(ValueError):
        FpsMeter(window=1)
