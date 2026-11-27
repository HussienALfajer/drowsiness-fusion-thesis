"""Window feature maths on synthetic caches with known answers."""
from __future__ import annotations

import math

import numpy as np
import pytest

from drowsyfusion.windows import WindowSpec, core_features, eval_indices, extended_features
from tests.conftest import make_cache


def at(features, time):
    """Row evaluated at the last frame at or before `time`."""
    rows = features[features["t"] <= time + 1e-9]
    return rows.iloc[-1]


def test_window_spec_rejects_non_positive() -> None:
    with pytest.raises(ValueError):
        WindowSpec(perclos_s=0)
    assert WindowSpec().uniform(30).yawn_s == 30


def test_baseline_spec_matches_fatigue_defaults() -> None:
    spec = WindowSpec.baseline()
    assert (spec.perclos_s, spec.blink_s, spec.long_closure_s, spec.yawn_s, spec.head_drop_s) == (60, 60, 120, 300, 300)


def test_eval_indices_one_per_step_and_last() -> None:
    t = np.arange(0, 10, 1 / 30)
    k = eval_indices(t, 1.0)
    assert len(k) == 11 and k[-1] == len(t) - 1
    assert np.allclose(np.diff(t[k[:-1]]), 1.0, atol=1 / 30)
    assert len(eval_indices(t, None)) == len(t)


def test_perclos_is_time_weighted_closed_share() -> None:
    # 6 s closed inside a 60 s window after calibration → 10 %.
    cache = make_cache(seconds=80, calibration_s=10, closed=[(30, 36)])
    f = core_features(cache, WindowSpec(perclos_s=60), step_s=1.0)
    assert at(f, 70)["perclos"] == pytest.approx(0.10, abs=0.002)
    # A 20 s window ending at 40 s contains all 6 s → 30 %.
    f20 = core_features(cache, WindowSpec(perclos_s=20), step_s=1.0)
    assert at(f20, 40)["perclos"] == pytest.approx(0.30, abs=0.003)


def test_perclos_drops_invalid_time_from_the_denominator() -> None:
    cache = make_cache(seconds=80, calibration_s=10, closed=[(30, 36)], invalid=[(40, 52)])
    f = core_features(cache, WindowSpec(perclos_s=60), step_s=1.0)
    assert at(f, 70)["perclos"] == pytest.approx(6 / 48, abs=0.003)


def test_perclos_undefined_below_validity() -> None:
    cache = make_cache(seconds=80, calibration_s=10, invalid=[(20, 70)])
    f = core_features(cache, WindowSpec(perclos_s=60), step_s=1.0)
    assert math.isnan(at(f, 70)["perclos"])


def test_event_counts_respect_window_edges() -> None:
    cache = make_cache(seconds=200, calibration_s=10, long_closures=[(20, 800), (100, 900), (150, 1200)])
    f = core_features(cache, WindowSpec(long_closure_s=60), step_s=1.0)
    assert at(f, 19)["long_closure"] == 0
    assert at(f, 21)["long_closure"] == 1
    assert at(f, 85)["long_closure"] == 0      # first left the 60 s window
    assert at(f, 155)["long_closure"] == 2


def test_blink_duration_mean_and_min_blinks() -> None:
    blinks = [(20, 100), (25, 200), (30, 300)]
    cache = make_cache(seconds=60, calibration_s=10, blinks=blinks)
    f = core_features(cache, step_s=1.0)
    assert at(f, 26)["blink_duration"] == pytest.approx(150)
    assert not at(f, 26)["avail_blink_duration"]          # only two blinks
    assert at(f, 31)["blink_duration"] == pytest.approx(200)
    assert at(f, 31)["avail_blink_duration"]


def test_blink_rate_extrapolates_then_counts() -> None:
    blinks = [(10 + 2 * i, 150) for i in range(1, 60)]     # one blink every 2 s from 12 s
    cache = make_cache(seconds=140, calibration_s=10, blinks=blinks)
    f = core_features(cache, step_s=1.0)
    # After a full minute: about 30 blinks per minute.
    assert at(f, 100)["blink_rate"] == pytest.approx(30, abs=1)
    # 30 s window, reported per minute: same rate.
    f30 = core_features(cache, WindowSpec(blink_rate_s=30), step_s=1.0)
    assert at(f30, 100)["blink_rate"] == pytest.approx(30, abs=2)


def test_nothing_is_available_during_calibration() -> None:
    cache = make_cache(seconds=40, calibration_s=10)
    f = core_features(cache, step_s=1.0)
    early = f[f["t"] < 10]
    assert not early.filter(like="avail_").to_numpy().any()
    assert (early["valid_time"] == 0).all()


def test_coverage_counts_valid_time_in_window() -> None:
    cache = make_cache(seconds=100, calibration_s=10, invalid=[(50, 65)])
    f = core_features(cache, WindowSpec(perclos_s=60), step_s=1.0)
    assert at(f, 90)["cov_perclos"] == pytest.approx(45 / 60, abs=0.01)
    # Window clipped at the segment start: 20 s observed, all valid.
    assert at(f, 30)["cov_perclos"] == pytest.approx(1.0, abs=0.01)


def test_extended_rates_use_observed_time() -> None:
    cache = make_cache(seconds=70, calibration_s=10, yawns=[30, 50])
    e = extended_features(cache, window_s=300, step_s=1.0)
    row = e[e["t"] <= 69.99].iloc[-1]
    assert row["yawn_rate"] == pytest.approx(2 / ((69.9 - 10) / 60), rel=0.02)


def test_extended_blink_statistics() -> None:
    blinks = [(20, 100), (25, 200), (30, 300), (35, 400)]
    e = extended_features(make_cache(seconds=60, calibration_s=10, blinks=blinks), window_s=60)
    row = e.iloc[-1]
    assert row["blink_duration_median"] == pytest.approx(250)
    assert row["blink_amplitude"] == pytest.approx(0.22)
