"""Fusion approaches: the control test against the baseline and the
properties every approach must have."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from drowsyfusion.extract import load_cache
from drowsyfusion.fusion import (LEVELS, FeatureBatch, FeatureVector, Reference, batch_from_cache, build_fuser,
                                 default_configs, fit_fuser, literature_anchors, needs_fit, to_config)
from drowsyfusion.fusion.compare import load_references
from drowsyfusion.fusion.rules import Decorrelated, Evidential, NaiveBayes, PowerMean
from drowsyfusion.fusion.supervised import LeakageError
from drowsyfusion.windows import CORE_FEATURES

ANCHORS = literature_anchors()
LO = np.array([ANCHORS[f][0] for f in CORE_FEATURES])
HI = np.array([ANCHORS[f][1] for f in CORE_FEATURES])


def make_batch(s: np.ndarray, coverage: np.ndarray | None = None, dt: float = 1.0) -> FeatureBatch:
    """A batch whose literature sub-scores are exactly `s` (NaN = missing)."""
    s = np.atleast_2d(np.asarray(s, float))
    n = len(s)
    return FeatureBatch(np.arange(n) * dt, LO + s * (HI - LO), np.ones_like(s) if coverage is None else coverage,
                        np.zeros(n, bool), np.full(n, np.inf), np.ones(n, bool))


def random_scores(n: int = 400, missing: float = 0.15, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    s = rng.uniform(-0.3, 1.3, (n, 6))
    s[rng.random((n, 6)) < missing] = np.nan
    return s


def fitted(config: dict):
    fuser = build_fuser(config)
    if needs_fit(fuser):
        rng = np.random.default_rng(7)
        base = rng.random((200, 1))
        refs = [Reference(f"r{i}", make_batch(np.clip(0.6 * base + 0.4 * rng.random((200, 6)), 0, 1)), i % 2 == 0, i % 2 == 1)
                for i in range(4)]
        fuser = fit_fuser(fuser, refs)
    return fuser


VARIANTS = [*default_configs(),
            {"type": "power", "name": "geometric", "params": {"p": 0}},
            {"type": "power", "name": "harmonic", "params": {"p": -1}},
            {"type": "power", "name": "max", "params": {"p": "inf"}},
            {"type": "power", "name": "min", "params": {"p": "-inf"}},
            {"type": "power", "name": "p50", "params": {"p": 50}},
            {"type": "decorrelated", "name": "pca", "params": {"mode": "pca"}},
            {"type": "bayes", "name": "bayes_weighted", "params": {"weighted": True, "prior": 0.2}},
            {"type": "linear", "name": "zscore", "normaliser": {"kind": "zscore"}},
            {"type": "linear", "name": "percentile", "normaliser": {"kind": "percentile"}},
            {"type": "linear", "name": "ema", "smoothing": {"kind": "ema", "seconds": 5}},
            {"type": "power", "name": "median", "smoothing": {"kind": "median", "seconds": 7}}]
each_fuser = pytest.mark.parametrize("config", VARIANTS, ids=lambda c: c["name"])


# ------------------------------------------------------------- control group
def test_linear_fuser_equals_baseline_on_every_frame(cached_recordings) -> None:
    """The control group: index, level and override of all 25 recordings."""
    fuser = build_fuser({"type": "linear"})
    for recording in cached_recordings:
        cache = load_cache(recording)
        series = fuser.run(batch_from_cache(cache, step_s=None))
        base = cache["baseline_index"].to_numpy(float)
        assert np.array_equal(np.isnan(series.index), np.isnan(base)), recording.id
        known = ~np.isnan(base)
        assert np.allclose(series.index[known], base[known], rtol=0, atol=1e-9), recording.id
        levels = np.array(LEVELS)[series.level]
        assert np.array_equal(levels, cache["baseline_level"].to_numpy()), recording.id
        assert np.array_equal(series.override, cache["baseline_override"].to_numpy(bool)), recording.id


def test_linear_rule_is_bit_identical_on_the_baseline_raw_values(cached_recordings) -> None:
    """Fed the baseline's own raw values, not even the last bit differs."""
    fuser = build_fuser({"type": "linear"})
    for recording in cached_recordings:
        cache = load_cache(recording)
        batch = batch_from_cache(cache, step_s=None)
        values = cache[[f"bl_raw_{f}" for f in CORE_FEATURES]].to_numpy(float)
        available = cache[[f"bl_avail_{f}" for f in CORE_FEATURES]].to_numpy(bool)
        exact = FeatureBatch(batch.t, np.where(available, values, np.nan), available.astype(float), batch.warning,
                             batch.valid_time, batch.in_segment)
        assert np.array_equal(fuser.run(exact).index, cache["baseline_index"].to_numpy(float), equal_nan=True), recording.id


# ---------------------------------------------------------------- properties
@each_fuser
def test_range_contributions_and_determinism(config) -> None:
    fuser = fitted(config)
    batch = make_batch(random_scores(missing=0.4))
    out = fuser.run(batch)
    known = np.isfinite(out.index)
    assert 0.3 < known.mean() < 1.0
    assert np.all((out.index[known] >= 0) & (out.index[known] <= 100))
    assert np.allclose(np.nansum(out.contributions[known], axis=1), out.index[known], atol=1e-6)
    assert np.all(out.contributions[known] >= -1e-9)
    assert np.all((out.confidence >= 0) & (out.confidence <= 1 + 1e-12))
    assert np.all(np.isnan(out.contributions[~known]))
    again = fitted(config).run(batch)
    assert np.array_equal(out.index, again.index, equal_nan=True)


@each_fuser
def test_step_wise_update_equals_batch(config) -> None:
    fuser = fitted(config)
    batch = make_batch(random_scores(120, seed=3))
    series = fuser.run(batch)
    fuser.reset()
    for i in range(len(batch)):
        step, row = fuser.update(batch.row(i)), series.output(i)
        assert (step.index is None) == (row.index is None)
        if row.index is not None:
            assert step.index == pytest.approx(row.index, abs=1e-9)
            assert step.contributions == pytest.approx(row.contributions, abs=1e-9)
        assert (step.level, step.override) == (row.level, row.override)


@each_fuser
def test_monotone_where_claimed(config) -> None:
    fuser = fitted(config)
    if not fuser.monotone:
        pytest.skip("claims no monotonicity")
    fuser = fuser.replaced(smoothing=build_fuser({"type": "linear"}).smoothing)
    s = random_scores(300, seed=1)
    base = fuser.run(make_batch(s)).index
    for j in range(6):
        raised = s.copy()
        raised[:, j] += 0.2
        higher = fuser.run(make_batch(raised)).index
        known = np.isfinite(base) & np.isfinite(higher)
        assert np.all(higher[known] >= base[known] - 1e-9), CORE_FEATURES[j]


@each_fuser
def test_all_alert_is_low_and_all_drowsy_is_high(config) -> None:
    fuser = fitted(config)
    low = fuser.run(make_batch(np.zeros((3, 6)))).index
    high = fuser.run(make_batch(np.ones((3, 6)))).index
    assert np.all(low < 31) and np.all(high >= 61)


def test_config_round_trip_rebuilds_the_fitted_fuser() -> None:
    batch = make_batch(random_scores(80, seed=5))
    for config in VARIANTS:
        fuser = fitted(config)
        rebuilt = build_fuser(json.loads(json.dumps(to_config(fuser))))
        assert np.array_equal(fuser.run(batch).index, rebuilt.run(batch).index, equal_nan=True), config["name"]


# -------------------------------------------------------- known single values
def test_power_mean_limits_and_special_cases() -> None:
    s, w = np.array([[0.2, 0.4, 0.8, 0.1, 0.5, 0.3]]), np.array([30.0, 20, 15, 15, 10, 10])
    used, cov = np.ones((1, 6), bool), np.ones((1, 6))
    share = w / w.sum()

    def value(p: float) -> float:
        return float(PowerMean(p).combine(s, used, w, cov).index[0])

    assert value(1) == pytest.approx(100 * (share * s).sum())
    assert value(2) == pytest.approx(100 * math.sqrt((share * s ** 2).sum()))
    assert value(0) == pytest.approx(100 * math.exp((share * np.log(s)).sum()))
    assert value(-1) == pytest.approx(100 / (share / s).sum())
    assert value(math.inf) == pytest.approx(80) and value(-math.inf) == pytest.approx(10)
    grid = [value(p) for p in (-math.inf, -20, -1, 0, 1, 2, 20, math.inf)]
    assert grid == sorted(grid)
    s0 = s.copy()
    s0[0, 0] = 0.0
    assert PowerMean(0).combine(s0, used, w, cov).index[0] == 0.0
    assert PowerMean(-1).combine(s0, used, w, cov).index[0] == 0.0
    assert PowerMean(2).combine(np.zeros((1, 6)), used, w, cov).index[0] == 0.0


def test_evidential_matches_sequential_dempster_combination() -> None:
    rng = np.random.default_rng(2)
    rule = Evidential(max_reliability=0.7, max_ignorance=1.0)
    w = np.array([30.0, 20, 15, 15, 10, 10])
    for _ in range(20):
        s, cov = rng.random((1, 6)), rng.random((1, 6))
        out = rule.combine(s, np.ones((1, 6), bool), w, cov)
        r = 0.7 * w / 30 * cov[0]
        m = np.array([0.0, 0.0, 1.0])  # drowsy, alert, ignorance
        survived = 1.0
        for ri, si in zip(r, s[0]):
            e = np.array([ri * si, ri * (1 - si), 1 - ri])
            conflict = m[0] * e[1] + m[1] * e[0]
            m = np.array([m[0] * (e[0] + e[2]) + m[2] * e[0], m[1] * (e[1] + e[2]) + m[2] * e[1], m[2] * e[2]])
            m /= 1 - conflict
            survived *= 1 - conflict
        assert out.index[0] == pytest.approx(100 * (m[0] + m[2] / 2))
        assert out.extras["conflict"][0] == pytest.approx(1 - survived)
        assert out.extras["ignorance"][0] == pytest.approx(m[2])


def test_evidential_represents_missing_evidence_as_ignorance() -> None:
    fuser = build_fuser({"type": "evidential"})
    full = fuser.run(make_batch(np.full((1, 6), 0.9)))
    half = fuser.run(make_batch(np.full((1, 6), 0.9), coverage=np.full((1, 6), 0.55)))
    assert half.extras["ignorance"][0] > full.extras["ignorance"][0]
    assert half.confidence[0] < full.confidence[0]
    nothing = np.full((1, 6), np.nan)
    nothing[0, 5] = 0.9  # the weakest feature alone is not enough
    assert np.isnan(fuser.run(make_batch(nothing)).index[0])


def test_bayes_prior_mode_known_posterior() -> None:
    s = np.array([[1.0, 0.5, 0.5, 0.5, 0.5, 0.5]])
    out = NaiveBayes().combine(s, np.ones((1, 6), bool), np.ones(6), np.ones((1, 6)))
    assert out.index[0] == pytest.approx(100 / (1 + math.exp(-2)))
    fitted_rule = NaiveBayes().fit(np.r_[np.zeros((50, 6)), np.ones((50, 6))] * 0.5,
                                   np.ones((100, 6), bool), np.arange(100) >= 50)
    assert not fitted_rule.monotone and fitted_rule.drowsy_mean == (0.5,) * 6


def test_decorrelation_shares_the_weight_of_redundant_features() -> None:
    rng = np.random.default_rng(0)
    s = rng.random((2000, 6))
    s[:, 1] = s[:, 0]
    rule = Decorrelated(shrinkage=0.05).fit(s, np.ones_like(s, bool))
    w = rule.effective_weights(np.ones(6))
    assert w.sum() == pytest.approx(6)
    assert w[0] == pytest.approx(w[1]) and w[0] == pytest.approx(w[2] / 2, rel=0.15)
    off = rule.effective_weights(np.array([1.0, 0, 1, 1, 1, 1]))
    assert off[1] == 0 and off[0] == pytest.approx(off[2], rel=0.1)


def test_unfitted_stages_refuse_to_score() -> None:
    batch = make_batch(np.full((1, 6), 0.5))
    for config in ({"type": "decorrelated"}, {"type": "linear", "normaliser": {"kind": "zscore"}},
                   {"type": "linear", "normaliser": {"kind": "percentile"}}):
        with pytest.raises(RuntimeError, match="fit"):
            build_fuser(config).run(batch)


# ------------------------------------------------------------ temporal stages
def test_ema_time_constant_and_gap() -> None:
    fuser = build_fuser({"type": "linear", "smoothing": {"kind": "ema", "seconds": 4}})
    s = np.r_[np.zeros((1, 6)), np.ones((8, 6))]
    out = fuser.run(make_batch(s)).index
    assert out[4] == pytest.approx(100 * (1 - math.exp(-1)))
    s[2] = np.nan
    gap = fuser.run(make_batch(s)).index
    assert np.isnan(gap[2]) and gap[4] == pytest.approx(out[4])


def test_level_hysteresis_and_override() -> None:
    levels = build_fuser({"type": "linear"}).levels
    state, seen = 0, []
    for x in (30, 31, 28, 27, 26.9, 62, 57, 56.9, math.nan, 28):
        state = levels.step(state, x)
        seen.append(LEVELS[state])
    assert seen == ["green", "yellow", "yellow", "yellow", "green", "red", "red", "yellow", "unknown", "green"]
    fuser = build_fuser({"type": "linear"})
    out = fuser.update(FeatureVector(0.0, dict.fromkeys(CORE_FEATURES, 0.0), dict.fromkeys(CORE_FEATURES, 1.0), True))
    assert (out.level, out.override) == ("red", True)


# --------------------------------------------------------------- configuration
@pytest.mark.parametrize("config", [
    {}, {"type": "nope"}, {"type": "linear", "typo": 1}, {"type": "linear", "params": {"p": 1}},
    {"type": "linear", "weights": {"nose": 1}}, {"type": "linear", "weights": {"perclos": -1}},
    {"type": "linear", "smoothing": {"kind": "ema"}}, {"type": "linear", "levels": {"yellow_from": 70}},
    {"type": "linear", "gates": {"min_coverage": 2}}, {"type": "power", "params": {"p": "big"}},
    {"type": "linear", "normaliser": {"kind": "none"}}, {"type": "evidential", "params": {"max_reliability": 1}}])
def test_bad_configs_are_rejected(config) -> None:
    with pytest.raises(ValueError):
        build_fuser(config)


def test_zero_weight_switches_a_feature_off() -> None:
    for config in default_configs():
        weights = {f: 10.0 for f in CORE_FEATURES} | {"yawn": 0.0}
        fuser = fitted(config | {"weights": weights})
        a, b = np.full((1, 6), 0.4), np.full((1, 6), 0.4)
        b[0, CORE_FEATURES.index("yawn")] = 1.0
        assert fuser.run(make_batch(a)).index[0] == pytest.approx(fuser.run(make_batch(b)).index[0]), config["type"]


# ------------------------------------------------------------ fitting leakage
def test_fit_excludes_the_scored_recording(cached_recordings) -> None:
    refs = load_references("baseline")
    assert len(refs) == 25 and sum(r.alert for r in refs) == 18
    fuser = build_fuser({"type": "decorrelated", "normaliser": {"kind": "zscore"}})
    without = fit_fuser(fuser, refs, exclude="seq_A_alert")
    manual = fit_fuser(fuser, [r for r in refs if r.recording != "seq_A_alert"])
    everything = fit_fuser(fuser, refs)
    assert to_config(without) == to_config(manual) != to_config(everything)


def labelled(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.tile([False, True], 300)
    subjects = np.repeat([f"S{i}" for i in range(6)], 100)
    s = np.clip(rng.normal(0.3 + 0.4 * y[:, None], 0.2, (600, 6)), 0, 1)
    used = rng.random((600, 6)) > 0.1
    return LO + s * (HI - LO), used, y, subjects


@pytest.mark.parametrize("kind", ["logistic", "tree"])
def test_supervised_fusers_guard_against_leakage(kind) -> None:
    x, used, y, subjects = labelled()
    fuser = build_fuser({"type": kind})
    with pytest.raises(ValueError, match="staged"):
        fuser.fit(x, used, y, subjects, "staged")
    with pytest.raises(RuntimeError, match="not been fitted"):
        fuser.run(make_batch(np.zeros((1, 6))))
    model = fuser.fit(x, used, y, subjects, "dataset")
    with pytest.raises(LeakageError):
        model.for_subject("S0")
    with pytest.raises(LeakageError):
        model.run(make_batch(np.zeros((1, 6))))
    scorer = model.for_subject("new")
    out = scorer.run(make_batch(random_scores(100, seed=9)))
    known = np.isfinite(out.index)
    assert np.allclose(out.contributions[known].sum(axis=1), out.index[known])
    assert scorer.run(make_batch(np.full((1, 6), 0.9))).index[0] > 80 > 20 > scorer.run(make_batch(np.full((1, 6), 0.1))).index[0]
