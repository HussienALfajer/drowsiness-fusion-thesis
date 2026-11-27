"""Statistics helpers against closed-form answers."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from drowsyfusion.analysis.stats import (block_bootstrap_indices, cliffs_delta, cohens_d, kendall,
                                         percentile_ci, random_tie_ranks, spearman)


def _bivariate(rho: float, n: int, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
    return z[:, 0], z[:, 1]


def test_rank_correlations_match_the_gaussian_closed_form() -> None:
    x, y = _bivariate(0.6, 20000)
    assert spearman(x, y) == pytest.approx(6 / np.pi * np.arcsin(0.3), abs=0.02)
    assert kendall(x, y) == pytest.approx(2 / np.pi * np.arcsin(0.6), abs=0.02)


def test_rank_correlations_are_nan_for_constant_or_short_input() -> None:
    assert np.isnan(spearman(np.zeros(50), np.arange(50.0)))
    assert np.isnan(kendall(np.arange(5.0), np.arange(5.0)))
    x = np.r_[np.arange(50.0), np.nan]
    assert spearman(x, x) == pytest.approx(1.0)


def test_cliffs_delta_exact_and_gaussian() -> None:
    # pairs: (1,1)= (1,2)< (2,1)> (2,2)= (3,1)> (3,2)>  -> (3 - 1) / 6
    assert cliffs_delta(np.array([1.0, 2, 3]), np.array([1.0, 2])) == pytest.approx(1 / 3)
    assert cliffs_delta(np.array([5.0, 6]), np.array([1.0, 2])) == 1.0
    rng = np.random.default_rng(2)
    a, b = rng.normal(1.0, 1.0, 20000), rng.normal(0.0, 1.0, 20000)
    assert cliffs_delta(a, b) == pytest.approx(2 * norm.cdf(1 / np.sqrt(2)) - 1, abs=0.015)
    assert cohens_d(a, b) == pytest.approx(1.0, abs=0.03)
    assert np.isnan(cliffs_delta(np.array([np.nan]), b))


def test_block_bootstrap_keeps_groups_and_lengths() -> None:
    rng = np.random.default_rng(0)
    lengths = [100, 30, 250]
    idx = block_bootstrap_indices(lengths, 60, rng)
    assert len(idx) == sum(lengths)
    assert np.all((idx[:100] >= 0) & (idx[:100] < 100))
    assert np.all((idx[100:130] >= 100) & (idx[100:130] < 130))
    assert np.all((idx[130:] >= 130) & (idx[130:] < 380))
    again = block_bootstrap_indices(lengths, 60, np.random.default_rng(0))
    assert np.array_equal(idx, again)


def test_circular_blocks_give_every_sample_the_same_weight() -> None:
    rng = np.random.default_rng(3)
    counts = np.zeros(120)
    for _ in range(3000):
        counts += np.bincount(block_bootstrap_indices([120], 30, rng), minlength=120)
    share = counts / counts.mean()
    # a moving-block bootstrap would give the first and last sample ~1/3 of
    # the weight of a middle sample; the circular one keeps them level.
    assert share[:5].mean() == pytest.approx(1.0, abs=0.08)
    assert share[-5:].mean() == pytest.approx(1.0, abs=0.08)


def test_strata_resample_groups_only_within_their_stratum() -> None:
    rng = np.random.default_rng(4)
    lengths, strata = [10, 10, 10, 10], ["a", "a", "b", "b"]
    seen_a, seen_b = set(), set()
    for _ in range(200):
        idx = block_bootstrap_indices(lengths, 5, rng, strata)
        groups = idx // 10
        assert len(idx) == 40
        assert set(groups[:20]) <= {0, 1} and set(groups[20:]) <= {2, 3}
        seen_a |= set(groups[:20])
        seen_b |= set(groups[20:])
    assert seen_a == {0, 1} and seen_b == {2, 3}
    with pytest.raises(ValueError):
        block_bootstrap_indices(lengths, 5, rng, ["a"])


def test_random_tie_ranks_keep_the_order_of_distinct_values() -> None:
    x = np.array([3.0, 1, 1, 2, 3, 1])
    r = random_tie_ranks(x, np.random.default_rng(0))
    assert sorted(r) == list(range(6))
    assert r[[1, 2, 5]].max() < r[3] < r[[0, 4]].min()


def test_percentile_ci() -> None:
    lo, hi = percentile_ci(np.arange(1001.0))
    assert (lo, hi) == pytest.approx((25.0, 975.0))
    assert all(np.isnan(percentile_ci(np.array([1.0]))))
