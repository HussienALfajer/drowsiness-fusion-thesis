"""Feature analyses and the baseline review on synthetic series with known answers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from blinkdetect.config import FatigueSettings

from drowsyfusion.analysis.features import (Source, availability, correlation, descriptive, effect_sizes,
                                            event_lags, feature_table, group_blocks, lag_summary,
                                            mutual_information)
from drowsyfusion.analysis.review import (review_closure_overlap, review_false_long_closures,
                                          review_window_lengths, sub_score)
from drowsyfusion.truth import Truth, overlaps, parse_truth
from drowsyfusion.windows import WindowSpec

from conftest import make_cache


def _ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    e = rng.normal(size=n)
    out = np.empty(n)
    out[0] = e[0]
    for i in range(1, n):
        out[i] = phi * out[i - 1] + np.sqrt(1 - phi ** 2) * e[i]
    return out


def _table(n_rec: int = 12, n: int = 150, rho: float = 0.6, shift: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Autocorrelated pairs with Gaussian correlation `rho`; the second half
    of the recordings is scenario `drowsy`, with `a` shifted by `shift`."""
    rng = np.random.default_rng(seed)
    blocks = []
    for r in range(n_rec):
        u, v = _ar1(n, 0.9, rng), _ar1(n, 0.9, rng)
        a = u
        b = rho * u + np.sqrt(1 - rho ** 2) * v
        drowsy = r >= n_rec // 2
        blocks.append(pd.DataFrame({"recording": f"r{r}", "scenario": "drowsy" if drowsy else "alert",
                                    "subject": "S", "t": np.arange(n, dtype=float),
                                    "a": a + (shift if drowsy else 0.0), "b": b, "c": rng.normal(size=n),
                                    "avail_a": True, "avail_b": np.arange(n) % 4 != 0, "avail_c": True}))
    return pd.concat(blocks, ignore_index=True)


def test_correlation_ci_covers_the_true_rank_correlation() -> None:
    table = _table(rho=0.6)
    res = correlation(table, "spearman", features=("a", "b", "c"), n_boot=200, block=30, seed=1)
    ab = res[(res["a"] == "a") & (res["b"] == "b")].iloc[0]
    truth = 6 / np.pi * np.arcsin(0.3)
    assert ab.ci_lo < truth < ab.ci_hi
    assert ab.ci_lo < ab.r < ab.ci_hi
    ac = res[(res["a"] == "a") & (res["b"] == "c")].iloc[0]
    assert ac.ci_lo < 0 < ac.ci_hi
    assert res[(res["a"] == "a") & (res["b"] == "a")].iloc[0].r == 1.0


def test_block_bootstrap_is_wider_than_iid_for_autocorrelated_series() -> None:
    table = _table(rho=0.6)
    wide = correlation(table, "spearman", features=("a", "b"), n_boot=200, block=30, seed=1)
    narrow = correlation(table, "spearman", features=("a", "b"), n_boot=200, block=1, seed=1,
                         resample_recordings=False)
    w = wide.iloc[1].ci_hi - wide.iloc[1].ci_lo
    nw = narrow.iloc[1].ci_hi - narrow.iloc[1].ci_lo
    assert w > 1.5 * nw


def test_effect_size_ci_covers_the_true_shift() -> None:
    table = _table(shift=1.0, n_rec=16)
    res = effect_sizes(table, ("alert",), ("drowsy",), features=("a", "c"), n_boot=200, block=30, seed=2)
    a = res[res["feature"] == "a"].iloc[0]
    true_delta = 2 * norm.cdf(1 / np.sqrt(2)) - 1
    assert a.cliffs_lo < true_delta < a.cliffs_hi
    assert a.cohens_lo < 1.0 < a.cohens_hi
    c = res[res["feature"] == "c"].iloc[0]
    assert c.cliffs_lo < 0 < c.cliffs_hi


def test_mutual_information_ranks_dependence() -> None:
    table = _table(rho=0.9)
    mi = mutual_information(table, features=("a", "b", "c")).set_index(["a", "b"])["mi"]
    assert mi[("a", "b")] > 0.5
    assert mi[("a", "c")] < 0.05
    assert mi[("a", "b")] == pytest.approx(-0.5 * np.log(1 - 0.81), abs=0.15)  # Gaussian MI


def test_descriptive_and_availability() -> None:
    table = pd.DataFrame({"recording": "r", "scenario": "s", "subject": "S", "t": np.arange(5.0),
                          "x": [1.0, 2, 3, 4, np.nan], "avail_x": [True, True, True, True, False]})
    d = descriptive(table, "recording", features=("x",)).iloc[0]
    assert [d["n"], d["missing_share"], d["median"], d["iqr"]] == pytest.approx([4, 0.2, 2.5, 1.5])
    av = availability(table, features=("x",)).set_index("scenario")["available_share"]
    assert av["s"] == av["all"] == 0.8


def test_group_blocks_requires_contiguous_recordings() -> None:
    table = pd.DataFrame({"recording": ["a", "a", "b", "b", "b"], "scenario": ["x", "x", "y", "y", "y"]})
    assert group_blocks(table) == ([2, 3], ["x", "y"])
    with pytest.raises(ValueError):
        group_blocks(pd.DataFrame({"recording": ["a", "b", "a"], "scenario": ["x"] * 3}))


def test_truth_schema_versions() -> None:
    v1 = parse_truth({"version": 1, "blinks": [1.0]})
    assert v1.long_closures is None and v1.events("yawn") is None
    v2 = parse_truth({"version": 2, "blinks": [], "long_closures": [[3, 4], [1, 2]], "yawns": [], "head_drops": []})
    assert v2.long_closures == ((1.0, 2.0), (3.0, 4.0)) and v2.yawns == ()
    with pytest.raises(ValueError):
        parse_truth({"version": 2, "long_closures": [[2, 1]]})
    assert overlaps((1.5, 2.5), v2.long_closures) and not overlaps((2.1, 2.9), v2.long_closures)


# ----------------------------------------------------------- on synthetic caches
def _with_starts(cache: pd.DataFrame) -> pd.DataFrame:
    rows = cache["long_closure_end"] | cache["blink_end"]
    cache.loc[rows, "closure_start"] = cache.loc[rows, "closure_stop"] - cache.loc[rows, "closure_duration_ms"] / 1000.0
    return cache


def _truth(long_closures=()) -> Truth:
    return Truth(2, (), tuple(long_closures), (), ())


def test_feature_table_keeps_only_in_segment_samples() -> None:
    cache = make_cache(seconds=60.0, blinks=[(20.0 + 3 * i, 150.0) for i in range(8)])
    table = feature_table([Source("x", "alert", "S", cache)])
    assert table["t"].min() >= 10.0
    assert len(table) == pytest.approx(50, abs=1)
    assert np.isnan(table.loc[~table["avail_blink_rate"], "blink_rate"]).all()


def test_event_lag_of_a_long_closure() -> None:
    cache = _with_starts(make_cache(closed=[(40.0, 41.5)], long_closures=[(41.5, 1500.0)]))
    lags = event_lags([Source("x", "long_closures", "S", cache, _truth([(40.0, 41.5)]))])
    row = lags[lags["feature"] == "long_closure"].iloc[0]
    assert row.status == "crossed"
    assert row.lag_s == pytest.approx(1.54, abs=0.05)   # emitted 40 ms after the closure ends
    # a second event within the 120 s window finds the count already raised
    cache2 = _with_starts(make_cache(closed=[(40.0, 41.5), (70.0, 71.5)],
                                     long_closures=[(41.5, 1500.0), (71.5, 1500.0)]))
    lags2 = event_lags([Source("x", "long_closures", "S", cache2, _truth([(40.0, 41.5), (70.0, 71.5)]))])
    states = lags2[lags2["feature"] == "long_closure"]["status"].tolist()
    assert states == ["crossed", "already_above"]
    summary = lag_summary(lags2).set_index(["kind", "feature"]).loc[("long_closure", "long_closure")]
    assert (summary.events, summary.crossed, summary.already_above) == (2, 1, 1)


def test_review_window_lengths_matches_the_analytic_fraction() -> None:
    cache = make_cache(seconds=120.0, calibration_s=10.0)
    item = review_window_lengths([Source("x", "control", "S", cache)], WindowSpec.baseline(), FatigueSettings())
    rows = {r["feature"]: r for r in item.table}
    assert rows["yawn"]["full_window_share"] == 0.0
    assert rows["yawn"]["effective_fraction_mean"] == pytest.approx(55.0 / 300.0, abs=0.005)
    assert rows["perclos"]["full_window_share"] == pytest.approx(50.0 / 110.0, abs=0.01)
    assert item.verdict == "confirmed"


def test_review_closure_overlap_counts_shared_closed_time() -> None:
    cache = _with_starts(make_cache(closed=[(40.0, 42.0), (80.0, 81.0)], long_closures=[(42.0, 2000.0)]))
    src = Source("x", "long_closures", "S", cache)
    item = review_closure_overlap([src], feature_table([src]))
    assert item.table[0]["share"] == pytest.approx(2.0 / 3.0, abs=0.02)


def test_review_false_long_closure_lowers_perclos_when_removed() -> None:
    cache = _with_starts(make_cache(closed=[(50.0, 54.0)], long_closures=[(54.0, 4000.0)]))
    src = Source("sq", "yawns", "S", cache, _truth([]))   # annotated: no long closure at all
    item = review_false_long_closures([src], WindowSpec.baseline(), FatigueSettings(), focus="sq")
    row = item.table[0]
    assert row["false"] == 1
    assert row["perclos_max"] == pytest.approx(4.0 / 44.0, abs=0.01)   # 4 s closed in 44 s of window
    assert row["perclos_max_clean"] == 0.0
    assert item.numbers["focus_sub_score_shift_max"] > 0.1
    assert item.verdict == "confirmed"
    # the same closure annotated as real is not counted as false
    ok = Source("sq", "yawns", "S", cache, _truth([(50.0, 54.0)]))
    assert review_false_long_closures([ok], WindowSpec.baseline(), FatigueSettings(), focus="sq").verdict == "not_confirmed"


def test_sub_score_is_the_baseline_clip() -> None:
    s = sub_score("perclos", np.array([0.0, 0.075, 0.1125, 0.15, 0.5]))
    assert s == pytest.approx([0, 0, 0.5, 1, 1])
