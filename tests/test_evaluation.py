"""PLAN-05: rank tests on published examples, selection without leakage,
disturbances that replay the frozen baseline exactly, response measures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import VIDEOS

from drowsyfusion.datasets import iter_recordings
from drowsyfusion.evaluation import systems as sy
from drowsyfusion.evaluation.inference import (bootstrap_recordings, friedman, holm, nemenyi_cd, pairwise_wilcoxon,
                                               pareto_front, rank_biserial)
from drowsyfusion.evaluation.metrics import auc
from drowsyfusion.evaluation.perturb import (Perturbation, calibration_end, inject_closed_time, inject_event,
                                             lengthen_blinks, perturb, replay)
from drowsyfusion.evaluation.response import latency, monotonicity
from drowsyfusion.experiments.compare_fusers import booktabs, de, index_spread, level_accuracy, placement
from drowsyfusion.experiments.robustness import deviation, without_feature
from drowsyfusion.extract import cache_path, load_cache
from drowsyfusion.fusion.base import batch_from_cache
from drowsyfusion.fusion.registry import Reference, build_fuser
from drowsyfusion.windows import CORE_FEATURES
from tests.test_fusion import make_batch, random_scores


# ---------------------------------------------------------------- inference
def test_nemenyi_critical_difference_matches_demsar() -> None:
    # Demsar (2006), section 3.2.2: 4 classifiers, 14 data sets, q = 2.569.
    assert nemenyi_cd(4, 14) == pytest.approx(2.569 * np.sqrt(4 * 5 / (6 * 14)), abs=2e-3)


def test_friedman_ranks_and_cliques() -> None:
    n = 12
    table = pd.DataFrame({"a": np.arange(n) + 3.0, "b": np.arange(n) + 2.0, "c": np.arange(n) + 1.0})
    res = friedman(table)
    assert res.mean_ranks == (1.0, 2.0, 3.0) and res.blocks == n
    assert res.statistic == pytest.approx(2 * n)  # n (k - 1) for perfect agreement
    assert res.p_value < 1e-4
    assert res.critical_difference < 1 and res.cliques() == []
    assert friedman(table, higher_is_better=False).mean_ranks == (3.0, 2.0, 1.0)
    table.loc[0, "b"] = np.nan
    assert friedman(table).blocks == n - 1
    tied = pd.DataFrame(np.ones((5, 3)), columns=list("abc"))
    assert friedman(tied).p_value == 1.0


def test_holm_is_monotone_and_keeps_missing_values() -> None:
    out = holm([0.01, 0.04, np.nan, 0.03])
    assert out[[0, 1, 3]] == pytest.approx([0.03, 0.06, 0.06]) and np.isnan(out[2])


def test_wilcoxon_and_effect_size() -> None:
    assert rank_biserial(np.array([1.0, 2.0, 3.0])) == 1.0
    assert rank_biserial(np.array([1.0, -1.0])) == 0.0
    assert rank_biserial(np.array([3.0, -1.0, 2.0])) == pytest.approx((5 - 1) / 6)
    x = np.arange(10.0)
    res = pairwise_wilcoxon(pd.DataFrame({"a": x + 1, "b": x, "c": x}))
    row = res.set_index(["a", "b"])
    assert row.loc[("a", "b"), "effect"] == 1.0 and row.loc[("a", "b"), "p"] < 0.01
    assert row.loc[("b", "c"), "p"] == 1.0 and row.loc[("b", "c"), "n_nonzero"] == 0


def test_bootstrap_keeps_strata_and_is_paired_by_seed() -> None:
    strata = ["x"] * 4 + ["y"] * 6
    draws = bootstrap_recordings(strata, lambda i: np.array([(i < 4).sum(), i.sum()]), 50, 3)
    assert np.all(draws[:, 0] == 4)
    assert np.array_equal(draws, bootstrap_recordings(strata, lambda i: np.array([(i < 4).sum(), i.sum()]), 50, 3))


def test_pareto_front() -> None:
    pts = np.array([[1, 5], [2, 4], [1, 4], [3, 1], [2, 4]])
    assert pareto_front(pts).tolist() == [True, True, False, True, True]


# --------------------------------------------------------- derived measures
def test_placement_averages_to_the_auc() -> None:
    rng = np.random.default_rng(0)
    alert = np.r_[np.ones(9, bool), np.zeros(6, bool)]
    m = np.round(rng.random(15) + 0.3 * ~alert, 1)
    m[3] = np.nan
    p = placement(m, alert)
    expected = auc(m[~alert], m[alert])
    assert np.nanmean(p[alert]) == pytest.approx(expected) and np.nanmean(p[~alert]) == pytest.approx(expected)
    assert np.isnan(p[3])


def test_level_accuracy_and_spread() -> None:
    assert level_accuracy(np.array([0.25, 0.25]), np.array([True, False])).tolist() == [0.75, 0.25]
    assert index_spread(np.r_[np.linspace(0, 100, 101), np.nan]) == pytest.approx(90)


def test_latency_cases() -> None:
    t = np.arange(0, 20.0)
    x = np.where(t < 10, 20.0, 30.0)
    assert latency(t, x, 7.5, 5, 30) == pytest.approx(2.5)
    assert latency(t, x, 7.5, 5, 2) == float("inf")
    assert latency(t, x, 7.5, 11, 30) == float("inf")
    x[7] = np.nan
    assert latency(t, x, 7.5, 5, 30) is None
    assert latency(t, x, -1, 5, 30) is None


def test_monotonicity_counts_decreases_only_after_the_event() -> None:
    fuser = build_fuser({"type": "linear"})
    s = np.full((10, 6), 0.5)
    lower = s.copy()
    lower[2] = 0.1
    lower[8] = 0.4
    m = monotonicity(fuser.run(make_batch(s)), fuser.run(make_batch(lower)), since=5)
    assert m["samples"] == 5 and m["violations"] == 1
    assert m["worst_drop"] == pytest.approx(10) and m["mean_change"] == pytest.approx(-2)


def test_german_table_numbers() -> None:
    assert de(-0.001) == "$0{,}00$" and de(-1.5, 1) == "$-1{,}5$" and de(np.nan) == "--"
    text = booktabs([["a", "1"], [], ["b", "2"]], ["x", "y"], "lr")
    assert text.count("\\midrule") == 2 and text.count("\\\\") == 3


# ---------------------------------------------------------------- selection
def _references(n: int = 8, seed: int = 0) -> tuple[list[Reference], np.ndarray]:
    rng = np.random.default_rng(seed)
    refs, scenario = [], []
    for i in range(n):
        drowsy = i % 2 == 1
        level = 0.55 if drowsy else 0.3
        refs.append(Reference(f"r{i}", make_batch(np.clip(rng.normal(level, 0.15, (40, 6)), 0, 1)), not drowsy, drowsy))
        scenario.append("combined" if drowsy else "alert")
    return refs, np.array(scenario)


SPEC = {"params": {"power": [{"p": 2}, {"p": 4}]}, "normalisers": ["anchors", "zscore"], "feature_sets": ["PLDGKR", "LDGKR"]}


def test_first_candidate_is_the_default() -> None:
    grid = sy.candidates("power", SPEC)
    assert len(grid) == 8 and grid[0]["params"] == {"p": 2} and grid[0]["normaliser"] == {"kind": "anchors"}
    assert min(grid[0]["weights"].values()) > 0 and sy.describe(grid[0]) == "p=2, anchors, PLDGKR"


def test_selection_never_sees_the_held_out_recording() -> None:
    refs, scenario = _references()
    default, tuned, _ = sy.select("power", SPEC, refs, scenario)
    assert set(tuned.configs) == {r.recording for r in refs} and default.configs["r0"]["params"] == {"p": 2}
    # Replacing the held-out recording by nonsense changes neither the chosen
    # configuration nor the fitted fuser that scores it.
    strange = Reference("r0", make_batch(np.ones((40, 6))), True, False)
    _, again, _ = sy.select("power", SPEC, [strange, *refs[1:]], scenario)
    assert again.configs["r0"] == tuned.configs["r0"]
    batch = make_batch(random_scores(30))
    a, b = tuned.fuser("r0", refs).run(batch), again.fuser("r0", [strange, *refs[1:]]).run(batch)
    assert np.array_equal(a.index, b.index, equal_nan=True)


def test_inner_medians_exclude_both_recordings() -> None:
    refs, _ = _references()
    config = {"type": "linear", "normaliser": {"kind": "zscore"}}
    m = sy.inner_medians(config, refs)
    assert np.all(np.isnan(np.diag(m))) and np.isfinite(m[0, 1])
    changed = [Reference("r0", make_batch(np.ones((40, 6))), True, False), *refs[1:]]
    assert sy.inner_medians(config, changed)[0, 1] == m[0, 1]
    assert sy.inner_medians(config, changed)[2, 1] != m[2, 1]


def test_systems_round_trip(tmp_path) -> None:
    refs, scenario = _references()
    default, tuned, best = sy.select("power", SPEC, refs, scenario)
    sy.save_systems([default, tuned], {"power": best}, tmp_path / "s.json")
    loaded = sy.load_systems(tmp_path / "s.json")
    assert [s.name for s in loaded] == ["power", "power_tuned"]
    assert loaded[1].configs == tuned.configs


# ------------------------------------------------------------- disturbances
@pytest.fixture(scope="module")
def cache() -> pd.DataFrame:
    if not VIDEOS:
        pytest.skip("baseline videos not present")
    recording = next(iter_recordings("baseline", ["seq_E_combined"]))
    if not cache_path(recording).is_file():
        pytest.skip("feature cache missing; run `python -m drowsyfusion extract`")
    return load_cache(recording)


def test_replay_reproduces_the_recording_exactly(cache) -> None:
    again = replay(cache)
    for name in cache.columns:
        pd.testing.assert_series_equal(cache[name], again[name], check_names=False)


def test_no_disturbance_changes_nothing(cache) -> None:
    out = perturb(cache, Perturbation("noise", 0.0))
    a, b = batch_from_cache(cache), batch_from_cache(out)
    assert np.array_equal(a.values, b.values, equal_nan=True) and np.array_equal(a.coverage, b.coverage)


def test_disturbances_act_after_the_calibration_and_are_seeded(cache) -> None:
    start = calibration_end(cache)
    assert start > 0
    noisy = perturb(cache, Perturbation("noise", 0.2, 1))
    pd.testing.assert_series_equal(noisy["ear_left"][:start], cache["ear_left"][:start])
    assert not np.allclose(noisy["ear_left"][start:], cache["ear_left"][start:], equal_nan=True)
    pd.testing.assert_series_equal(noisy["ear_left"], perturb(cache, Perturbation("noise", 0.2, 1))["ear_left"])
    dropped = perturb(cache, Perturbation("drop", 0.4, 1))
    assert len(dropped) == pytest.approx(start + 0.6 * (len(cache) - start), rel=0.05)
    slow = perturb(cache, Perturbation("fps", 10))
    assert np.median(np.diff(slow["t"][start:])) == pytest.approx(0.1, abs=0.02)
    lost = perturb(cache, Perturbation("face_loss", 12, 1))
    assert lost["face_detected"].sum() < cache["face_detected"].sum()
    squint = perturb(cache, Perturbation("false_closure", 6, 1))
    assert squint["long_closure_end"].sum() > cache["long_closure_end"].sum()
    with pytest.raises(ValueError):
        Perturbation("fog", 1)


def test_injections_add_exactly_what_they_say(cache) -> None:
    at = float(cache["t"].iloc[-1] * 0.7)
    for kind in ("yawn", "head_drop", "long_closure"):
        out = inject_event(cache, kind, at)
        assert out[f"{kind}_end"].sum() == cache[f"{kind}_end"].sum() + 1
    fed = cache["perclos_fed"].to_numpy(bool) & cache["perclos_closed"].notna().to_numpy()
    more = inject_closed_time(cache, 0.05)
    assert more["perclos_closed"][fed].mean() - cache["perclos_closed"][fed].mean() == pytest.approx(0.05, abs=1e-3)
    longer = lengthen_blinks(cache, 100)
    blink = cache["blink_end"].to_numpy(bool)
    assert np.allclose(longer["closure_duration_ms"][blink] - cache["closure_duration_ms"][blink], 100)


def test_deviation_matches_steps_not_frames() -> None:
    fuser = build_fuser({"type": "linear"})
    s = random_scores(50, missing=0)
    base = make_batch(s)
    shifted = make_batch(s)
    shifted.t[1:] += 0.03  # the exact frame of a step was lost
    before = fuser.run(base)
    d = deviation(before, fuser.run(shifted), 1.0, 0.0)
    assert d["mae"] == pytest.approx(0) and d["kappa"] == 1.0 and d["kept"] == 1.0
    s2 = np.clip(s, 0, 1) * 0.5
    d = deviation(fuser.run(make_batch(np.clip(s, 0, 1))), fuser.run(make_batch(s2)), 1.0, 0.0)
    assert d["bias"] < 0 and d["mae"] == pytest.approx(-d["bias"])


def test_without_feature_removes_only_that_feature() -> None:
    batch = make_batch(np.full((5, 6), 0.5))
    out = without_feature(batch, "yawn")
    j = CORE_FEATURES.index("yawn")
    assert np.isnan(out.values[:, j]).all() and np.isfinite(np.delete(out.values, j, axis=1)).all()
    assert np.isfinite(batch.values).all()
    assert build_fuser({"type": "linear"}).run(out).contributions[0, j] == 0
