"""Experiment engine: generators, sensitivity analysis on functions with known
indices, metrics on synthetic series, and the resumable result store."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from drowsyfusion.evaluation.metrics import (agreement, auc, cohens_kappa, episodes, level_flips, ordering_tau,
                                             recording_metrics, summarise, total_variation)
from drowsyfusion.experiments import engine
from drowsyfusion.experiments.design import (dirichlet_weights, one_at_a_time, parse_subset, sensitivity_run,
                                             subset_name, subset_runs, subsets, weight_runs, window_runs)
from drowsyfusion.experiments.engine import Evaluator, ResultStore, effective_fuser, execute, make_run
from drowsyfusion.experiments.sensitivity import (morris_design, morris_effects, saltelli_design, scale,
                                                  sobol_indices)
from drowsyfusion.fusion.base import literature_anchors, literature_weights
from drowsyfusion.fusion.registry import build_fuser
from drowsyfusion.windows import CORE_FEATURES
from tests.test_fusion import make_batch


# ---------------------------------------------------------------- generators
def test_subsets_are_the_63_non_empty_ones() -> None:
    names = [subset_name(s) for s in subsets()]
    assert len(names) == len(set(names)) == 63
    assert all(parse_subset(subset_name(s)) == s for s in subsets())
    runs = subset_runs(["linear", "power"])
    assert len(runs) == 126
    assert runs["linear/PL"]["fuser"]["weights"]["yawn"] == 0.0


def test_dirichlet_is_seeded_and_sums_to_one() -> None:
    a, b, c = (dirichlet_weights(50, 1.0, s) for s in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.allclose(a.sum(axis=1), 1) and np.all(a >= 0)
    assert len(weight_runs(0.5, 10, 1.0, 0)) == 5 + 12 + 10


def test_one_at_a_time_changes_one_weight() -> None:
    base = literature_weights()
    runs = dict(one_at_a_time(0.5))
    assert len(runs) == 12
    for name, w in runs.items():
        changed = [f for f in CORE_FEATURES if w[f] != base[f]]
        assert changed == [name.split("/")[1]]
        assert w[changed[0]] == base[changed[0]] * (1.5 if name.endswith("plus") else 0.5)


def test_window_grid_and_rate_scaled_anchors() -> None:
    config = {"perclos_s": [30, 60], "blink_s": [60], "event_s": [60, 300], "uniform_s": [60], "anchor_scaling":
              ["fixed", "rate"], "ema_s": [5], "median_s": [5], "hysteresis": [0], "normalisers": ["zscore"]}
    runs = window_runs(config)
    assert len(runs) == 1 + 2 * (4 + 1) + 1 + 1 + 1 + 1
    scaled = effective_fuser(runs["grid/rate/60/60/60"])["normaliser"]["anchors"]
    lit = literature_anchors()
    assert scaled["yawn"][1] == pytest.approx(lit["yawn"][1] / 5)
    assert scaled["long_closure"][1] == pytest.approx(lit["long_closure"][1] / 2)
    assert tuple(scaled["perclos"]) == lit["perclos"]
    assert "normaliser" not in effective_fuser(runs["grid/fixed/60/60/60"])
    with pytest.raises(ValueError):
        make_run({"type": "linear"}, {"nose_s": 1})


def test_sensitivity_point_becomes_a_run() -> None:
    run = sensitivity_run({"w_yawn": 9.0, "blink_s": 40.0, "ema_s": 3.0}, "fixed")
    assert run["fuser"]["weights"]["yawn"] == 9.0 and run["fuser"]["weights"]["perclos"] == 30.0
    assert run["windows"]["blink_s"] == run["windows"]["blink_rate_s"] == 40.0
    assert run["fuser"]["smoothing"] == {"kind": "ema", "seconds": 3.0}


# --------------------------------------------------------------- sensitivity
def ishigami(x: np.ndarray, a: float = 7.0, b: float = 0.1) -> np.ndarray:
    return np.sin(x[:, 0]) + a * np.sin(x[:, 1]) ** 2 + b * x[:, 2] ** 4 * np.sin(x[:, 0])


def test_sobol_on_ishigami_matches_the_analytic_indices() -> None:
    a, b, pi = 7.0, 0.1, np.pi
    v1 = 0.5 * (1 + b * pi ** 4 / 5) ** 2
    v2 = a ** 2 / 8
    v13 = b ** 2 * pi ** 8 * (1 / 18 - 1 / 50)
    v = v1 + v2 + v13
    x = scale(saltelli_design(3, 4096, seed=1), np.array([[-pi, pi]] * 3))
    out = sobol_indices(ishigami(x), 3, bootstrap=200, seed=0)
    assert np.allclose(out["S1"], [v1 / v, v2 / v, 0.0], atol=0.02)
    assert np.allclose(out["ST"], [(v1 + v13) / v, v2 / v, v13 / v], atol=0.02)
    assert np.all(out["S1_lo"] <= out["S1"]) and np.all(out["ST"] <= out["ST_hi"])


def test_morris_on_a_linear_and_an_interacting_function() -> None:
    design = morris_design(4, 30, 8, seed=0)
    assert design.min() >= 0 and design.max() <= 1
    x = design.reshape(-1, 4)
    out = morris_effects(design, (3 * x[:, 0] - 2 * x[:, 1] + 5 * x[:, 2] * x[:, 3]).reshape(30, 5))
    assert out["mu"][:2] == pytest.approx([3, -2]) and out["mu_star"][:2] == pytest.approx([3, 2])
    assert out["sigma"][:2] == pytest.approx([0, 0], abs=1e-9) and np.all(out["sigma"][2:] > 0.5)
    steps = np.count_nonzero(np.diff(design, axis=1), axis=2)
    assert np.all(steps == 1)


# ------------------------------------------------------------------- metrics
def test_counting_metrics() -> None:
    assert level_flips(np.array([0, 1, 1, 0, 2, 2, 1, 3])) == 3
    assert episodes(np.array([True, True, False, True, False])) == 2
    assert total_variation(np.array([1.0, 3.0, np.nan, 2.0])) == 3.0
    assert cohens_kappa(np.array([1, 1, 2, 2]), np.array([1, 1, 2, 2])) == 1.0
    assert cohens_kappa(np.array([1, 1, 2, 2]), np.array([1, 2, 1, 2])) == 0.0
    assert cohens_kappa(np.array([1, 1]), np.array([1, 1])) == 1.0
    assert auc(np.array([2.0, 3.0]), np.array([1.0, 2.0])) == 0.875
    ordered = np.array(["control", "frequent_blinks", "yawns", "long_closures", "combined"])
    assert ordering_tau(np.arange(5.0), ordered) == pytest.approx(1.0)
    assert ordering_tau(-np.arange(5.0), ordered) == pytest.approx(-1.0)
    assert ordering_tau(np.ones(5), ordered) == 0.0


def test_recording_metrics_and_summary_on_a_known_series() -> None:
    fuser = build_fuser({"type": "linear"})
    s = np.r_[np.zeros((10, 6)), np.full((10, 6), 0.5), np.full((5, 6), 1.0), np.full((5, 6), np.nan)]
    batch = make_batch(s)
    m = recording_metrics(fuser.run(batch), batch.in_segment)
    assert (m["segment_s"], m["scored_s"]) == (30.0, 25.0)
    assert m["median"] == pytest.approx(50.0) and m["max"] == pytest.approx(100.0)
    assert m["share_yellow"] == pytest.approx(0.6) and m["share_red"] == pytest.approx(0.2)
    assert (m["flips"], m["red_episodes"]) == (2, 1) and m["variation"] == pytest.approx(100.0)
    empty = recording_metrics(fuser.run(make_batch(np.full((4, 6), np.nan))), np.ones(4, bool))
    assert empty["scored_s"] == 0 and np.isnan(empty["median"])
    rows = pd.DataFrame([{"scenario": sc} | m | {"median": v} for sc, v in
                         (("control", 10.0), ("alert", 20.0), ("yawns", 40.0), ("combined", 60.0))])
    out = summarise(rows)
    assert out["separation_auc"] == 1.0 and out["contrast"] == pytest.approx(35.0)
    assert out["alert_red_per_h"] == pytest.approx(2 / (50 / 3600))
    assert out["flips_per_min"] == pytest.approx(8 / (100 / 60))


def test_agreement_of_an_index_with_itself(cached_recordings) -> None:
    ev = Evaluator("baseline")
    rows = ev.evaluate(make_run({"type": "linear"}))
    assert len(rows) == 25
    scored = rows["scored_s"] > 0
    assert np.all(rows.loc[scored, "mae_ref"] == 0) and np.all(rows.loc[scored, "kappa_ref"] == 1)


# --------------------------------------------------------------------- store
def test_finished_runs_are_not_computed_again(cached_recordings, tmp_path, monkeypatch) -> None:
    calls: list[int] = []
    original = Evaluator.evaluate

    def counting(self, run):
        calls.append(1)
        return original(self, run)

    monkeypatch.setattr(Evaluator, "evaluate", counting)
    runs = {"a": make_run({"type": "linear"}), "b": make_run({"type": "power"})}
    quiet = {"jobs": 1, "root": tmp_path, "progress": lambda _: None}
    first = execute("t", runs, **quiet)
    assert len(calls) == 2 and set(first["run"]) == {"a", "b"} and len(first) == 50
    again = execute("t", runs, **quiet)
    assert len(calls) == 2
    pd.testing.assert_frame_equal(first, again)
    changed = runs | {"b": make_run({"type": "power", "params": {"p": 3}})}
    execute("t", changed, **quiet)
    assert len(calls) == 3  # only the changed run
    store = ResultStore("t", tmp_path)
    assert store.load()["run_id"].nunique() == 2  # the old "b" is gone
    assert set(store.manifest()["runs"]) == {"a", "b"}
    monkeypatch.setattr(engine, "code_hash", lambda: "different code")
    execute("t", changed, **quiet)
    assert len(calls) == 5
