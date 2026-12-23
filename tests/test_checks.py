"""The counter-checks must remove exactly the false closures."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from drowsyfusion.experiments import checks


@pytest.fixture
def cache() -> pd.DataFrame:
    nan = np.nan
    return pd.DataFrame({"long_closure_end": [False, True, False, True], "closure_start": [nan, 1000.0, nan, 5000.0],
                         "closure_stop": [nan, 1800.0, nan, 5900.0]})


def _truth(monkeypatch, closures) -> None:
    monkeypatch.setattr(checks, "load_truth", lambda r: SimpleNamespace(long_closures=closures))


def test_only_closures_without_annotation_are_removed(monkeypatch, cache):
    _truth(monkeypatch, [(5100.0, 6000.0)])
    out, removed = checks.without_unannotated_closures(cache, None)
    assert removed == 1 and out["long_closure_end"].tolist() == [False, False, False, True]
    assert cache["long_closure_end"].sum() == 2  # the input is untouched


def test_an_empty_annotation_removes_all_and_a_missing_one_none(monkeypatch, cache):
    _truth(monkeypatch, [])
    assert checks.without_unannotated_closures(cache, None)[1] == 2
    _truth(monkeypatch, None)
    assert checks.without_unannotated_closures(cache, None)[1] == 0


def test_the_median_uses_the_first_scored_samples():
    x = np.array([np.nan, 1.0, np.nan, 3.0, 100.0, 100.0])
    assert checks.median_index(x, 2) == 2.0 and checks.median_index(x) == 51.5
    assert np.isnan(checks.median_index(np.array([np.nan])))
