from __future__ import annotations

import pytest

from drowsyfusion.datasets import SCENARIOS, dataset_names, get_dataset, iter_recordings, scenario_of


@pytest.mark.videos
def test_baseline_dataset_has_25_recordings_with_truth() -> None:
    recordings = get_dataset("baseline").recordings()
    assert len(recordings) == 25
    assert all(r.truth is not None and r.truth.is_file() for r in recordings)
    assert {r.subject for r in recordings} == {"P1"}
    assert {r.label_kind for r in recordings} == {"staged"}


def test_scenarios_are_known_labels() -> None:
    assert scenario_of("seq_A_alert") == "alert"
    assert scenario_of("seq_E_combined") == "combined"
    assert scenario_of("closures") == "long_closures"
    assert scenario_of("glasses_on") == "control"
    assert {r.scenario for r in iter_recordings("baseline")} <= set(SCENARIOS)


def test_unknown_dataset_is_an_error() -> None:
    assert "baseline" in dataset_names()
    with pytest.raises(KeyError):
        get_dataset("nope")


@pytest.mark.videos
def test_only_filter() -> None:
    assert [r.id for r in iter_recordings("baseline", ["dim"])] == ["dim"]
