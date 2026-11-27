"""Control group: the cache and the window module reproduce the baseline.

Every later comparison of fusion approaches rests on this. If it fails, the
thesis compares against a baseline it no longer computes.
"""
from __future__ import annotations

import numpy as np
import pytest

from drowsyfusion.extract import load_cache
from drowsyfusion.windows import CORE_FEATURES, core_features


def test_default_windows_equal_baseline_on_every_frame(cached_recordings) -> None:
    for recording in cached_recordings:
        cache = load_cache(recording)
        features = core_features(cache, step_s=None)
        seg = features["in_segment"].to_numpy()
        assert seg.any(), recording.id
        for name in CORE_FEATURES:
            mine = features[name].to_numpy()[seg]
            base = cache[f"bl_raw_{name}"].to_numpy()[seg]
            same = np.isclose(mine, base, rtol=1e-9, atol=1e-9) | (np.isnan(mine) & np.isnan(base))
            assert same.all(), f"{recording.id}/{name}: {np.count_nonzero(~same)} frames differ"
            avail = features[f"avail_{name}"].to_numpy()[seg] == cache[f"bl_avail_{name}"].to_numpy()[seg]
            assert avail.all(), f"{recording.id}/{name}: availability differs"


@pytest.mark.parametrize(("clip", "blinks", "max_index"), [
    ("reference_normal", 41, 40.881),   # baseline README, Aufgabe 12
    ("seq_A_alert", 24, 42.454),        # baseline README, A–E table
    ("slow_blink", None, 66.667),
])
def test_cache_reproduces_published_baseline_numbers(cached_recordings, clip, blinks, max_index) -> None:
    recording = next(r for r in cached_recordings if r.id == clip)
    cache = load_cache(recording)
    assert np.nanmax(cache["baseline_index"]) == pytest.approx(max_index, abs=5e-4)
    if blinks is not None:
        assert int(cache["blink_end"].sum()) == blinks


def test_cache_metadata_records_provenance(cached_recordings) -> None:
    meta = load_cache(cached_recordings[0]).attrs["meta"]
    assert meta["baseline_commit"].startswith("a6aeaa8")
    assert meta["label_kind"] == "staged"
    assert {"ear_open", "ear_closed", "calibrated"} <= set(meta["calibration"])


def test_taps_follow_the_pipeline_contract(cached_recordings) -> None:
    for recording in cached_recordings:
        cache = load_cache(recording)
        # PERCLOS and the blink machine are fed only after the eye phase ...
        assert not (cache["perclos_fed"] & cache["calibrating"]).any(), recording.id
        assert not (cache["blink_fed"] & cache["calibrating"]).any(), recording.id
        # ... and the blink machine only on valid frames.
        assert not (cache["blink_fed"] & ~cache["frame_valid"]).any(), recording.id
        assert cache["perclos_fed"].any(), recording.id
