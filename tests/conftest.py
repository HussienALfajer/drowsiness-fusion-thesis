"""Shared fixtures: synthetic caches with known answers, and the real cache."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from drowsyfusion.datasets import BASELINE_ROOT, iter_recordings
from drowsyfusion.extract import cache_path


VIDEOS = any((BASELINE_ROOT / "recordings").glob("*.mp4"))


def pytest_collection_modifyitems(items) -> None:
    """The videos show a person and are not in the repository. Whoever clones
    it should see skipped tests, not broken ones."""
    if not VIDEOS:
        skip = pytest.mark.skip(reason="baseline videos not present")
        for item in items:
            if item.get_closest_marker("videos"):
                item.add_marker(skip)


def make_cache(seconds: float = 120.0, fps: float = 30.0, calibration_s: float = 10.0,
               closed: list[tuple[float, float]] | None = None,
               invalid: list[tuple[float, float]] | None = None,
               blinks: list[tuple[float, float]] | None = None,
               long_closures: list[tuple[float, float]] | None = None,
               yawns: list[float] | None = None, head_drops: list[float] | None = None) -> pd.DataFrame:
    """A cache table with exactly the given structure.

    `closed`/`invalid`: time intervals of P80-closed / invalid frames.
    `blinks`/`long_closures`: (end time, duration ms) — emitted on the first
    frame at or after end + 40 ms. `yawns`/`head_drops`: emission times.
    """
    t = np.arange(0.0, seconds, 1.0 / fps)
    n = len(t)
    calibrating = t < calibration_s
    valid = np.ones(n, bool)
    for a, b in invalid or []:
        valid &= ~((t >= a) & (t < b))
    is_closed = np.zeros(n, bool)
    for a, b in closed or []:
        is_closed |= (t >= a) & (t < b)
    frame = pd.DataFrame({
        "t": t, "frame": np.arange(n), "calibrating": calibrating,
        "frame_valid": valid, "mouth_ok": valid, "pose_ok": valid,
        "perclos_fed": ~calibrating,
        "perclos_closed": np.where(valid, is_closed.astype(float), np.nan),
        "blink_fed": ~calibrating & valid,
        "blink_end": False, "long_closure_end": False, "yawn_end": False, "head_drop_end": False,
        "closure_stop": np.nan, "closure_duration_ms": np.nan, "closure_min_ear": np.nan,
        "ear_mean": np.where(is_closed, 0.08, 0.30), "eye_state": np.where(is_closed, "CLOSED", "OPEN"),
        "dpitch": 0.0, "dyaw": 0.0,
    })

    def emit(at: float) -> int:
        return int(np.searchsorted(t, at - 1e-9))

    for column, events in (("blink_end", blinks), ("long_closure_end", long_closures)):
        for end, ms in events or []:
            i = emit(end + 0.04)
            frame.loc[i, column] = True
            frame.loc[i, ["closure_stop", "closure_duration_ms", "closure_min_ear"]] = [end, ms, 0.08]
    for column, events in (("yawn_end", yawns), ("head_drop_end", head_drops)):
        for at in events or []:
            frame.loc[emit(at), column] = True
    return frame


@pytest.fixture(scope="session")
def cached_recordings():
    recordings = [r for r in iter_recordings("baseline") if cache_path(r).is_file()]
    if len(recordings) < 25:
        pytest.skip("feature cache incomplete; run `python -m drowsyfusion extract`")
    return recordings
