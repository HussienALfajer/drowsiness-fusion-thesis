"""Extraction on the short consented example clip (decodes through MediaPipe)."""
from __future__ import annotations

import os
import shutil

import pytest

from drowsyfusion.datasets import BASELINE_ROOT, Recording
from drowsyfusion.extract import cache_path, extract, is_fresh, load_cache
from blinkdetect.config import Settings

CLIP = BASELINE_ROOT / "examples" / "sample_clip.mp4"


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    # A copy, so the staleness test can touch it without touching baseline/.
    video = tmp_path_factory.mktemp("video") / CLIP.name
    shutil.copy2(CLIP, video)
    recording = Recording(id="sample_clip", dataset="test", subject="P1", video=video,
                          truth=None, scenario="control", label_kind="staged")
    root = tmp_path_factory.mktemp("cache")
    return recording, root, extract(recording, root=root)


def test_extract_writes_one_row_per_frame(example) -> None:
    recording, root, result = example
    assert not result.skipped and result.frames > 100
    cache = load_cache(recording, root)
    assert len(cache) == result.frames
    assert cache["t"].is_monotonic_increasing
    # Media time: the clip's duration, not the decoding time.
    assert cache["t"].iloc[-1] == pytest.approx((result.frames - 1) / cache.attrs["meta"]["fps"], rel=0.02)
    assert cache["calibrating"].iloc[0]


def test_perclos_tap_never_fires_during_calibration(example) -> None:
    recording, root, _ = example
    cache = load_cache(recording, root)
    # The clip is shorter than the 10 s eye calibration, so nothing is fed.
    assert not (cache["perclos_fed"] & cache["calibrating"]).any()
    assert not (cache["blink_fed"] & cache["calibrating"]).any()


def test_second_run_is_a_noop_and_staleness_detected(example) -> None:
    recording, root, _ = example
    settings = Settings.load()
    assert is_fresh(recording, settings, root)
    assert extract(recording, root=root).skipped
    path = cache_path(recording, root)
    stat = recording.video.stat()
    os.utime(recording.video, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    assert not is_fresh(recording, settings, root)
    assert path.is_file()
