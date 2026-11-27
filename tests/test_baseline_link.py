"""The thesis builds on the frozen baseline; these checks pin that link."""
from pathlib import Path

import blinkdetect
import drowsyfusion
from blinkdetect.fatigue import FEATURES, FatigueScorer

REPO = Path(__file__).resolve().parents[1]


def test_blinkdetect_is_the_vendored_copy() -> None:
    assert Path(blinkdetect.__file__).resolve().is_relative_to(REPO / "baseline")


def test_baseline_exposes_the_six_core_features() -> None:
    assert FEATURES == ("perclos", "long_closure", "blink_duration", "yawn", "head_drop", "blink_rate")
    assert FatigueScorer().weights["perclos"] == 30.0


def test_baseline_commit_is_recorded() -> None:
    assert len(drowsyfusion.BASELINE_COMMIT) == 40
    assert (REPO / "baseline" / "models" / "face_landmarker.task").is_file()
