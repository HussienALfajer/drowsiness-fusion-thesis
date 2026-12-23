"""The `run` command: config validation and a small end-to-end feature analysis on the real cache."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from drowsyfusion import runner
from drowsyfusion.analysis.report import run_feature_analysis
from drowsyfusion.datasets import REPO_ROOT, MissingData
from drowsyfusion.runner import load_config

CONFIG = REPO_ROOT / "experiments" / "02_feature_analysis.json"


def test_config_requires_name_kind_output(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"name": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="kind"):
        load_config(bad)
    assert load_config(CONFIG)["kind"] == "feature_analysis"


def test_feature_analysis_end_to_end(cached_recordings, tmp_path: Path) -> None:
    config = load_config(CONFIG)
    config["bootstrap"] = {**config["bootstrap"], "n": 3, "n_kendall": 2}
    summary = run_feature_analysis(config, tmp_path, progress=lambda _: None)
    assert summary["recordings"] == 25
    assert set(summary["review"]) == {"R1", "R2", "R3", "R4", "R5", "R6"}
    for name in ("corr_spearman", "availability", "effect_sizes", "distributions_core"):
        assert (tmp_path / f"{name}.pdf").is_file() or (tmp_path / f"{name}.csv").is_file()
    for name in ("corr_spearman", "availability", "effect_sizes", "distributions_core", "distributions_extended"):
        assert (tmp_path / f"{name}.pdf").is_file() and (tmp_path / f"{name}.png").is_file()
    text = (tmp_path / "findings.md").read_text(encoding="utf-8")
    assert "Truth used" in text and "R6" in text
    review = json.loads((tmp_path / "review.json").read_text(encoding="utf-8"))
    assert all(item["verdict"] in ("confirmed", "minor", "not_confirmed") for item in review)


def test_missing_videos_never_replace_the_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without this check a clone without videos computed from nothing and
    wrote over the committed results."""
    (tmp_path / "recordings").mkdir()
    for name in ("dim", "dark"):
        (tmp_path / "recordings" / f"{name}.truth.json").write_text("{}", encoding="utf-8")
    present: list[SimpleNamespace] = []
    monkeypatch.setattr(runner, "get_dataset", lambda _: SimpleNamespace(recordings=lambda: present))
    monkeypatch.setattr(runner, "BASELINE_ROOT", tmp_path)
    monkeypatch.setattr(runner, "_kinds", lambda: {"feature_analysis": lambda config, out: pytest.fail("was run")})
    with pytest.raises(MissingData, match="2 of 2 videos are missing"):
        runner.run(CONFIG)
    present.append(SimpleNamespace(id="dim"))
    with pytest.raises(MissingData, match="1 of 2 videos are missing"):
        runner.run(CONFIG)
