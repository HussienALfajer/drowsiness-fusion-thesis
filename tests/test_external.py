"""Adapters and the labelled evaluation, on synthetic folders with the layout of
the datasets. No licensed data is needed or used."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from blinkdetect.config import Settings
from conftest import make_cache

from drowsyfusion import datasets, external
from drowsyfusion.__main__ import main
from drowsyfusion.datasets import BASELINE_ROOT, Recording, get_dataset
from drowsyfusion.experiments import labelled
from drowsyfusion.external import DatasetError, Drozy, UtaRldd, configured_root, kss_class
from drowsyfusion.extract import AUTOMATIC_CALIBRATION_S, extract, is_fresh, load_cache, settings_for


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


@pytest.fixture
def uta(tmp_path: Path) -> Path:
    for fold, participant in ((1, "01"), (1, "02"), (2, "13")):
        for stem, suffix in (("0", ".mov"), ("5", ".MP4"), ("10", ".mp4")):
            touch(tmp_path / f"Fold{fold}_part1" / participant / f"{stem}{suffix}")
    touch(tmp_path / "Fold1_part1" / "01" / "readme.txt")
    return tmp_path


def test_uta_rldd_labels_subjects_and_folds(uta: Path) -> None:
    recs = {r.id: r for r in UtaRldd(uta).recordings()}
    assert len(recs) == 9
    assert {recs[f"01_{s}"].scenario for s in ("0", "5", "10")} == {"alert", "low_vigilant", "drowsy"}
    assert recs["01_0"].scenario == "alert" and recs["01_10"].scenario == "drowsy"
    assert recs["13_5"].fold == "2" and recs["13_5"].subject == "13"
    assert {r.label_kind for r in recs.values()} == {"dataset"}
    assert {r.calibration for r in recs.values()} == {"automatic"}


def test_uta_rldd_refuses_ambiguous_or_wrong_folders(uta: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    touch(uta / "Fold3" / "01" / "0.mp4")
    with pytest.raises(DatasetError, match="two videos"):
        UtaRldd(uta).recordings()
    with pytest.raises(DatasetError, match="no videos"):
        UtaRldd(tmp_path_factory.mktemp("empty")).recordings()


def test_drozy_reads_kss_and_skips_missing_tests(tmp_path: Path) -> None:
    (tmp_path / "KSS.txt").write_text("3 6 7\n2 0 9\n", encoding="utf-8")
    for stem in ("1-1", "1-2", "1-3", "2-1", "2-2", "2-3"):
        touch(tmp_path / "videos_i8" / f"{stem}.mp4")
    recs = {r.id: r for r in Drozy(tmp_path).recordings()}
    assert set(recs) == {"1-1", "1-2", "1-3", "2-1", "2-3"}
    assert (recs["2-3"].kss, recs["2-3"].scenario, recs["2-3"].subject) == (9, "drowsy", "S02")
    touch(tmp_path / "videos_i8" / "9-1.mp4")
    with pytest.raises(DatasetError, match="subject 9"):
        Drozy(tmp_path).recordings()


def test_kss_classes_follow_uta_rldd() -> None:
    assert [kss_class(k) for k in range(1, 10)] == ["alert"] * 3 + ["unassigned"] * 2 + ["low_vigilant"] * 2 + ["drowsy"] * 2
    with pytest.raises(ValueError):
        kss_class(0)


def test_configuration(tmp_path: Path, uta: Path) -> None:
    config = tmp_path / "datasets.json"
    assert configured_root("uta_rldd", config) is None
    config.write_text(json.dumps({"uta_rldd": str(uta)}), encoding="utf-8")
    assert configured_root("uta_rldd", config) == uta
    assert configured_root("drozy", config) is None
    config.write_text(json.dumps({"uta_rldd": str(tmp_path / "gone")}), encoding="utf-8")
    with pytest.raises(DatasetError, match="does not exist"):
        configured_root("uta_rldd", config)
    config.write_text("{", encoding="utf-8")
    with pytest.raises(DatasetError, match="not a JSON object"):
        configured_root("uta_rldd", config)


@pytest.mark.videos
def test_datasets_command_reports_absent_data(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                              capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(external, "CONFIG", tmp_path / "none.json")
    assert main(["datasets"]) == 0
    out = capsys.readouterr().out
    assert "baseline: 25 recordings" in out and "uta_rldd: not present" in out
    assert main(["run", str(datasets.REPO_ROOT / "experiments" / "labelled" / "uta_rldd.json")]) == 1
    assert "none extracted" in capsys.readouterr().err


@pytest.mark.videos
def test_guided_recordings_keep_the_baseline_settings() -> None:
    cfg = Settings.load()
    guided = get_dataset("baseline").recordings()[0]
    assert settings_for(guided, cfg) is cfg


def test_automatic_calibration_on_a_real_video(tmp_path: Path) -> None:
    source = BASELINE_ROOT / "recordings" / "seq_A_alert.mp4"
    if not source.is_file():
        pytest.skip("baseline videos not present")
    folder = tmp_path / "uta" / "Fold1" / "07"
    folder.mkdir(parents=True)
    shutil.copy2(source, folder / "0.mp4")
    rec = UtaRldd(tmp_path / "uta").recordings()[0]
    cache_root = tmp_path / "cache"
    extract(rec, root=cache_root)
    assert is_fresh(rec, Settings.load(), cache_root)
    cache = load_cache(rec, cache_root)
    calibration = cache.attrs["meta"]["calibration"]
    assert calibration["kind"] == "automatic" and calibration["eyes_fallback"] is False
    end = cache.loc[cache["calibrating"], "t"].max()
    assert end == pytest.approx(AUTOMATIC_CALIBRATION_S, abs=0.2)


# --------------------------------------------------------- labelled evaluation
class Synthetic:
    """Six subjects; drowsy videos have more closed time and long closures."""

    name = "synthetic"

    def __init__(self, root: Path) -> None:
        self.root = root

    def recordings(self) -> list[Recording]:
        return [Recording(id=f"{s}_{label}", dataset=self.name, subject=s, video=self.root / "none.mp4", truth=None,
                          scenario=label, label_kind="dataset") for s in "ABCDEF" for label in ("alert", "low_vigilant", "drowsy")]


@pytest.fixture
def synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Synthetic:
    dataset = Synthetic(tmp_path)
    caches = {}
    for i, r in enumerate(dataset.recordings()):
        strength = {"alert": 0, "low_vigilant": 2, "drowsy": 5}[r.scenario]
        starts = np.linspace(15, 110, strength) if strength else []
        long = [(float(a) + 2.0, 2000.0) for a in starts]
        blinks = [(float(t), 120.0 + 10 * (i % 3)) for t in np.arange(12, 118, 5.0)]
        caches[r.id] = make_cache(120, closed=[(e - 2.0, e) for e, _ in long], long_closures=long, blinks=blinks)
        touch(tmp_path / f"{r.id}.parquet")
    datasets.dataset_names()
    monkeypatch.setitem(datasets._DATASETS, "synthetic", dataset)
    monkeypatch.setattr(labelled, "cache_path", lambda r: tmp_path / f"{r.id}.parquet")
    monkeypatch.setattr(labelled, "load_cache", lambda r: caches[r.id])
    return dataset


def test_labelled_evaluation_leaves_subjects_out(synthetic: Synthetic, tmp_path: Path) -> None:
    config = {"name": "t", "dataset": "synthetic", "truth": "synthetic", "step_s": 1.0, "kss_window_s": 300,
              "bootstrap": {"n": 50, "seed": 1}}
    summary = labelled.run_labelled(config, tmp_path / "out")
    assert summary["subjects"] == 6 and summary["episodes"] == 18
    import pandas as pd
    systems = pd.read_csv(tmp_path / "out" / "systems.csv").set_index("system")
    assert {"linear", "logistic", "tree"} <= set(systems.index)
    assert systems.loc["linear", "auc"] == pytest.approx(1.0)
    assert systems.loc["logistic", "auc"] == pytest.approx(1.0)
    assert systems.loc["linear", "spearman_label"] > 0.8
    assert len(pd.read_csv(tmp_path / "out" / "subjects.csv")) == 6 * len(systems)


def test_labels_carry_no_signal_when_shuffled_within_nobody(synthetic: Synthetic) -> None:
    """The scored subject's own labels must not influence its index."""
    batches, found = labelled.load("synthetic", 1.0, 300)
    before = labelled.score("logistic", batches, found, "dataset")["A_drowsy"].index
    swap = {"alert": "drowsy", "drowsy": "alert", "low_vigilant": "low_vigilant"}
    changed = [labelled.Episode(e.recording, e.subject, swap[e.label], None, e.start, e.end) if e.subject == "A" else e
               for e in found]
    after = labelled.score("logistic", batches, changed, "dataset")["A_drowsy"].index
    np.testing.assert_array_equal(before, after)


@pytest.mark.videos
def test_labelled_refuses_staged_and_single_subject_data(synthetic: Synthetic, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="staged"):
        labelled.load("baseline", 1.0, 300)
    only = [r for r in synthetic.recordings() if r.subject == "A"]
    monkeypatch.setattr(synthetic, "recordings", lambda: only)
    with pytest.raises(labelled.MissingData, match="at least two"):
        labelled.load("synthetic", 1.0, 300)


def test_kss_reports_become_episodes(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = Recording("s", "own", "P02", Path("x"), None, "self_report", "self_report")
    monkeypatch.setattr(labelled, "kss_reports", lambda _: [{"t": 700.0, "value": 8}, {"t": 0.0, "value": 3},
                                                            {"t": 300.0, "value": 5}])
    e = labelled.episodes(rec, 300.0)
    assert [(x.label, x.start, x.end) for x in e] == [("alert", -300.0, 0.0), ("unassigned", 0.0, 300.0), ("drowsy", 400.0, 700.0)]


@pytest.mark.videos
def test_a_wrong_folder_is_explained_and_hides_nothing_else(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from drowsyfusion import external
    from drowsyfusion.api.app import create_app
    config = tmp_path / "datasets.json"
    config.write_text(json.dumps({"drozy": str(tmp_path / "nowhere")}), encoding="utf-8")
    monkeypatch.setattr(external, "CONFIG", config)
    with TestClient(create_app(dist=tmp_path)) as client:
        listed = {d["name"]: d["recordings"] for d in client.get("/api/datasets").json()}
        assert listed["baseline"] == 25 and listed["drozy"] == 0
        answer = client.get("/api/recordings?dataset=drozy")
    assert answer.status_code == 409
    assert answer.json()["detail"]["code"] == "dataset.config"
    assert "nowhere" in answer.json()["detail"]["message_de"]
