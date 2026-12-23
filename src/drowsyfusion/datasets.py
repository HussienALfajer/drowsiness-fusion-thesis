"""Datasets and recordings: what can be extracted, and what truth comes with it.

A `Recording` is the unit every later stage works on: one video, one subject,
an optional truth file and a scenario label. Labels are *staged* scenario
labels for the baseline recordings (the person acted alert/drowsy on cue);
they are never drowsiness ground truth, and every consumer that uses them
must say so. Datasets with real labels plug in behind the same protocol:
`drowsyfusion.external` (UTA-RLDD, DROZY) and `drowsyfusion.sessions` (own
KSS study).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_ROOT = REPO_ROOT / "baseline"
DATA_ROOT = REPO_ROOT / "data"

# Staged scenario per baseline recording name. `control` = a robustness
# condition recorded while alert (light, distance, gaze, glasses, ...);
# `alert` is sequence A; the drowsy-cue scenarios are B–E plus `closures`,
# `slow_blink` and `yawning`, which were recorded as staged drowsiness cues.
_SEQUENCE_LABELS = {
    "seq_A_alert": "alert",
    "seq_B_frequent_blinks": "frequent_blinks",
    "seq_C_long_closures": "long_closures",
    "seq_D_yawns": "yawns",
    "seq_E_combined": "combined",
}
_CUE_LABELS = {
    "closures": "long_closures",
    "slow_blink": "slow_blinks",
    "yawning": "yawns",
}
SCENARIOS = ("control", "alert", "frequent_blinks", "long_closures", "slow_blinks", "yawns", "combined")
"""Every staged scenario label, in display order. The expected order of the
index is `drowsyfusion.evaluation.metrics.EXPECTED_RANK`."""


class MissingData(RuntimeError):
    """An experiment needs recordings that are not there."""


@dataclass(frozen=True)
class Recording:
    id: str
    dataset: str
    subject: str
    video: Path
    truth: Path | None
    scenario: str
    label_kind: str
    """What `scenario` is: `staged` (acted on cue), `self_report` (KSS) or
    `dataset` (labels shipped with a public dataset)."""
    cache: Path | None = None
    """Where the feature cache lies if not under `data/cache/` (own sessions
    are measured live and bring their cache along)."""
    calibration: str = "guided"
    """`guided`: the person followed the prompts of the baseline. `automatic`:
    nobody was instructed; `extract.settings_for` learns the open eye from the
    first minute instead."""
    kss: int | None = None
    """One KSS rating for the whole recording (DROZY)."""
    fold: str | None = None
    """The fold a public dataset assigns to the participant."""

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.id}"


class Dataset(Protocol):
    name: str

    def recordings(self) -> list[Recording]: ...


@dataclass(frozen=True)
class BaselineRecordings:
    """The 25 recordings of person P1 shipped with the baseline."""

    root: Path = BASELINE_ROOT / "recordings"
    name: str = "baseline"

    def recordings(self) -> list[Recording]:
        result = []
        for video in sorted(self.root.glob("*.mp4")):
            stem = video.stem
            truth = video.with_name(stem + ".truth.json")
            result.append(Recording(
                id=stem, dataset=self.name, subject="P1", video=video,
                truth=truth if truth.is_file() else None,
                scenario=scenario_of(stem), label_kind="staged"))
        return result


def scenario_of(stem: str) -> str:
    """Staged scenario of a baseline recording; unknown names are controls."""
    if stem in _SEQUENCE_LABELS:
        return _SEQUENCE_LABELS[stem]
    if stem in _CUE_LABELS:
        return _CUE_LABELS[stem]
    if re.fullmatch(r"[a-z0-9_]+", stem) is None:
        raise ValueError(f"unexpected recording name {stem!r}")
    return "control"


_DATASETS: dict[str, Dataset] = {"baseline": BaselineRecordings()}


def _all() -> dict[str, Dataset]:
    """All datasets. The other modules import this one, so they are loaded on
    first use."""
    if "own" not in _DATASETS:
        from drowsyfusion.external import Drozy, UtaRldd
        from drowsyfusion.sessions import OwnSessions
        _DATASETS.update({"uta_rldd": UtaRldd(), "drozy": Drozy(), "own": OwnSessions()})
    return _DATASETS


def get_dataset(name: str) -> Dataset:
    try:
        return _all()[name]
    except KeyError:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(_all())}") from None


def dataset_names() -> list[str]:
    return sorted(_all())


def iter_recordings(dataset: str, only: list[str] | None = None) -> Iterator[Recording]:
    for recording in get_dataset(dataset).recordings():
        if only is None or recording.id in only:
            yield recording

