"""Public drowsiness datasets, read from wherever the owner stored them.

Neither dataset is redistributed or downloaded by this project. The owner
obtains them under their terms and names the folders in
`config/datasets.json` (not versioned; see `config/datasets.example.json`).

UTA-RLDD (Ghoddoosian et al., 2019), checked against the project page
https://sites.google.com/view/utarldd/home and the paper (arXiv 1904.07312):
60 participants, three videos of about 10 minutes each, labelled by the
participants: 0 = alert (KSS 1-3), 5 = low vigilant (KSS 6-7),
10 = drowsy (KSS 8-9); five folds of 12 participants; below 30 fps.
The pages do not document the folder layout. The adapter therefore only
relies on the label being the file name: `<anything>/<participant>/<0|5|10>.*`,
with the fold read from a folder named `Fold...` if there is one.

DROZY (Massoz et al., 2016), checked against http://www.drozy.ulg.ac.be/:
14 subjects, three tests; `videos_i8/<subject>-<test>.mp4` and `KSS.txt` with
one row per subject and one column per test (0 = test did not take place).
Near-infrared video; tests 2 and 3 of subjects 1 to 8 have 15 fps only.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from drowsyfusion.datasets import REPO_ROOT, Recording

CONFIG = REPO_ROOT / "config" / "datasets.json"
VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".m4v", ".mkv", ".3gp")
UTA_LABELS = {"0": "alert", "5": "low_vigilant", "10": "drowsy"}


class DatasetError(ValueError):
    """The configured folder does not look like the dataset."""


def kss_class(kss: int) -> str:
    """The classes of UTA-RLDD on the KSS; it leaves 4 and 5 without a class."""
    if not 1 <= kss <= 9:
        raise ValueError(f"KSS {kss} is not between 1 and 9")
    return "alert" if kss <= 3 else "unassigned" if kss <= 5 else "low_vigilant" if kss <= 7 else "drowsy"


def configured_root(name: str, config: Path | None = None) -> Path | None:
    """The folder of a dataset, or None if the owner has not named one."""
    path = config or CONFIG
    if not path.is_file():
        return None
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
        value = entries.get(name)
    except (json.JSONDecodeError, AttributeError) as e:
        raise DatasetError(f"{path}: not a JSON object with dataset folders ({e})") from None
    if not value:
        return None
    root = Path(value)
    root = root if root.is_absolute() else REPO_ROOT / root
    if not root.is_dir():
        raise DatasetError(f"{path}: the folder for {name!r} does not exist: {root}")
    return root


@dataclass(frozen=True)
class UtaRldd:
    root: Path | None = None
    name: str = "uta_rldd"

    def recordings(self) -> list[Recording]:
        root = self.root or configured_root(self.name)
        if root is None:
            return []
        found: dict[str, Recording] = {}
        for video in sorted(root.rglob("*")):
            if video.suffix.lower() not in VIDEO_SUFFIXES or video.stem not in UTA_LABELS:
                continue
            subject = video.parent.name
            if video.parent == root:
                raise DatasetError(f"{video}: expected <participant>/<0|5|10>, found no participant folder")
            rid = f"{subject}_{video.stem}"
            if rid in found:
                raise DatasetError(f"participant {subject!r} has two videos with label {video.stem}: "
                                   f"{found[rid].video} and {video}")
            found[rid] = Recording(id=rid, dataset=self.name, subject=subject, video=video, truth=None,
                                   scenario=UTA_LABELS[video.stem], label_kind="dataset", calibration="automatic",
                                   fold=_fold(video, root))
        if not found:
            raise DatasetError(f"{root}: no videos named 0, 5 or 10; is this the UTA-RLDD folder?")
        return list(found.values())


def _fold(video: Path, root: Path) -> str | None:
    for part in video.relative_to(root).parts[:-1]:
        if m := re.match(r"fold[ _-]?(\d)", part, re.IGNORECASE):
            return m.group(1)
    return None


@dataclass(frozen=True)
class Drozy:
    root: Path | None = None
    name: str = "drozy"

    def recordings(self) -> list[Recording]:
        root = self.root or configured_root(self.name)
        if root is None:
            return []
        table = root / "KSS.txt"
        if not table.is_file():
            raise DatasetError(f"{root}: KSS.txt is missing; is this the DROZY folder?")
        kss = [[int(float(v)) for v in line.split()]
               for line in table.read_text(encoding="utf-8").splitlines() if line.strip()]
        out = []
        for video in sorted((root / "videos_i8").glob("*.mp4")):
            m = re.fullmatch(r"(\d+)-(\d+)", video.stem)
            if m is None:
                continue
            subject, test = int(m.group(1)), int(m.group(2))
            try:
                value = kss[subject - 1][test - 1]
            except IndexError:
                raise DatasetError(f"{table}: no value for subject {subject}, test {test}") from None
            if value == 0:
                continue
            out.append(Recording(id=video.stem, dataset=self.name, subject=f"S{subject:02d}", video=video, truth=None,
                                 scenario=kss_class(value), label_kind="self_report", calibration="automatic",
                                 kss=value))
        if not out:
            raise DatasetError(f"{root}: no videos in videos_i8")
        return out
