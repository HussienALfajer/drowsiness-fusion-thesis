"""Annotated event truth of a recording (`<clip>.truth.json`).

Two schema versions exist in the baseline. v1 files carry blink times only;
v2 files add long-closure, yawn and head-drop intervals (an empty list in v2
means "annotated, none present"). Event lists of a v1 file are `None`
("not annotated"), never an empty list, so a consumer cannot mistake missing
annotation for absence of events.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from drowsyfusion.datasets import Recording

Interval = tuple[float, float]


@dataclass(frozen=True)
class Truth:
    version: int
    blinks: tuple[float, ...]
    long_closures: tuple[Interval, ...] | None
    yawns: tuple[Interval, ...] | None
    head_drops: tuple[Interval, ...] | None

    def events(self, kind: str) -> tuple[Interval, ...] | None:
        return {"long_closure": self.long_closures, "yawn": self.yawns,
                "head_drop": self.head_drops}[kind]


def _intervals(raw: object) -> tuple[Interval, ...] | None:
    if raw is None:
        return None
    out = []
    for item in raw:  # type: ignore[union-attr]
        a, b = float(item[0]), float(item[1])
        if b < a:
            raise ValueError(f"interval ends before it starts: {item!r}")
        out.append((a, b))
    return tuple(sorted(out))


def parse_truth(data: dict) -> Truth:
    version = int(data.get("version", 1))
    if version >= 2:
        return Truth(version, tuple(float(x) for x in data.get("blinks", [])),
                     _intervals(data.get("long_closures", [])), _intervals(data.get("yawns", [])),
                     _intervals(data.get("head_drops", [])))
    return Truth(version, tuple(float(x) for x in data.get("blinks", [])), None, None, None)


def load_truth(recording: Recording) -> Truth | None:
    path: Path | None = recording.truth
    if path is None or not path.is_file():
        return None
    return parse_truth(json.loads(path.read_text(encoding="utf-8")))


def overlaps(interval: Interval, others: tuple[Interval, ...]) -> bool:
    a, b = interval
    return any(a < d and c < b for c, d in others)
