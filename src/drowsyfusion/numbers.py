"""Numbers the thesis text may quote.

Every experiment writes `numbers.json` next to its tables: named values with
the precision they are printed with. `python -m drowsyfusion thesis-assets`
turns them into LaTeX macros, so the text contains no typed result.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any


class Numbers:
    """Collects named numbers. Names are letters only, because they become
    LaTeX macro names."""

    def __init__(self) -> None:
        self.values: dict[str, dict[str, Any]] = {}

    def add(self, name: str, value: float, digits: int = 2) -> None:
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"{name!r} is not a LaTeX macro name (letters only)")
        if name in self.values:
            raise ValueError(f"number {name!r} defined twice")
        v = float(value)
        text = "n/a" if not math.isfinite(v) else f"{v:.{digits}f}"
        if re.fullmatch(r"-0(\.0*)?", text):
            text = text[1:]
        self.values[name] = {"value": None if not math.isfinite(v) else v, "text": text}

    def text(self, name: str, value: str) -> None:
        """A name (of a method, a subset ...) decided by the results."""
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"{name!r} is not a LaTeX macro name (letters only)")
        self.values[name] = {"value": value, "text": value, "is_text": True}

    def interval(self, name: str, lo: float, hi: float, digits: int = 2) -> None:
        self.add(name + "Lo", lo, digits)
        self.add(name + "Hi", hi, digits)

    def write(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "numbers.json").write_text(json.dumps(self.values, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                                          encoding="utf-8")


def camel(text: str) -> str:
    """`blink_rate` -> `BlinkRate`; digits are spelled out for LaTeX."""
    digits = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
              "8": "Eight", "9": "Nine"}
    words = re.split(r"[^A-Za-z0-9]+", text)
    return "".join("".join(digits.get(c, c) for c in w[:1].upper() + w[1:]) for w in words if w)
