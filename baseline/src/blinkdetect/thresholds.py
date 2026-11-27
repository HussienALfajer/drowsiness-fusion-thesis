"""Every threshold the window shows, with its automatic value and a manual one.

The calibration derives the thresholds; this module holds what a person may
make of them. Each of the six editable thresholds is one `ThresholdValue`:
the value the prototype derived (`auto`), an optional value typed in by hand
(`manual`), and whether the automatic value is this person's or a fallback
(`fallback`). `ThresholdSet.value(name)` is the manual value when there is one
and the automatic one otherwise — that is the entire precedence rule.

| name | automatic value | used by |
|---|---|---|
| `T_CLOSE` | `Thresholds.t_close`, following the tracked baseline | blink machine |
| `T_OPEN` | `Thresholds.t_open`, following the tracked baseline | blink machine |
| `PERCLOS_CLOSED` | `Thresholds.perclos_closed` | PERCLOS |
| `YAWN_MAR` | `MouthThresholds.yawn_threshold`, or the fixed 0.32 | yawn machine |
| `LONG_CLOSURE_WARN_MS` | `blink.long_closure_warn_ms` | long-closure warning |
| `HEAD_DROP_DEG` | `posture.head_drop_deg` | head-drop detector |

Four rules, each a decision somebody would otherwise make differently in the
interface and differently again in the pipeline:

* **A manual value freezes its threshold.** While `T_CLOSE` or `T_OPEN` is
  typed in, the baseline tracker moves neither — a person who typed a number
  expects to see that number, not one that drifted away from it.
* **Hysteresis is refused, not repaired.** An override that would put
  `T_OPEN` at or below `T_CLOSE` raises `ThresholdError` with a translatable
  key. Clamping it silently would show a value nobody typed.
* **A new calibration keeps the manual values** and replaces only the
  automatic ones, so the panel shows both and the difference stays visible.
  The one exception is a pair the new automatic values would invert — then
  the manual half of the pair is dropped, because a blink machine running on
  `t_open <= t_close` counts every flicker (`tests/test_blink_fsm.py` shows
  what a collapsed hysteresis does).
* **Overrides are not settings.** They belong to one person in one session:
  they are never written to `settings.json`, and they are recorded in the
  session's `_meta.json` next to the automatic value they replaced.

Frozen like every value object in the core: an edit produces a new set, so a
reader on another thread sees the old set or the new one and never a half.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Final, Iterator, Mapping

from blinkdetect.errors import LocalizedError


class ThresholdError(LocalizedError):
    """An override that cannot be applied — not a number, or it would break
    the hysteresis between `T_CLOSE` and `T_OPEN`."""


class ThresholdName(Enum):
    """The six thresholds a person can see and override, in panel order."""

    T_CLOSE = "t_close"
    T_OPEN = "t_open"
    PERCLOS_CLOSED = "perclos_closed"
    YAWN_MAR = "yawn_mar"
    LONG_CLOSURE_WARN_MS = "long_closure_warn_ms"
    HEAD_DROP_DEG = "head_drop_deg"

    @property
    def label_key(self) -> str:
        """The catalogue key naming this threshold in the panel."""
        return LABEL_KEYS[self]

    @property
    def decimals(self) -> int:
        """Three decimals for a ratio, whole numbers for ms and degrees."""
        return 0 if self in WHOLE_NUMBER_NAMES else RATIO_DECIMALS

    @property
    def step(self) -> float:
        """Increment of the panel's spin box: one displayed digit."""
        return 1.0 if self in WHOLE_NUMBER_NAMES else RATIO_STEP


LABEL_KEYS: Final[dict[ThresholdName, str]] = {
    ThresholdName.T_CLOSE: "threshold.t_close",
    ThresholdName.T_OPEN: "threshold.t_open",
    ThresholdName.PERCLOS_CLOSED: "threshold.perclos_closed",
    ThresholdName.YAWN_MAR: "threshold.yawn_mar",
    ThresholdName.LONG_CLOSURE_WARN_MS: "threshold.long_closure_warn_ms",
    ThresholdName.HEAD_DROP_DEG: "threshold.head_drop_deg",
}
"""Tabulated rather than built from the value, so each key is a literal the
catalogue's usage test finds in the source."""

WHOLE_NUMBER_NAMES: Final[frozenset[ThresholdName]] = frozenset({
    ThresholdName.LONG_CLOSURE_WARN_MS, ThresholdName.HEAD_DROP_DEG})

RATIO_DECIMALS: Final[int] = 3
"""EAR and MAR are shown to three decimals everywhere in this project — the
calibrated pair of the reference user is 0.170 / 0.207, which one decimal
would render as the same number."""

RATIO_STEP: Final[float] = 0.001

EYE_PAIR: Final[tuple[ThresholdName, ThresholdName]] = (
    ThresholdName.T_CLOSE, ThresholdName.T_OPEN)


class ThresholdSource(Enum):
    """Where the value in force came from — the tag beside each panel row."""

    AUTO = "auto"
    MANUAL = "manual"
    FALLBACK = "fallback"

    @property
    def message_key(self) -> str:
        return SOURCE_KEYS[self]


SOURCE_KEYS: Final[dict[ThresholdSource, str]] = {
    ThresholdSource.AUTO: "threshold.source.auto",
    ThresholdSource.MANUAL: "threshold.source.manual",
    ThresholdSource.FALLBACK: "threshold.source.fallback",
}


@dataclass(frozen=True)
class ThresholdValue:
    """One threshold: derived, possibly typed in, possibly a fallback."""

    auto: float
    manual: float | None = None
    fallback: bool = False

    @property
    def value(self) -> float:
        return self.auto if self.manual is None else self.manual

    @property
    def source(self) -> ThresholdSource:
        if self.manual is not None:
            return ThresholdSource.MANUAL
        return ThresholdSource.FALLBACK if self.fallback else ThresholdSource.AUTO


@dataclass(frozen=True)
class ThresholdSet:
    """A frozen mapping `ThresholdName -> ThresholdValue`, all six present.

    Held as a tuple of pairs rather than a dictionary so the dataclass stays
    hashable and immutable all the way down.
    """

    entries: tuple[tuple[ThresholdName, ThresholdValue], ...]

    def __post_init__(self) -> None:
        names = [name for name, _entry in self.entries]
        if sorted(names, key=_order) != list(ThresholdName) or len(names) != len(
                set(names)):
            raise ValueError(f"a ThresholdSet needs every name exactly once: {names}")

    # -- construction --------------------------------------------------------

    @classmethod
    def from_auto(
        cls,
        values: Mapping[ThresholdName, float],
        fallback: Mapping[ThresholdName, bool] | None = None,
    ) -> "ThresholdSet":
        """A set with no manual values."""
        flags = fallback or {}
        return cls(tuple(
            (name, ThresholdValue(float(values[name]),
                                  fallback=bool(flags.get(name, False))))
            for name in ThresholdName))

    # -- reading -------------------------------------------------------------

    def __getitem__(self, name: ThresholdName) -> ThresholdValue:
        for candidate, entry in self.entries:
            if candidate is name:
                return entry
        raise KeyError(name)

    def __iter__(self) -> Iterator[ThresholdName]:
        return iter(name for name, _entry in self.entries)

    def value(self, name: ThresholdName) -> float:
        """The value in force: manual if set, otherwise automatic."""
        return self[name].value

    def auto(self, name: ThresholdName) -> float:
        return self[name].auto

    def manual(self, name: ThresholdName) -> float | None:
        return self[name].manual

    def is_manual(self, name: ThresholdName) -> bool:
        return self[name].manual is not None

    def source(self, name: ThresholdName) -> ThresholdSource:
        return self[name].source

    @property
    def eyes_frozen(self) -> bool:
        """Whether the baseline tracker must leave the eye pair alone."""
        return any(self.is_manual(name) for name in EYE_PAIR)

    # -- editing -------------------------------------------------------------

    def with_override(self, name: ThresholdName, value: float) -> "ThresholdSet":
        """The same set with `name` typed in as `value`.

        Raises `ThresholdError` for a value that is not a positive finite
        number, and for one that would put `T_OPEN` at or below `T_CLOSE`.
        """
        number = _as_number(value)
        if number is None or number <= 0.0:
            raise ThresholdError("threshold.invalid", value=str(value))
        candidate = self._set(name, replace(self[name], manual=number))
        if name not in EYE_PAIR:
            return candidate
        close = candidate.value(ThresholdName.T_CLOSE)
        opening = candidate.value(ThresholdName.T_OPEN)
        if opening <= close:
            raise ThresholdError(
                "threshold.hysteresis",
                t_close=f"{close:.3f}", t_open=f"{opening:.3f}")
        return candidate

    def without_override(self, name: ThresholdName) -> "ThresholdSet":
        """Restore auto unless the other manual eye value would invert the pair."""
        candidate = self._set(name, replace(self[name], manual=None))
        if name in EYE_PAIR:
            close = candidate.value(ThresholdName.T_CLOSE)
            opening = candidate.value(ThresholdName.T_OPEN)
            if opening <= close:
                raise ThresholdError(
                    "threshold.hysteresis",
                    t_close=f"{close:.3f}", t_open=f"{opening:.3f}")
        return candidate

    def with_auto(
        self,
        values: Mapping[ThresholdName, float],
        fallback: Mapping[ThresholdName, bool] | None = None,
    ) -> "ThresholdSet":
        """New automatic values, the manual ones kept.

        Names absent from `values` keep their automatic value too. If the new
        automatic values would invert the eye pair around a kept manual value,
        the manual half of the pair is dropped — see the module docstring.
        """
        flags = fallback or {}
        result = self
        for name, number in values.items():
            entry = result[name]
            result = result._set(name, replace(
                entry, auto=float(number),
                fallback=bool(flags.get(name, entry.fallback))))
        if result.value(ThresholdName.T_OPEN) <= result.value(ThresholdName.T_CLOSE):
            for name in EYE_PAIR:
                # Recalibration releases both halves atomically; validating
                # the intermediate half-cleared pair would reject recovery.
                result = result._set(name, replace(result[name], manual=None))
        return result

    # -- export --------------------------------------------------------------

    def overrides(self) -> dict[str, dict[str, float]]:
        """`{name: {"auto": …, "manual": …}}` for every typed-in threshold."""
        return {
            name.value: {"auto": entry.auto, "manual": entry.manual}
            for name, entry in self.entries if entry.manual is not None
        }

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """Every threshold, as the session sidecar records it."""
        return {
            name.value: {
                "value": entry.value, "auto": entry.auto,
                "manual": entry.manual, "source": entry.source.value,
            }
            for name, entry in self.entries
        }

    # -- internals -----------------------------------------------------------

    def _set(self, name: ThresholdName, entry: ThresholdValue) -> "ThresholdSet":
        return ThresholdSet(tuple(
            (candidate, entry if candidate is name else current)
            for candidate, current in self.entries))


def _order(name: ThresholdName) -> int:
    return list(ThresholdName).index(name)


def _as_number(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
