"""The common interface of all fusion approaches (PLAN-03, RQ2).

A fuser is a chain of four stages that can be exchanged independently:

    raw features --normaliser--> sub-scores in [0, 1]
                 --rule-------> index in [0, 100] + contributions
                 --smoother---> index over time
                 --levels-----> green / yellow / red

Everything is written once, for a *batch* of time steps (`Fuser.run`). The
step-wise `Fuser.update` used by the live view is the same code on a batch
of one row with the temporal state kept between calls, so offline results
and the live display cannot drift apart (tested).

What a step needs is a `FeatureVector`; `FeatureBatch` is the same thing for
many steps. A raw value is NaN/None when it is undefined or, for the two
blink statistics, when fewer than `min_blinks` blinks are in the window.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

import numpy as np
import pandas as pd

from blinkdetect.config import FatigueSettings, Settings

from drowsyfusion.windows import CORE_FEATURES, WindowSpec, core_features

LEVELS = ("unknown", "green", "yellow", "red")
UNKNOWN, GREEN, YELLOW, RED = range(4)
_EPS_S = 1e-9
_SETTINGS = Settings.load().fatigue
"""The baseline's shipped fatigue settings: anchors, weights, gates, levels."""


def literature_weights(cfg: FatigueSettings | None = None) -> dict[str, float]:
    cfg = cfg or _SETTINGS
    return {name: float(getattr(cfg, f"{name}_weight")) for name in CORE_FEATURES}


def literature_anchors(cfg: FatigueSettings | None = None) -> dict[str, tuple[float, float]]:
    """(normal, severe) per feature; sub-score 0 and 1 of the baseline."""
    cfg = cfg or _SETTINGS
    return {name: (float(getattr(cfg, f"{name}_normal")), float(getattr(cfg, f"{name}_severe")))
            for name in CORE_FEATURES}


# ------------------------------------------------------------------ features
@dataclass(frozen=True)
class FeatureVector:
    """One evaluation time step."""

    t: float
    values: Mapping[str, float | None]
    coverage: Mapping[str, float]
    long_closure_warning: bool = False
    valid_time: float = math.inf
    """Seconds of valid eye signal since the segment began (warm-up gate)."""


@dataclass(frozen=True)
class FeatureBatch:
    """Many time steps of one recording, rows in time order."""

    t: np.ndarray
    values: np.ndarray
    coverage: np.ndarray
    warning: np.ndarray
    valid_time: np.ndarray
    in_segment: np.ndarray
    features: tuple[str, ...] = CORE_FEATURES

    def __len__(self) -> int:
        return len(self.t)

    @classmethod
    def of(cls, x: FeatureVector, features: tuple[str, ...] = CORE_FEATURES) -> "FeatureBatch":
        raw = [x.values.get(n) for n in features]
        values = np.array([[math.nan if v is None else float(v) for v in raw]])
        coverage = np.array([[float(x.coverage.get(n, 0.0)) for n in features]])
        return cls(np.array([x.t], float), values, coverage,
                   np.array([bool(x.long_closure_warning)]), np.array([float(x.valid_time)]),
                   np.array([True]), features)

    def row(self, i: int) -> FeatureVector:
        return FeatureVector(
            float(self.t[i]),
            {n: None if math.isnan(self.values[i, j]) else float(self.values[i, j])
             for j, n in enumerate(self.features)},
            {n: float(self.coverage[i, j]) for j, n in enumerate(self.features)},
            bool(self.warning[i]), float(self.valid_time[i]))


def batch_from_cache(cache: pd.DataFrame, spec: WindowSpec | None = None, step_s: float | None = 1.0,
                     min_blinks: int | None = None) -> FeatureBatch:
    """The feature batch of one cached recording for any window lengths.

    With a step larger than one frame, a long-closure warning anywhere since
    the previous step counts, so short warnings are not lost by sampling.
    """
    min_blinks = _SETTINGS.min_blinks if min_blinks is None else min_blinks
    table = core_features(cache, spec, step_s=step_s, fatigue=_SETTINGS)
    values = table[list(CORE_FEATURES)].to_numpy(float).copy()
    few = table["n_blinks"].to_numpy(float) < min_blinks
    for name in ("blink_duration", "blink_rate"):
        values[few, CORE_FEATURES.index(name)] = np.nan
    coverage = table[[f"cov_{n}" for n in CORE_FEATURES]].to_numpy(float)
    if "long_closure_warning" in cache:
        k = np.searchsorted(cache["frame"].to_numpy(), table["frame"].to_numpy())
        total = np.cumsum(cache["long_closure_warning"].to_numpy(bool))
        warning = np.diff(total[k], prepend=0) > 0
    else:
        warning = np.zeros(len(table), bool)
    return FeatureBatch(table["t"].to_numpy(float), values, coverage, warning,
                        table["valid_time"].to_numpy(float), table["in_segment"].to_numpy(bool))


# -------------------------------------------------------------------- output
@dataclass(frozen=True)
class FusionOutput:
    index: float | None
    contributions: Mapping[str, float]
    confidence: float
    level: str = "unknown"
    override: bool = False
    extras: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class FusionSeries:
    """`FusionOutput` for every row of a batch; NaN index = no evidence."""

    t: np.ndarray
    index: np.ndarray
    contributions: np.ndarray
    confidence: np.ndarray
    level: np.ndarray
    """Level codes into `LEVELS`, after hysteresis and override."""
    index_level: np.ndarray
    """The level from the index alone, without the long-closure override."""
    override: np.ndarray
    extras: Mapping[str, np.ndarray]
    features: tuple[str, ...]

    def output(self, i: int) -> FusionOutput:
        known = bool(np.isfinite(self.index[i]))
        return FusionOutput(
            float(self.index[i]) if known else None,
            {n: float(self.contributions[i, j]) for j, n in enumerate(self.features)} if known else {},
            float(self.confidence[i]), LEVELS[int(self.level[i])], bool(self.override[i]),
            {k: float(v[i]) for k, v in self.extras.items() if np.isfinite(v[i])})

    def frame(self) -> pd.DataFrame:
        out: dict[str, Any] = {"t": self.t, "index": self.index, "confidence": self.confidence,
                               "level": np.array(LEVELS, dtype=object)[self.level], "override": self.override}
        out |= {f"c_{n}": self.contributions[:, j] for j, n in enumerate(self.features)}
        out |= dict(self.extras)
        return pd.DataFrame(out)


# --------------------------------------------------------------------- rules
@dataclass(frozen=True)
class RuleResult:
    index: np.ndarray
    contributions: np.ndarray
    confidence: np.ndarray
    extras: Mapping[str, np.ndarray] = field(default_factory=dict)


class Rule(Protocol):
    """A memoryless fusion rule on sub-scores.

    `s` holds sub-scores in [0, 1] (0 where `used` is False), `w` the
    relative weights, `coverage` the valid share of each feature's window.
    `gated` rules only see rows that passed the weight-share gate; the others
    decide themselves and return NaN when the evidence does not suffice.
    """

    kind: str
    monotone: bool
    gated: bool

    def combine(self, s: np.ndarray, used: np.ndarray, w: np.ndarray, coverage: np.ndarray) -> RuleResult: ...

    def to_params(self) -> dict[str, Any]: ...


def weight_share(used: np.ndarray, w: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    """Confidence of the weight-based rules: share of the total weight that
    is backed by observed evidence."""
    return (used * w * coverage).sum(axis=1) / w.sum()


def proportional(index: np.ndarray, effect: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Split `index` over the features in proportion to `effect` (negative
    effects count as 0); rows without any effect use `fallback` weights."""
    e = np.maximum(np.nan_to_num(effect), 0.0)
    total = e.sum(axis=1, keepdims=True)
    f_total = fallback.sum(axis=1, keepdims=True)
    share_f = fallback / np.where(f_total > 0, f_total, 1.0)
    share = np.where(total > 1e-12, e / np.where(total > 1e-12, total, 1.0), share_f)
    return share * index[:, None]


# --------------------------------------------------------------------- gates
@dataclass(frozen=True)
class Gates:
    """When there is enough evidence for an index at all (baseline rules)."""

    min_coverage: float = _SETTINGS.min_feature_coverage
    min_weight_share: float = _SETTINGS.min_weight_share
    warmup_s: float = _SETTINGS.warmup_s

    def __post_init__(self) -> None:
        if not (0 <= self.min_coverage <= 1 and 0 <= self.min_weight_share <= 1 and self.warmup_s >= 0):
            raise ValueError("gates need shares in [0, 1] and warmup_s >= 0")


# ----------------------------------------------------------------- smoothing
@dataclass(frozen=True)
class Smoothing:
    """Temporal smoothing of the index: `none`, `ema` (time constant) or
    `median` (window length). Both are causal. Gaps in the index stay gaps;
    the filter state survives them."""

    kind: str = "none"
    seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("none", "ema", "median"):
            raise ValueError(f"unknown smoothing {self.kind!r}")
        if self.kind != "none" and not (math.isfinite(self.seconds) and self.seconds > 0):
            raise ValueError("smoothing needs seconds > 0")


@dataclass
class _State:
    """Temporal state carried between `update` calls."""

    ema: np.ndarray | None = None
    ema_t: float = 0.0
    history: list[tuple[float, float]] = field(default_factory=list)
    level: int = UNKNOWN


# -------------------------------------------------------------------- levels
@dataclass(frozen=True)
class LevelMap:
    """Thresholds with downward hysteresis and the long-closure override.

    The default is the baseline's mapping, including its property that a gap
    in the index forgets the previous level."""

    yellow_from: float = _SETTINGS.yellow_from
    red_from: float = _SETTINGS.red_from
    hysteresis: float = _SETTINGS.level_hysteresis
    override: bool = True

    def __post_init__(self) -> None:
        if not 0 <= self.yellow_from < self.red_from <= 100 or self.hysteresis < 0:
            raise ValueError("levels need 0 <= yellow_from < red_from <= 100 and hysteresis >= 0")

    def step(self, previous: int, index: float) -> int:
        if math.isnan(index):
            return UNKNOWN
        level = RED if index >= self.red_from else YELLOW if index >= self.yellow_from else GREEN
        if previous == RED and index >= self.red_from - self.hysteresis:
            return RED
        if previous == YELLOW and level == GREEN and index >= self.yellow_from - self.hysteresis:
            return YELLOW
        return level


# --------------------------------------------------------------------- fuser
class Normaliser(Protocol):
    kind: str

    def sub_scores(self, values: np.ndarray, features: tuple[str, ...]) -> np.ndarray: ...

    def to_params(self) -> dict[str, Any]: ...


class Fuser:
    """Normaliser + rule + smoothing + level mapping behind one interface."""

    def __init__(self, name: str, rule: Rule, normaliser: Normaliser,
                 weights: Mapping[str, float] | None = None, gates: Gates = Gates(),
                 smoothing: Smoothing = Smoothing(), levels: LevelMap = LevelMap(),
                 features: tuple[str, ...] = CORE_FEATURES) -> None:
        weights = dict(literature_weights() if weights is None else weights)
        unknown = set(weights) - set(features)
        if unknown:
            raise ValueError(f"weights for unknown features: {sorted(unknown)}")
        w = np.array([float(weights.get(n, 0.0)) for n in features])
        if not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights must be finite, non-negative and not all zero")
        self.name, self.rule, self.normaliser = name, rule, normaliser
        self.w, self.gates, self.smoothing, self.levels = w, gates, smoothing, levels
        self.features = features
        self._state = _State()

    @property
    def weights(self) -> dict[str, float]:
        return dict(zip(self.features, self.w.tolist()))

    @property
    def monotone(self) -> bool:
        return self.rule.monotone

    def replaced(self, **changes: Any) -> "Fuser":
        """A copy with some stages exchanged and a fresh state."""
        args = {"name": self.name, "rule": self.rule, "normaliser": self.normaliser, "weights": self.weights,
                "gates": self.gates, "smoothing": self.smoothing, "levels": self.levels,
                "features": self.features}
        return Fuser(**(args | changes))

    def reset(self) -> None:
        self._state = _State()

    def update(self, x: FeatureVector) -> FusionOutput:
        return self._advance(FeatureBatch.of(x, self.features), self._state).output(0)

    def run(self, batch: FeatureBatch) -> FusionSeries:
        """Fuse a whole recording from a fresh state."""
        return self._advance(batch, _State())

    # ------------------------------------------------------------ internals
    def sub_scores(self, batch: FeatureBatch) -> tuple[np.ndarray, np.ndarray]:
        """(sub-scores, used-mask) of every row and feature."""
        if batch.features != self.features:
            raise ValueError("batch and fuser use different features")
        s = self.normaliser.sub_scores(batch.values, self.features)
        used = np.isfinite(s) & (self.w > 0) & (batch.coverage >= self.gates.min_coverage)
        return np.where(used, np.clip(np.nan_to_num(s), 0.0, 1.0), 0.0), used

    def _advance(self, batch: FeatureBatch, state: _State) -> FusionSeries:
        s, used = self.sub_scores(batch)
        n, m = s.shape
        ok = batch.in_segment & (batch.valid_time >= self.gates.warmup_s - _EPS_S) & used.any(axis=1)
        if self.rule.gated:
            available = np.zeros(n)
            for j in range(m):  # summed in feature order, like the baseline
                available = available + np.where(used[:, j], self.w[j], 0.0)
            ok &= available >= self.gates.min_weight_share * self.w.sum()
        index = np.full(n, np.nan)
        contributions = np.full((n, m), np.nan)
        confidence = np.zeros(n)
        extras: dict[str, np.ndarray] = {}
        if ok.any():
            res = self.rule.combine(s[ok], used[ok], self.w, batch.coverage[ok])
            index[ok] = res.index
            contributions[ok] = res.contributions
            confidence[ok] = np.where(np.isfinite(res.index), res.confidence, 0.0)
            for key, value in res.extras.items():
                extras[key] = np.full(n, np.nan)
                extras[key][ok] = value
        contributions[~np.isfinite(index)] = np.nan
        self._smooth(batch, index, contributions, state)
        level = np.zeros(n, int)
        for i in range(n):
            state.level = self.levels.step(state.level, index[i]) if batch.in_segment[i] else UNKNOWN
            level[i] = state.level
        override = batch.warning & self.levels.override
        shown = np.where(override, RED, level)
        return FusionSeries(batch.t, index, contributions, confidence, shown, level, override, extras, self.features)

    def _smooth(self, batch: FeatureBatch, index: np.ndarray, contributions: np.ndarray, state: _State) -> None:
        cfg = self.smoothing
        if cfg.kind == "none":
            return
        for i, t in enumerate(batch.t):
            if not batch.in_segment[i]:
                state.ema, state.history = None, []
                continue
            if math.isnan(index[i]):
                continue
            if cfg.kind == "ema":  # linear, so smoothing the parts smooths the sum
                x = contributions[i]
                if state.ema is None:
                    state.ema = x.copy()
                else:
                    a = -math.expm1(-(t - state.ema_t) / cfg.seconds)
                    state.ema = state.ema + a * (x - state.ema)
                state.ema_t = float(t)
                contributions[i] = state.ema
                index[i] = min(100.0, max(0.0, float(state.ema.sum())))
            else:
                state.history = [h for h in state.history if h[0] > t - cfg.seconds] + [(float(t), float(index[i]))]
                smooth = float(np.median([h[1] for h in state.history]))
                contributions[i] = (contributions[i] * (smooth / index[i]) if index[i] > 1e-9
                                    else smooth * self.w / self.w.sum())
                index[i] = smooth
