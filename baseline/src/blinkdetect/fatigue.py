"""Rule-based fatigue, a feasibility demonstration, not an MDR medical device.

PERCLOS gets weight 30 because it has validated drowsiness literature
(Wierwille/Dinges P80, severe 0.15, normal half that). Long closures get 20:
three >500 ms episodes in two minutes are the most direct sign. Mean blink
duration gets 15 (150–400 ms, Schleicher et al. 2008); rare yawns get 15
(three in five minutes). Head drops get 10 (two in five minutes), because
reading looks the same. Blink rate gets 10 (20–35/min), because dry air,
screens and talking also raise it. These are initial rules, not fitted weights.

Combination problems: correlated EAR features carry 65/100 default weight,
so glare/squint can be counted three times; there is no decorrelation. Different
windows deliberately introduce different lags. Missing features are excluded
and renormalised, with coverage/share gates and grey UI bars. Averaging can
dilute decisive evidence, hence the immediate long-closure RED override.
Talking/reading/laughing remain confounders (PLAN-12). Population anchors
are not personal baselines; only eye/mouth thresholds are calibrated. Fitting
weights or personal blink-rate baselines needs labelled tired/alert data and
minutes of alert observation that this project does not have.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from blinkdetect.config import FatigueSettings
from blinkdetect.errors import LocalizedError

if TYPE_CHECKING:
    from blinkdetect.pipeline import Metrics

_EPSILON_S = 1e-9
FATIGUE_PALETTE = {"unknown": "#808080", "green": "#239447", "yellow": "#e6ba20", "red": "#d83535"}
FEATURE_KEYS = {
    "perclos": "fatigue.feature_perclos",
    "long_closure": "fatigue.feature_long_closure",
    "blink_duration": "fatigue.feature_blink_duration",
    "yawn": "fatigue.feature_yawn",
    "head_drop": "fatigue.feature_head_drop",
    "blink_rate": "fatigue.feature_blink_rate",
}

FEATURES = ("perclos", "long_closure", "blink_duration", "yawn", "head_drop", "blink_rate")


class FatigueLevel(Enum):
    UNKNOWN = "unknown"
    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"

    @property
    def message_key(self) -> str:
        return f"fatigue.{self.value}"


@dataclass(frozen=True)
class FeatureScore:
    name: str
    raw_value: float | None
    sub_score: float | None
    weight: float
    available: bool


@dataclass(frozen=True)
class FatigueResult:
    index: float | None = None
    level: FatigueLevel = FatigueLevel.UNKNOWN
    components: tuple[FeatureScore, ...] = ()
    override: str | None = None


def weights(settings: FatigueSettings) -> dict[str, float]:
    """Validate the six relative weights; zero disables a feature."""
    result = {name: getattr(settings, name + "_weight") for name in FEATURES}
    if any(not math.isfinite(w) or w < 0 for w in result.values()) or not sum(result.values()):
        raise LocalizedError("fatigue.invalid_weights")
    return result


class FeatureWindow:
    """Timestamp-weighted validity and completed events, independent of FPS.

    Coverage uses the observed part of a window (like PERCLOS), never frames.
    The previous frame's validity owns the interval ending at the next frame.
    Mouth/pose validity does not use the eye pose gate.
    """

    def __init__(self) -> None:
        self.samples: deque[tuple[float, bool, bool, bool]] = deque()
        self.events: dict[str, deque[tuple[float, float]]] = {
            name: deque() for name in ("blink", "long_closure", "yawn", "head_drop")}
        self.start: float | None = None
        self.valid_time = 0.0

    def add(self, metrics: Metrics, horizon: float) -> None:
        now = metrics.timestamp
        if self.samples and now < self.samples[-1][0]:
            raise ValueError("timestamp")
        if self.start is None:
            self.start = now
        if self.samples and self.samples[-1][1]:
            self.valid_time += now - self.samples[-1][0]
        self.samples.append((now, metrics.frame_valid,
                             (metrics.face_detected or metrics.bridged) and metrics.mar is not None,
                             (metrics.face_detected or metrics.bridged) and metrics.pose is not None))
        blink = metrics.blink_event
        if blink is not None:
            name = "blink" if blink.is_blink else "long_closure"
            self.events[name].append((now, blink.duration_ms))
        for name, event in (("yawn", metrics.yawn_event), ("head_drop", metrics.head_drop_event)):
            if event is not None:
                self.events[name].append((now, event.duration_ms))
        cutoff = now - horizon
        while len(self.samples) > 1 and self.samples[1][0] <= cutoff:
            self.samples.popleft()
        for events in self.events.values():
            while events and events[0][0] < cutoff:
                events.popleft()

    def coverage(self, now: float, seconds: float, channel: int = 1) -> float:
        start = max(self.start if self.start is not None else now, now - seconds)
        span = now - start
        if span <= 0:
            return 0.0
        samples = list(self.samples)
        valid = sum(max(0.0, right[0] - max(start, left[0]))
                    for left, right in zip(samples, samples[1:]) if left[channel])
        return min(1.0, valid / span)

    def values(self, name: str, now: float, seconds: float) -> list[float]:
        return [value for timestamp, value in self.events[name] if timestamp >= now - seconds]


class FatigueScorer:
    """Reads Metrics only; weight changes keep the same FeatureWindow."""

    def __init__(self, settings: FatigueSettings | None = None,
                 window: FeatureWindow | None = None) -> None:
        self.settings = settings or FatigueSettings()
        self.weights = weights(self.settings)
        self.window = window if window is not None else FeatureWindow()
        self._level = FatigueLevel.UNKNOWN

    def update(self, metrics: Metrics) -> FatigueResult:
        cfg = self.settings
        if metrics.calibrating:
            self.window = FeatureWindow()
            self._level = FatigueLevel.UNKNOWN
            return self.score((), warmed_up=False,
                              long_closure_warning=metrics.long_closure_warning)
        now = metrics.timestamp
        horizon = max(cfg.blink_window_s, cfg.long_closure_window_s,
                      cfg.yawn_window_s, cfg.head_drop_window_s, metrics.perclos.window_s)
        self.window.add(metrics, horizon)
        blinks = self.window.values("blink", now, cfg.blink_window_s)
        raw = {
            "perclos": None if metrics.perclos.percent is None else metrics.perclos.percent / 100.0,
            "long_closure": float(len(self.window.values("long_closure", now, cfg.long_closure_window_s))),
            "blink_duration": sum(blinks) / len(blinks) if blinks else None,
            "yawn": float(len(self.window.values("yawn", now, cfg.yawn_window_s))),
            "head_drop": float(len(self.window.values("head_drop", now, cfg.head_drop_window_s))),
            "blink_rate": metrics.blinks_per_minute,
        }
        windows = (metrics.perclos.window_s, cfg.long_closure_window_s, cfg.blink_window_s,
                   cfg.yawn_window_s, cfg.head_drop_window_s, cfg.blink_window_s)
        components = []
        for name, seconds in zip(FEATURES, windows):
            channel = 2 if name == "yawn" else 3 if name == "head_drop" else 1
            available = (raw[name] is not None and self.weights[name] > 0
                         and self.window.coverage(now, seconds, channel) >= cfg.min_feature_coverage)
            if name in ("blink_duration", "blink_rate"):
                available = available and len(blinks) >= cfg.min_blinks
            normal, severe = getattr(cfg, name + "_normal"), getattr(cfg, name + "_severe")
            if severe <= normal:
                raise ValueError(name)
            score = None if raw[name] is None else max(0.0, min(1.0, (raw[name] - normal) / (severe - normal)))
            components.append(FeatureScore(name, raw[name], score, self.weights[name], available))
        return self.score(tuple(components), self.window.valid_time >= cfg.warmup_s - _EPSILON_S,
                          metrics.long_closure_warning)

    def score(self, components: tuple[FeatureScore, ...], warmed_up: bool = True,
              long_closure_warning: bool = False) -> FatigueResult:
        """Combine available evidence and apply downward hysteresis and override."""
        cfg = self.settings
        available = sum(c.weight for c in components if c.available)
        total = sum(self.weights.values())
        index = None
        if warmed_up and available > 0 and available >= cfg.min_weight_share * total:
            index = 100.0 * sum(c.weight * (c.sub_score or 0.0) for c in components if c.available) / available
        level = FatigueLevel.UNKNOWN
        if index is not None:
            level = (FatigueLevel.RED if index >= cfg.red_from else
                     FatigueLevel.YELLOW if index >= cfg.yellow_from else FatigueLevel.GREEN)
            if self._level is FatigueLevel.RED and index >= cfg.red_from - cfg.level_hysteresis:
                level = FatigueLevel.RED
            elif self._level is FatigueLevel.YELLOW and index >= cfg.yellow_from - cfg.level_hysteresis:
                if level is FatigueLevel.GREEN:
                    level = FatigueLevel.YELLOW
        # The override is transient, not part of the average's hysteresis.
        self._level = level
        return FatigueResult(index, FatigueLevel.RED if long_closure_warning else level,
                             components, "long_closure" if long_closure_warning else None)
