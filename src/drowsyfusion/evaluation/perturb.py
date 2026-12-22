"""Controlled disturbances of a cached recording (robustness, PLAN-05).

Two levels:

*Signal level* (`replay`): the cached per-frame measurements (EAR per eye,
MAR, head pose, face found or not) are disturbed and then run through the
baseline's own `BlinkPipeline` again. Only the image step is replaced; the
median filter, calibration, blink machine, PERCLOS, yawn and head-drop
detectors are the frozen originals. Without a disturbance the replay returns
the cached recording exactly (tested on all recordings).

*Event level* (`inject_*`): one more long closure, yawn, head drop or some
closed time is written into the cache. This gives a known "more drowsy"
version of the same recording for the monotonicity test.

Disturbances start after the guided calibration has ended, so they act on the
features and the fusion and not on the thresholds. A disturbed calibration is
a different question and is not covered.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from blinkdetect.camera import Frame
from blinkdetect.config import Settings
from blinkdetect.fatigue import FatigueResult
from blinkdetect.pipeline import BlinkPipeline, _Sample
from blinkdetect.pose import HeadPose

from drowsyfusion.extract import _Tap, metrics_row

_NO_IMAGE = np.zeros((1, 1, 3), np.uint8)


class _NoDetector:
    """Stands in for the landmark model, which a replay never needs."""

    def close(self) -> None:
        pass


class _NoFatigue:
    """Skips the baseline's own index, the slowest part of a frame."""

    window = SimpleNamespace(valid_time=0.0)

    def update(self, metrics: Any) -> FatigueResult:
        return FatigueResult()


class _ReplayPipeline(BlinkPipeline):
    """The baseline pipeline fed with measurements instead of images."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings, detector=_NoDetector())  # type: ignore[arg-type]
        self.signal: SimpleNamespace = SimpleNamespace()

    def _detect(self, frame: Frame) -> Any:
        s = self.signal
        return SimpleNamespace(points=None, detected=s.face, face_count=s.face_count, timestamp=frame.timestamp)

    def _measure(self, frame: Frame, result: Any) -> _Sample | None:
        s = self.signal
        if not s.measured:
            return None
        filtered = self._median.push((s.left + s.right) / 2.0)
        pose = None if math.isnan(s.yaw) else HeadPose(s.yaw, s.pitch, s.roll, self.settings.pose)
        return _Sample(ear_left=s.left, ear_right=s.right, ear_mean=float(filtered), pose=pose,
                       pose_valid=pose is not None and pose.valid, mar=None if math.isnan(s.mar) else s.mar)


SIGNALS = ("ear_left", "ear_right", "mar", "yaw", "pitch", "roll")


def replay(cache: pd.DataFrame, settings: Settings | None = None, baseline_index: bool = True) -> pd.DataFrame:
    """Re-derive every later column of `cache` from its measurements.

    `baseline_index=False` leaves the baseline's index columns empty; the
    fusion approaches never read them."""
    cfg = settings or Settings.load()
    pipeline = _ReplayPipeline(cfg)
    tap = _Tap(pipeline)
    pipeline.start_calibration()
    if not baseline_index:
        pipeline._fatigue = _NoFatigue()  # type: ignore[assignment]
    data = {c: cache[c].to_numpy(float) for c in ("t", *SIGNALS)}
    face = cache["face_detected"].to_numpy(bool)
    count = cache["face_count"].to_numpy(int)
    measured = ~np.isnan(data["ear_left"]) & ~cache["bridged"].to_numpy(bool)
    frames = cache["frame"].to_numpy(int)
    rows = []
    for i in range(len(cache)):
        pipeline.signal = SimpleNamespace(
            face=bool(face[i]), face_count=int(count[i]), measured=bool(measured[i]), left=float(data["ear_left"][i]),
            right=float(data["ear_right"][i]), mar=float(data["mar"][i]), yaw=float(data["yaw"][i]),
            pitch=float(data["pitch"][i]), roll=float(data["roll"][i]))
        metrics = pipeline.process(Frame(_NO_IMAGE, float(data["t"][i]), int(frames[i])))
        rows.append(metrics_row(metrics, tap.take()))
    return pd.DataFrame(rows)


# ------------------------------------------------------------- disturbances
@dataclass(frozen=True)
class Perturbation:
    """One disturbance; `amount` in the unit named in `KINDS`."""

    kind: str
    amount: float
    seed: int = 0

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown perturbation {self.kind!r}; known: {sorted(KINDS)}")
        if not math.isfinite(self.amount) or self.amount < 0:
            raise ValueError("amount must be >= 0")


KINDS = {
    "noise": "standard deviation, as a share of the open-closed EAR distance",
    "drop": "share of frames lost at random",
    "fps": "frame rate in 1/s",
    "face_loss": "face-loss bursts of 1 s per minute",
    "false_closure": "false long closures of 0.8 s per minute",
}
MAR_NOISE, POSE_NOISE_DEG = 0.2, 10.0
"""Noise of the mouth ratio and of the head angles at amount 1. An amount of
0.1 adds 0.02 MAR and 1 degree, next to 10 % of the EAR distance."""


def calibration_end(cache: pd.DataFrame) -> int:
    """First row after the guided calibration, including its mouth phases."""
    active = np.flatnonzero(cache["calibrating"].to_numpy(bool) | cache["calibration_phase"].notna().to_numpy())
    return int(active[-1]) + 1 if active.size else 0


def perturb(cache: pd.DataFrame, p: Perturbation, thresholds: dict[str, float] | None = None,
            settings: Settings | None = None) -> pd.DataFrame:
    """The recording as the baseline would have measured it under `p`."""
    cfg = settings or Settings.load()
    if thresholds is None:
        thresholds = (cache.attrs.get("meta") or {})["calibration"]
    distance = max(1e-6, thresholds["ear_open"] - thresholds["ear_closed"])
    out = cache.copy()
    rng = np.random.default_rng([p.seed, len(cache), sorted(KINDS).index(p.kind), int(round(p.amount * 1000))])
    start = calibration_end(cache)
    n = len(cache) - start
    t = cache["t"].to_numpy(float)
    if p.kind == "noise":
        shared = rng.normal(0, 1, n)  # both eyes move together (measured in the baseline)
        for name in ("ear_left", "ear_right"):
            out.loc[out.index[start:], name] = np.maximum(0.0, out[name].to_numpy(float)[start:] + p.amount * distance * shared)
        out.loc[out.index[start:], "mar"] = np.maximum(0.0, out["mar"].to_numpy(float)[start:] + p.amount * MAR_NOISE * rng.normal(0, 1, n))
        for name in ("yaw", "pitch"):
            out.loc[out.index[start:], name] = out[name].to_numpy(float)[start:] + p.amount * POSE_NOISE_DEG * rng.normal(0, 1, n)
    elif p.kind == "drop":
        keep = np.ones(len(cache), bool)
        keep[start:] = rng.random(n) >= p.amount
        out = out[keep].reset_index(drop=True)
    elif p.kind == "fps":
        if p.amount <= 0:
            raise ValueError("fps must be positive")
        slot = np.floor((t[start:] - t[start]) * p.amount + 1e-9).astype(int) if n else np.zeros(0, int)
        keep = np.r_[np.ones(start, bool), np.r_[True, np.diff(slot) > 0][:n]]
        out = out[keep].reset_index(drop=True)
    else:
        length = 1.0 if p.kind == "face_loss" else 0.8
        minutes = (t[-1] - t[start]) / 60.0 if n > 1 else 0.0
        at = _burst_starts(rng, t[start] if n else 0.0, t[-1], length, int(rng.poisson(p.amount * minutes)))
        hit = np.zeros(len(cache), bool)
        for a in at:
            hit |= (t >= a) & (t < a + length)
        if p.kind == "face_loss":
            out.loc[hit, ["ear_left", "ear_right", "mar", "yaw", "pitch", "roll"]] = np.nan
            out.loc[hit, ["face_detected", "bridged"]] = False
            out.loc[hit, "face_count"] = 0
        else:  # a squint: the eye measures as closed although it is not
            out.loc[hit & cache["ear_left"].notna().to_numpy(), ["ear_left", "ear_right"]] = thresholds["ear_closed"]
    result = replay(out, cfg, baseline_index=False)
    result.attrs = dict(cache.attrs)
    return result


def _burst_starts(rng: np.random.Generator, lo: float, hi: float, length: float, count: int) -> list[float]:
    """Up to `count` start times that keep bursts at least 1 s apart."""
    chosen: list[float] = []
    for _ in range(50 * count):
        if len(chosen) == count or hi - length <= lo:
            break
        a = float(rng.uniform(lo, hi - length))
        if all(abs(a - b) >= length + 1.0 for b in chosen):
            chosen.append(a)
    return sorted(chosen)


# ---------------------------------------------------------------- injection
def _first_at(cache: pd.DataFrame, at: float) -> int:
    t = cache["t"].to_numpy(float)
    i = int(np.searchsorted(t, at))
    if i >= len(t):
        raise ValueError("injection time is after the end of the recording")
    return i


def _free_row(cache: pd.DataFrame, i: int, column: str) -> int:
    """The next row whose event slot is empty (one event per frame)."""
    busy = cache[column].to_numpy(bool)
    while i < len(busy) - 1 and busy[i]:
        i += 1
    return i


def inject_event(cache: pd.DataFrame, kind: str, at: float, duration_s: float = 1.5) -> pd.DataFrame:
    """A copy with one more completed event at time `at`.

    `long_closure` also marks the frames of the closure as closed for PERCLOS
    and leaves every blink statistic as it was."""
    out = cache.copy()
    i = _first_at(cache, at)
    if kind == "long_closure":
        t = cache["t"].to_numpy(float)
        inside = (t >= at - duration_s) & (t < at)
        valid = inside & cache["perclos_fed"].to_numpy(bool) & cache["perclos_closed"].notna().to_numpy()
        out.loc[valid, "perclos_closed"] = 1.0
        # A blink on the same frame would lose its duration; use the next free one.
        busy = cache["blink_end"].to_numpy(bool) | cache["long_closure_end"].to_numpy(bool)
        while i < len(busy) - 1 and busy[i]:
            i += 1
        out.loc[i, "long_closure_end"] = True
        return out
    if kind not in ("yawn", "head_drop"):
        raise ValueError(f"unknown event {kind!r}")
    out.loc[_free_row(cache, i, f"{kind}_end"), f"{kind}_end"] = True
    return out


def inject_closed_time(cache: pd.DataFrame, share: float, seed: int = 0) -> pd.DataFrame:
    """A copy with `share` more of all valid PERCLOS samples closed, spread
    evenly in time (every k-th open sample, random phase)."""
    out = cache.copy()
    closed = cache["perclos_closed"].to_numpy(float).copy()
    fed = cache["perclos_fed"].to_numpy(bool) & ~np.isnan(closed)
    open_rows = np.flatnonzero(fed & (closed < 0.5))
    want = int(round(share * fed.sum()))
    if want > 0 and open_rows.size:
        want = min(want, open_rows.size)
        phase = np.random.default_rng(seed).random()
        closed[open_rows[np.floor((np.arange(want) + phase) * open_rows.size / want).astype(int)]] = 1.0
    out["perclos_closed"] = closed
    return out


def lengthen_blinks(cache: pd.DataFrame, extra_ms: float) -> pd.DataFrame:
    """A copy in which every completed blink took `extra_ms` longer."""
    out = cache.copy()
    blink = cache["blink_end"].to_numpy(bool)
    out.loc[blink, "closure_duration_ms"] = cache.loc[blink, "closure_duration_ms"] + extra_ms
    return out


__all__ = ["KINDS", "Perturbation", "calibration_end", "inject_closed_time", "inject_event",
           "lengthen_blinks", "perturb", "replay"]
