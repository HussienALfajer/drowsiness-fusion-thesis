"""Window features from the per-frame cache, for any choice of windows.

The baseline computes its six fatigue features over fixed windows
(`blinkdetect.fatigue.FeatureWindow`, PERCLOS 60 s, rate 60 s). RQ3 asks how
the window lengths change the index, so this module recomputes the same six
features from the cache for an arbitrary `WindowSpec` — and, at the
baseline's own windows, reproduces the baseline's raw values and
availability exactly (tested on every recording). The semantics copied from
the baseline, deliberately:

- A feature window starts at the first frame after the eye calibration (the
  scorer resets while `calibrating`); events count by their emission frame.
- Coverage is time-weighted; a sample owns the interval up to the next one.
- PERCLOS is recomputed from exactly the samples the pipeline fed its
  calculator (`perclos_fed`/`perclos_closed`), including the frame-count
  validity gate.
- The blink rate counts blink *ends* within the window and is extrapolated
  from the first frame the blink machine saw until a full window exists.

All arrays are evaluated at frame indices, so "the value at time t" is the
state after the last frame at or before t, as in the live system.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np
import pandas as pd

from blinkdetect.config import FatigueSettings, PerclosSettings

CORE_FEATURES = ("perclos", "long_closure", "blink_duration", "yawn", "head_drop", "blink_rate")
EXTENDED_FEATURES = ("blink_duration_median", "blink_duration_p90", "blink_amplitude",
                     "blink_avr", "ear_open_std", "pitch_std", "yaw_std",
                     "yawn_rate", "long_closure_rate", "head_drop_rate")
RATE_UNIT_S = 60.0
"""Rates are reported per minute, whatever the window."""


@dataclass(frozen=True)
class WindowSpec:
    """Window length in seconds per feature."""

    perclos_s: float = 60.0
    blink_s: float = 60.0
    blink_rate_s: float = 60.0
    long_closure_s: float = 120.0
    yawn_s: float = 300.0
    head_drop_s: float = 300.0

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{f.name} must be positive, got {value!r}")

    @classmethod
    def baseline(cls, fatigue: FatigueSettings | None = None,
                 perclos: PerclosSettings | None = None) -> "WindowSpec":
        f = fatigue or FatigueSettings()
        p = perclos or PerclosSettings()
        return cls(perclos_s=p.window_s, blink_s=f.blink_window_s, blink_rate_s=60.0,
                   long_closure_s=f.long_closure_window_s, yawn_s=f.yawn_window_s,
                   head_drop_s=f.head_drop_window_s)

    def uniform(self, seconds: float) -> "WindowSpec":
        return replace(self, **{f.name: seconds for f in fields(self)})

    def for_feature(self, name: str) -> float:
        return {
            "perclos": self.perclos_s, "long_closure": self.long_closure_s,
            "blink_duration": self.blink_s, "yawn": self.yawn_s,
            "head_drop": self.head_drop_s, "blink_rate": self.blink_s,
        }[name]


_COVERAGE_CHANNEL = {
    "perclos": "frame_valid", "long_closure": "frame_valid", "blink_duration": "frame_valid",
    "yawn": "mouth_ok", "head_drop": "pose_ok", "blink_rate": "frame_valid",
}
"""Which validity a feature's coverage is measured on: eye features on the
pose-gated frame validity, mouth and head on face presence (not pose-gated)."""


def _prefix(values: np.ndarray) -> np.ndarray:
    """P[i] = sum(values[:i]), length n+1."""
    out = np.zeros(len(values) + 1)
    np.cumsum(values, out=out[1:])
    return out


def eval_indices(t: np.ndarray, step_s: float | None) -> np.ndarray:
    """Frame indices to evaluate at: every frame, or the first frame at or
    after each multiple of `step_s` (plus the last frame)."""
    if step_s is None:
        return np.arange(len(t))
    if step_s <= 0:
        raise ValueError("step_s must be positive")
    bins = np.floor((t - t[0]) / step_s + 1e-9).astype(np.int64)
    first = np.flatnonzero(np.r_[True, np.diff(bins) > 0])
    if first[-1] != len(t) - 1:
        first = np.r_[first, len(t) - 1]
    return first


class _Timeline:
    """Vectorised window queries over one cached recording."""

    def __init__(self, cache: pd.DataFrame) -> None:
        self.t = cache["t"].to_numpy(float)
        if len(self.t) and np.any(np.diff(self.t) < 0):
            raise ValueError("cache timestamps are not monotonic")
        n = len(self.t)
        calibrating = cache["calibrating"].to_numpy(bool)
        self.in_segment = ~calibrating
        # Segment start: first non-calibrating frame after the latest
        # calibrating one (the scorer resets its window on every such frame).
        last_cal = np.where(calibrating, np.arange(n), -1)
        last_cal = np.maximum.accumulate(last_cal) if n else last_cal
        self.seg_start = last_cal + 1
        dt = np.r_[np.diff(self.t), 0.0]
        self._dt = dt
        self._channels = {name: _prefix(cache[name].to_numpy(bool) * dt)
                          for name in ("frame_valid", "mouth_ok", "pose_ok")}
        self.cache = cache

    def coverage(self, k: np.ndarray, seconds: float, channel: str) -> np.ndarray:
        t, s0 = self.t, self.seg_start[k]
        now = t[k]
        start = np.maximum(t[np.minimum(s0, len(t) - 1)], now - seconds)
        span = now - start
        i_s = np.searchsorted(t, start, side="right") - 1
        i_s = np.clip(np.maximum(i_s, s0), 0, len(t) - 1)
        valid_flags = self.cache[channel].to_numpy(bool)
        prefix = self._channels[channel]
        full = np.where(i_s < k, prefix[k] - prefix[np.minimum(i_s + 1, k)], 0.0)
        nxt = np.minimum(i_s + 1, len(t) - 1)
        partial = np.where(i_s < k, valid_flags[i_s] * np.maximum(0.0, t[nxt] - np.maximum(start, t[i_s])), 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = np.where(span > 0, np.minimum(1.0, (full + partial) / np.where(span > 0, span, 1.0)), 0.0)
        return cov

    def valid_time(self, k: np.ndarray) -> np.ndarray:
        prefix = self._channels["frame_valid"]
        return np.maximum(0.0, prefix[k] - prefix[np.minimum(self.seg_start[k], k)])

    def window_events(self, k: np.ndarray, seconds: float, flags: np.ndarray,
                      values: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(count, sum of values) of events emitted in [t_k - seconds, t_k]
        within the current segment."""
        flags = flags & self.in_segment
        counts = _prefix(flags.astype(float))
        sums = _prefix(np.where(flags, values, 0.0) if values is not None else np.zeros(len(flags)))
        lo = np.maximum(self.seg_start[k], np.searchsorted(self.t, self.t[k] - seconds, side="left"))
        lo = np.minimum(lo, k + 1)
        return counts[k + 1] - counts[lo], sums[k + 1] - sums[lo]

    def perclos(self, k: np.ndarray, seconds: float, min_validity: float) -> np.ndarray:
        fed = self.cache["perclos_fed"].to_numpy(bool)
        idx = np.flatnonzero(fed)
        out = np.full(len(k), np.nan)
        if len(idx) < 2:
            return out
        tp = self.t[idx]
        closed = self.cache["perclos_closed"].to_numpy(float)[idx]
        valid = ~np.isnan(closed)
        span = np.r_[np.diff(tp), 0.0]
        vs = _prefix(np.where(valid, span, 0.0))
        cs = _prefix(np.where(valid & (closed > 0.5), span, 0.0))
        nv = _prefix(valid.astype(float))
        now = self.t[k]
        b = np.searchsorted(idx, k, side="right")           # fed samples at frames <= k
        first_seg = np.searchsorted(idx, self.seg_start[k], side="left")
        a = np.maximum(np.searchsorted(tp, now - seconds, side="left"), first_seg)
        total = b - a
        ok = total >= 2
        a_, b_ = a[ok], b[ok]
        valid_seconds = vs[b_ - 1] - vs[a_]
        closed_seconds = cs[b_ - 1] - cs[a_]
        validity = (nv[b_] - nv[a_]) / (b_ - a_)
        reliable = (validity >= min_validity) & (valid_seconds > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            pct = np.where(reliable, closed_seconds / np.where(valid_seconds > 0, valid_seconds, 1.0) * 100.0, np.nan)
        out[ok] = pct
        return out

    def blink_rate(self, k: np.ndarray, seconds: float) -> np.ndarray:
        """Blinks per minute over `seconds`, the baseline's estimator."""
        cache = self.cache
        blink_frames = np.flatnonzero(cache["blink_end"].to_numpy(bool))
        ends = cache["closure_stop"].to_numpy(float)[blink_frames]
        fed = np.flatnonzero(cache["blink_fed"].to_numpy(bool))
        out = np.zeros(len(k))
        if len(fed) == 0:
            return out
        first = self.t[fed[0]]
        now = self.t[k]
        emitted = np.searchsorted(blink_frames, k, side="right")
        if np.all(np.diff(ends) >= 0):
            dropped = np.minimum(np.searchsorted(ends, now - seconds, side="right"), emitted)
            count = (emitted - dropped).astype(float)
        else:  # not observed; keep the exact definition rather than guess
            count = np.array([np.sum(ends[:m] > n - seconds) for m, n in zip(emitted, now)], float)
        elapsed = now - first
        started = k >= fed[0]
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = np.where(elapsed >= seconds, count * RATE_UNIT_S / seconds,
                            np.where(elapsed > 0, count * RATE_UNIT_S / np.where(elapsed > 0, elapsed, 1.0), 0.0))
        return np.where(started, rate, 0.0)


def core_features(cache: pd.DataFrame, spec: WindowSpec | None = None, step_s: float | None = 1.0,
                  fatigue: FatigueSettings | None = None,
                  perclos: PerclosSettings | None = None) -> pd.DataFrame:
    """The six core features, their coverage and availability over time.

    Columns: `frame`, `t`, `in_segment`, `valid_time`, `n_blinks`, and per
    feature `<name>` (raw value, NaN when undefined), `cov_<name>`,
    `avail_<name>` (the baseline's availability rule, weight not considered).
    """
    cfg = fatigue or FatigueSettings()
    pcfg = perclos or PerclosSettings()
    spec = spec or WindowSpec.baseline(cfg, pcfg)
    line = _Timeline(cache)
    k = eval_indices(line.t, step_s) if len(line.t) else np.zeros(0, int)
    out: dict[str, np.ndarray] = {
        "frame": cache["frame"].to_numpy()[k], "t": line.t[k],
        "in_segment": line.in_segment[k], "valid_time": line.valid_time(k),
    }
    blink_flags = cache["blink_end"].to_numpy(bool)
    durations = cache["closure_duration_ms"].to_numpy(float)
    n_blinks, blink_ms = line.window_events(k, spec.blink_s, blink_flags, durations)
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = {
            "perclos": line.perclos(k, spec.perclos_s, pcfg.min_validity) / 100.0,
            "long_closure": line.window_events(k, spec.long_closure_s, cache["long_closure_end"].to_numpy(bool))[0],
            "blink_duration": np.where(n_blinks > 0, blink_ms / np.where(n_blinks > 0, n_blinks, 1.0), np.nan),
            "yawn": line.window_events(k, spec.yawn_s, cache["yawn_end"].to_numpy(bool))[0],
            "head_drop": line.window_events(k, spec.head_drop_s, cache["head_drop_end"].to_numpy(bool))[0],
            "blink_rate": line.blink_rate(k, spec.blink_rate_s),
        }
    out["n_blinks"] = n_blinks
    for name in CORE_FEATURES:
        cov = line.coverage(k, spec.for_feature(name), _COVERAGE_CHANNEL[name])
        avail = ~np.isnan(raw[name]) & (cov >= cfg.min_feature_coverage) & line.in_segment[k]
        if name in ("blink_duration", "blink_rate"):
            avail &= n_blinks >= cfg.min_blinks
        out[name] = raw[name]
        out[f"cov_{name}"] = cov
        out[f"avail_{name}"] = avail
    return pd.DataFrame(out)


def extended_features(cache: pd.DataFrame, window_s: float = 60.0, step_s: float = 1.0) -> pd.DataFrame:
    """Candidate features beyond the baseline's six, for RQ1 (PLAN-02).

    - blink duration median and 90th percentile;
    - blink amplitude (median open EAR in the window minus the closure's
      minimum EAR) and the amplitude/duration ratio (`blink_avr`, s⁻¹), a
      proxy for the amplitude–velocity ratio: the cache has no per-frame
      closing velocity, so half the closure duration stands in for the
      closing time. Named a proxy wherever it is reported;
    - EAR spread while open; pitch and yaw spread (pose-valid frames);
    - yawn / long-closure / head-drop *rates* per minute over the observed
      part of the window, which removes the bias of counting over a window
      longer than the observation.
    """
    line = _Timeline(cache)
    k = eval_indices(line.t, step_s) if len(line.t) else np.zeros(0, int)
    t = line.t
    ear = cache["ear_mean"].to_numpy(float)
    open_frames = (cache["eye_state"].to_numpy() == "OPEN") & cache["frame_valid"].to_numpy(bool)
    pitch, yaw = cache["dpitch"].to_numpy(float), cache["dyaw"].to_numpy(float)
    blink = cache["blink_end"].to_numpy(bool) & line.in_segment
    dur = cache["closure_duration_ms"].to_numpy(float)
    min_ear = cache["closure_min_ear"].to_numpy(float)
    rows = []
    for kk in k:
        lo = max(int(line.seg_start[kk]), int(np.searchsorted(t, t[kk] - window_s, side="left")))
        sl = slice(lo, kk + 1)
        observed_min = max(t[kk] - t[min(lo, kk)], 1e-9) / RATE_UNIT_S
        b = blink[sl]
        d = dur[sl][b]
        open_ear = ear[sl][open_frames[sl]]
        open_ref = np.nanmedian(open_ear) if open_ear.size else np.nan
        amp = open_ref - min_ear[sl][b]
        p, y = pitch[sl], yaw[sl]
        row = {
            "t": t[kk],
            "blink_duration_median": float(np.median(d)) if d.size else np.nan,
            "blink_duration_p90": float(np.percentile(d, 90)) if d.size else np.nan,
            "blink_amplitude": float(np.nanmedian(amp)) if amp.size else np.nan,
            "blink_avr": float(np.nanmedian(amp / (d / 2000.0))) if d.size else np.nan,
            "ear_open_std": float(np.nanstd(open_ear)) if open_ear.size > 1 else np.nan,
            "pitch_std": float(np.nanstd(p)) if np.isfinite(p).sum() > 1 else np.nan,
            "yaw_std": float(np.nanstd(y)) if np.isfinite(y).sum() > 1 else np.nan,
        }
        for name, column in (("yawn_rate", "yawn_end"), ("long_closure_rate", "long_closure_end"),
                             ("head_drop_rate", "head_drop_end")):
            flags = cache[column].to_numpy(bool)[sl] & line.in_segment[sl]
            row[name] = float(flags.sum()) / observed_min if line.in_segment[kk] else np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=["t", *EXTENDED_FEATURES])
