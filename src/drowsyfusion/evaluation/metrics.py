"""Metrics of an index, first per recording, then per configuration.

Truth used: the *staged* scenario of a recording (P1 acted alert or drowsy on
cue). "Separation" therefore means that the index is higher in recordings
with staged drowsiness cues than in alert and control recordings. It is not a
detection rate for real drowsiness.

All levels are those of the index itself. The long-closure override is the
same for every approach and is reported separately, so it cannot hide
differences between them.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
from scipy import stats

from drowsyfusion.fusion.base import RED, UNKNOWN, YELLOW, FusionSeries

ALERT_SCENARIOS = ("alert", "control")
EXPECTED_RANK: Mapping[str, int] = {
    "control": 0, "alert": 0, "frequent_blinks": 1, "yawns": 2, "long_closures": 3, "slow_blinks": 3, "combined": 4}
"""Staged expectation control/A < B < D < C < E. `slow_blinks` is not one of
the sequences; it ranks with the long closures because both prolong the time
the eyes are shut."""


# ------------------------------------------------------------- one recording
def level_flips(level: np.ndarray) -> int:
    """Number of changes between known levels; gaps are bridged."""
    known = level[level != UNKNOWN]
    return int(np.count_nonzero(np.diff(known))) if known.size else 0


def episodes(active: np.ndarray) -> int:
    """Number of separate runs of True."""
    a = np.asarray(active, bool)
    return int(np.count_nonzero(a & ~np.r_[False, a[:-1]])) if a.size else 0


def total_variation(index: np.ndarray) -> float:
    """Sum of absolute changes between neighbouring scored samples."""
    x = index[np.isfinite(index)]
    return float(np.abs(np.diff(x)).sum()) if x.size > 1 else 0.0


def recording_metrics(series: FusionSeries, in_segment: np.ndarray) -> dict[str, float]:
    """Everything a sweep stores about one configuration on one recording.

    Shares refer to the scored time, durations to the sample spacing.
    `median_1` / `median_2` are the medians of the first and second half of
    the scored samples (split-half agreement).
    """
    t, x = series.t[in_segment], series.index[in_segment]
    level, override = series.index_level[in_segment], series.override[in_segment]
    known = np.isfinite(x)
    step = float(np.median(np.diff(t))) if t.size > 1 else 0.0
    out: dict[str, float] = {
        "segment_s": float(t.size * step), "scored_s": float(known.sum() * step),
        "scored_share": float(known.mean()) if t.size else np.nan,
        "override_episodes": episodes(override), "override_share": float(override.mean()) if t.size else np.nan}
    v = x[known]
    if v.size == 0:
        return out | dict.fromkeys(("mean", "median", "p90", "max", "std", "mad", "share_yellow", "share_red", "median_1",
                                    "median_2"), np.nan) | dict.fromkeys(("red_episodes", "flips", "variation"), 0.0)
    half = v.size // 2
    return out | {
        "mean": float(v.mean()), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(v.max()),
        "std": float(v.std(ddof=1)) if v.size > 1 else 0.0, "mad": float(np.median(np.abs(v - np.median(v)))),
        "share_yellow": float((level[known] >= YELLOW).mean()), "share_red": float((level[known] == RED).mean()),
        "red_episodes": float(episodes(level == RED)), "flips": float(level_flips(level)), "variation": total_variation(x),
        "median_1": float(np.median(v[:half])) if half else np.nan, "median_2": float(np.median(v[half:]))}


def agreement(series: FusionSeries, reference: FusionSeries) -> dict[str, float]:
    """Deviation from a reference index on the samples both score."""
    both = np.isfinite(series.index) & np.isfinite(reference.index)
    if not both.any():
        return {"mae_ref": np.nan, "max_ref": np.nan, "kappa_ref": np.nan}
    d = np.abs(series.index[both] - reference.index[both])
    return {"mae_ref": float(d.mean()), "max_ref": float(d.max()),
            "kappa_ref": cohens_kappa(series.index_level[both], reference.index_level[both])}


def cohens_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Unweighted kappa; 1 if both raters agree everywhere on one class."""
    a, b = np.asarray(a), np.asarray(b)
    if a.size == 0:
        return np.nan
    observed = float((a == b).mean())
    expected = sum(float((a == c).mean()) * float((b == c).mean()) for c in np.union1d(a, b))
    return 1.0 if expected >= 1.0 - 1e-12 else (observed - expected) / (1.0 - expected)


# --------------------------------------------------------- one configuration
def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """P(positive > negative) + P(equal) / 2."""
    p, n = (np.asarray(v, float)[np.isfinite(v)] for v in (positive, negative))
    if p.size == 0 or n.size == 0:
        return np.nan
    ranks = stats.rankdata(np.r_[p, n])
    return float((ranks[:p.size].sum() - p.size * (p.size + 1) / 2.0) / (p.size * n.size))


def ordering_tau(value: np.ndarray, scenario: np.ndarray) -> float:
    """Kendall's tau-b between the index and the staged expectation."""
    rank = np.array([EXPECTED_RANK[s] for s in scenario], float)
    ok = np.isfinite(value)
    if ok.sum() < 3 or np.ptp(rank[ok]) == 0:
        return np.nan
    if np.ptp(value[ok]) == 0:
        return 0.0
    return float(stats.kendalltau(rank[ok], value[ok]).statistic)


SUMMARY_METRICS = ("separation_auc", "ordering_tau", "alert_index", "staged_index", "contrast", "alert_yellow_share",
                   "alert_red_share", "alert_red_per_h", "alert_std", "alert_mad", "flips_per_min", "variation_per_min",
                   "split_half_diff", "scored_share")


def summarise(rows: pd.DataFrame) -> dict[str, float]:
    """Configuration-level metrics from the per-recording rows.

    Every recording counts once: separation compares recording medians (one
    number per recording), not the strongly dependent 1 s samples.
    """
    alert = rows["scenario"].isin(ALERT_SCENARIOS).to_numpy()
    median = rows["median"].to_numpy(float)
    a, scored_min = rows[alert], rows["scored_s"].sum() / 60.0
    alert_s = a["scored_s"].to_numpy(float)

    def timed(column: str) -> float:
        v = a[column].to_numpy(float)
        ok = np.isfinite(v)
        return float(np.average(v[ok], weights=alert_s[ok])) if ok.any() and alert_s[ok].sum() > 0 else np.nan

    def mean(v: np.ndarray) -> float:
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else np.nan

    index_alert, index_staged = mean(median[alert]), mean(median[~alert])
    return {
        "separation_auc": auc(median[~alert], median[alert]),
        "ordering_tau": ordering_tau(median, rows["scenario"].to_numpy()),
        "alert_index": index_alert, "staged_index": index_staged, "contrast": index_staged - index_alert,
        "alert_yellow_share": timed("share_yellow"), "alert_red_share": timed("share_red"),
        "alert_red_per_h": float(a["red_episodes"].sum() / (alert_s.sum() / 3600.0)) if alert_s.sum() > 0 else np.nan,
        "alert_std": mean(a["std"].to_numpy(float)), "alert_mad": mean(a["mad"].to_numpy(float)),
        "flips_per_min": float(rows["flips"].sum() / scored_min) if scored_min > 0 else np.nan,
        "variation_per_min": float(rows["variation"].sum() / scored_min) if scored_min > 0 else np.nan,
        "split_half_diff": mean(np.abs(rows["median_1"].to_numpy(float) - rows["median_2"].to_numpy(float))),
        "scored_share": float(rows["scored_s"].sum() / rows["segment_s"].sum()),
    }
