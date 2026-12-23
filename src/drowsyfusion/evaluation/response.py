"""How an index reacts: to events that are really there (latency) and to one
event that is added to a recording (monotonicity)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from drowsyfusion.evaluation.perturb import inject_closed_time, inject_event, lengthen_blinks
from drowsyfusion.fusion.base import FusionSeries

INJECTIONS = ("long_closure", "yawn", "head_drop", "closed_time", "longer_blinks")
CLOSED_SHARE = 0.05
LONGER_MS = 100.0
_TOLERANCE = 1e-9


def inject(cache: pd.DataFrame, kind: str, at: float) -> pd.DataFrame:
    """One known step towards "more drowsy". Events happen at `at`; the two
    gradual changes apply to the whole recording."""
    if kind == "closed_time":
        return inject_closed_time(cache, CLOSED_SHARE)
    if kind == "longer_blinks":
        return lengthen_blinks(cache, LONGER_MS)
    return inject_event(cache, kind, at)


def injection_time(series: FusionSeries, in_segment: np.ndarray) -> float | None:
    """Middle of the scored part of a recording; None if nothing is scored."""
    t = series.t[np.isfinite(series.index) & in_segment]
    return float((t[0] + t[-1]) / 2.0) if t.size else None


def monotonicity(before: FusionSeries, after: FusionSeries, since: float) -> dict[str, float]:
    """Index change over the samples from `since` on that both runs score."""
    ok = np.isfinite(before.index) & np.isfinite(after.index) & (before.t >= since)
    d = after.index[ok] - before.index[ok]
    if d.size == 0:
        return {"samples": 0, "violations": 0, "mean_change": np.nan, "worst_drop": np.nan}
    return {"samples": int(d.size), "violations": int((d < -_TOLERANCE).sum()), "mean_change": float(d.mean()),
            "worst_drop": float(max(0.0, -d.min()))}


def latency(t: np.ndarray, index: np.ndarray, start: float, rise: float, horizon_s: float) -> float | None:
    """Seconds from the start of an event until the index is `rise` points
    above its value just before the event.

    None if the index has no value at the start (warm-up, gap), `inf` if it
    does not rise that far within the horizon."""
    i = int(np.searchsorted(t, start, side="right")) - 1
    if i < 0 or not np.isfinite(index[i]):
        return None
    window = (t > start) & (t <= start + horizon_s) & np.isfinite(index)
    hit = np.flatnonzero(window & (index >= index[i] + rise))
    return float(t[hit[0]] - start) if hit.size else float("inf")
