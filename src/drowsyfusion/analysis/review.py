"""Measured review of the baseline's feature calculations (work package 2).

Each check answers one question about `blinkdetect.fatigue` with numbers
from the cache and a verdict produced by a stated rule, so the verdict is
reproducible and can be argued with. The baseline is not changed; a
confirmed issue becomes a finding in the thesis and a design input for the
fusion approaches (PLAN-03).

Verdicts: `confirmed` (the suspected issue is real at the stated
threshold), `minor` (measurable but below the threshold), `not_confirmed`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from blinkdetect.config import FatigueSettings

from drowsyfusion.analysis.features import Source, normal_anchor
from drowsyfusion.analysis.stats import spearman
from drowsyfusion.truth import overlaps
from drowsyfusion.windows import CORE_FEATURES, RATE_UNIT_S, WindowSpec, _Timeline, core_features


@dataclass
class ReviewItem:
    id: str
    title: str
    question: str
    rule: str
    verdict: str
    statement: str
    numbers: dict[str, Any] = field(default_factory=dict)
    table: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sub_score(name: str, values: np.ndarray, settings: FatigueSettings | None = None) -> np.ndarray:
    """The baseline's clipped linear sub-score for a raw feature value."""
    cfg = settings or FatigueSettings()
    lo, hi = getattr(cfg, f"{name}_normal"), getattr(cfg, f"{name}_severe")
    return np.clip((np.asarray(values, float) - lo) / (hi - lo), 0.0, 1.0)


def _segment_elapsed(cache: pd.DataFrame, k: np.ndarray) -> np.ndarray:
    line = _Timeline(cache)
    return line.t[k] - line.t[np.minimum(line.seg_start[k], len(line.t) - 1)]


def _frame_index(cache: pd.DataFrame, frames: np.ndarray) -> np.ndarray:
    return np.searchsorted(cache["frame"].to_numpy(), frames)


def _r(x: float, nd: int = 3) -> float:
    return float(round(x, nd)) if np.isfinite(x) else float("nan")


# ------------------------------------------------------------------ R1
def review_blink_rate(sources: list[Source], spec: WindowSpec, settings: FatigueSettings,
                      threshold: float = 0.1) -> ReviewItem:
    """Baseline rate (pipeline's `blinks_per_minute`: blink *ends* in the
    last 60 s, extrapolated over the elapsed time since the blink machine
    started) against a rate counted like every other windowed feature
    (blinks *emitted* in the segment's last `blink_window_s`, divided by the
    observed part of that window)."""
    diffs, sdiffs, early = [], [], []
    rows = []
    for src in sources:
        core = core_features(src.cache, spec, step_s=1.0, fatigue=settings)
        k = _frame_index(src.cache, core["frame"].to_numpy())
        elapsed = _segment_elapsed(src.cache, k)
        observed = np.minimum(elapsed, spec.blink_s)
        with np.errstate(invalid="ignore", divide="ignore"):
            alt = np.where(observed > 0, core["n_blinks"].to_numpy() * RATE_UNIT_S / observed, np.nan)
        use = core["avail_blink_rate"].to_numpy(bool) & np.isfinite(alt)
        base = core["blink_rate"].to_numpy(float)
        d = np.abs(base[use] - alt[use])
        sd = np.abs(sub_score("blink_rate", base[use], settings) - sub_score("blink_rate", alt[use], settings))
        diffs.append(d)
        sdiffs.append(sd)
        early.append(elapsed[use] < spec.blink_rate_s)
        if d.size:
            rows.append({"recording": src.id, "n": int(d.size), "abs_diff_median": _r(np.median(d)),
                         "abs_diff_max": _r(d.max()), "sub_score_diff_max": _r(sd.max())})
    d, sd, e = np.concatenate(diffs), np.concatenate(sdiffs), np.concatenate(early)
    p95 = float(np.percentile(sd, 95)) if sd.size else np.nan
    numbers = {"samples": int(d.size), "abs_diff_median_per_min": _r(np.median(d)),
               "abs_diff_p95_per_min": _r(np.percentile(d, 95)), "abs_diff_max_per_min": _r(d.max()),
               "share_diff_over_2_per_min": _r(np.mean(d > 2.0)),
               "sub_score_diff_p95": _r(p95), "sub_score_diff_max": _r(sd.max()),
               "share_samples_extrapolated": _r(np.mean(e)),
               "abs_diff_median_extrapolated": _r(np.median(d[e])) if e.any() else float("nan"),
               "abs_diff_median_full_window": _r(np.median(d[~e])) if (~e).any() else float("nan")}
    verdict = "confirmed" if p95 >= threshold else "minor" if sd.max() > 0 else "not_confirmed"
    statement = (f"The baseline rate and a window-consistent count differ by a median of "
                 f"{numbers['abs_diff_median_per_min']} blinks/min (p95 {numbers['abs_diff_p95_per_min']}, "
                 f"max {numbers['abs_diff_max_per_min']}); the blink-rate sub-score differs by up to "
                 f"{numbers['sub_score_diff_max']} (p95 {numbers['sub_score_diff_p95']}). "
                 f"{numbers['share_samples_extrapolated'] * 100:.0f} % of the used samples lie in the first "
                 f"{spec.blink_rate_s:.0f} s, where the baseline extrapolates.")
    return ReviewItem("R1", "Blink-rate estimator",
                      "Does using the pipeline's running `blinks_per_minute` instead of a count over "
                      "`blink_window_s` change the feature?",
                      f"confirmed if the p95 sub-score difference is >= {threshold}", verdict, statement,
                      numbers, rows)


# ------------------------------------------------------------------ R2
def review_window_lengths(sources: list[Source], spec: WindowSpec, settings: FatigueSettings) -> ReviewItem:
    """How much of each nominal window is ever observed, and the resulting
    bias of event counts that are compared with anchors defined per full
    window (a constant event rate yields count = rate x observed time)."""
    rows = []
    seg_durations = []
    for src in sources:
        line = _Timeline(src.cache)
        k = np.flatnonzero(line.in_segment)
        if k.size:
            seg_durations.append(float(_segment_elapsed(src.cache, k).max()))
    pooled: dict[str, list[np.ndarray]] = {name: [] for name in CORE_FEATURES}
    for src in sources:
        line = _Timeline(src.cache)
        k = np.flatnonzero(line.in_segment)
        elapsed = _segment_elapsed(src.cache, k)
        for name in CORE_FEATURES:
            pooled[name].append(elapsed)
    for name in CORE_FEATURES:
        w = spec.for_feature(name) if name != "blink_rate" else spec.blink_rate_s
        el = np.concatenate(pooled[name])
        rows.append({"feature": name, "window_s": w, "full_window_share": _r(np.mean(el >= w)),
                     "effective_fraction_mean": _r(np.mean(np.minimum(el, w) / w)),
                     "effective_fraction_max": _r(np.max(np.minimum(el, w) / w))})
    by = {r["feature"]: r for r in rows}
    numbers = {"segment_duration_min_s": _r(min(seg_durations), 1), "segment_duration_max_s": _r(max(seg_durations), 1),
               "yawn_full_window_share": by["yawn"]["full_window_share"],
               "yawn_effective_fraction_mean": by["yawn"]["effective_fraction_mean"],
               "yawn_effective_fraction_max": by["yawn"]["effective_fraction_max"],
               "head_drop_effective_fraction_mean": by["head_drop"]["effective_fraction_mean"],
               "long_closure_full_window_share": by["long_closure"]["full_window_share"],
               "long_closure_effective_fraction_mean": by["long_closure"]["effective_fraction_mean"]}
    confirmed = by["yawn"]["full_window_share"] == 0 or by["head_drop"]["full_window_share"] == 0
    verdict = "confirmed" if confirmed else "minor"
    statement = (f"Scoring segments last {numbers['segment_duration_min_s']}–{numbers['segment_duration_max_s']} s. "
                 f"The 300 s yawn/head-drop window is never full (full-window share {by['yawn']['full_window_share']}); "
                 f"on average only {by['yawn']['effective_fraction_mean'] * 100:.0f} % of it is observed "
                 f"(at most {by['yawn']['effective_fraction_max'] * 100:.0f} %), so a constant event rate is "
                 f"under-scored by the same factor against the per-300 s anchor. The 120 s long-closure window is "
                 f"full in {by['long_closure']['full_window_share'] * 100:.0f} % of the samples.")
    return ReviewItem("R2", "Window length vs. recording length",
                      "Do the yawn/head-drop windows (300 s) exceed the recordings, and how large is the "
                      "resulting count bias?", "confirmed if a 300 s window is never full", verdict,
                      statement, numbers, rows)


# ------------------------------------------------------------------ R3
def long_closure_intervals(cache: pd.DataFrame) -> list[tuple[float, float]]:
    rows = cache.loc[cache["long_closure_end"].to_numpy(bool) & ~cache["calibrating"].to_numpy(bool),
                     ["closure_start", "closure_stop"]]
    return [(float(a), float(b)) for a, b in rows.to_numpy()]


def _closed_time(cache: pd.DataFrame, intervals: list[tuple[float, float]]) -> tuple[float, float]:
    """(P80-closed time fed to PERCLOS in segment, the part inside `intervals`)."""
    fed = cache["perclos_fed"].to_numpy(bool) & ~cache["calibrating"].to_numpy(bool)
    t = cache["t"].to_numpy(float)
    idx = np.flatnonzero(fed)
    if idx.size < 2:
        return 0.0, 0.0
    tp = t[idx]
    span = np.r_[np.diff(tp), 0.0]
    closed = cache["perclos_closed"].to_numpy(float)[idx] > 0.5
    inside = np.zeros(idx.size, bool)
    for a, b in intervals:
        inside |= (tp >= a) & (tp < b)
    return float(span[closed].sum()), float(span[closed & inside].sum())


def review_closure_overlap(sources: list[Source], table: pd.DataFrame, threshold: float = 0.25) -> ReviewItem:
    """PERCLOS and the long-closure count both measure closed time: share of
    PERCLOS closed time that lies inside detected long closures, and the
    rank correlation of the two features."""
    rows = []
    tot_closed = tot_inside = 0.0
    for src in sources:
        iv = long_closure_intervals(src.cache)
        closed, inside = _closed_time(src.cache, iv)
        if iv:
            tot_closed += closed
            tot_inside += inside
            rows.append({"recording": src.id, "long_closures": len(iv), "closed_s": _r(closed, 2),
                         "inside_long_closures_s": _r(inside, 2),
                         "share": _r(inside / closed) if closed > 0 else float("nan")})
    share = tot_inside / tot_closed if tot_closed > 0 else np.nan
    rho = spearman(table["perclos"].to_numpy(), table["long_closure"].to_numpy())
    rho_dur = spearman(table["perclos"].to_numpy(), table["blink_duration"].to_numpy())
    numbers = {"recordings_with_long_closures": len(rows), "closed_share_inside_long_closures": _r(share),
               "spearman_perclos_long_closure": _r(rho), "shared_rank_variance": _r(rho ** 2),
               "spearman_perclos_blink_duration": _r(rho_dur)}
    verdict = "confirmed" if (share >= threshold or rho ** 2 >= threshold) else "minor"
    statement = (f"In the {len(rows)} recordings with detected long closures, {share * 100:.1f} % of the "
                 f"PERCLOS closed time lies inside those long closures, i.e. it is counted by both features. "
                 f"Pooled over all recordings Spearman rho(PERCLOS, long closures) = {rho:.2f} "
                 f"(shared rank variance {rho ** 2:.2f}).")
    return ReviewItem("R3", "PERCLOS and long closures count the same closed time",
                      "How much variance and closed time do PERCLOS and the long-closure count share?",
                      f"confirmed if the shared closed-time share or rho^2 is >= {threshold}", verdict,
                      statement, numbers, rows)


# ------------------------------------------------------------------ R4
def review_false_long_closures(sources: list[Source], spec: WindowSpec, settings: FatigueSettings,
                               focus: str = "seq_D_yawns", threshold: float = 0.1) -> ReviewItem:
    """Detected long closures that match no annotated long closure (v2 truth)
    are false; how far do their closed frames move PERCLOS? The cleaned
    variant marks the PERCLOS samples inside a false long closure as open —
    an upper bound on the effect, because a squint may still be >= 80 %
    closed and P80 would then count it legitimately."""
    rows = []
    for src in sources:
        if src.truth is None or src.truth.version < 2:
            continue
        truth_iv = src.truth.long_closures or ()
        detected = long_closure_intervals(src.cache)
        false_iv = [iv for iv in detected if not overlaps(iv, truth_iv)]
        orig = core_features(src.cache, spec, step_s=1.0, fatigue=settings)
        clean_cache = src.cache.copy()
        if false_iv:
            t = clean_cache["t"].to_numpy(float)
            inside = np.zeros(len(t), bool)
            for a, b in false_iv:
                inside |= (t >= a) & (t < b)
            fix = inside & clean_cache["perclos_fed"].to_numpy(bool) & np.isfinite(clean_cache["perclos_closed"].to_numpy(float))
            clean_cache.loc[fix, "perclos_closed"] = 0.0
        clean = core_features(clean_cache, spec, step_s=1.0, fatigue=settings) if false_iv else orig
        po = orig["perclos"].where(orig["avail_perclos"]).to_numpy(float)
        pc = clean["perclos"].where(clean["avail_perclos"]).to_numpy(float)
        so, sc = sub_score("perclos", po, settings), sub_score("perclos", pc, settings)
        rows.append({"recording": src.id, "detected": len(detected), "annotated": len(truth_iv),
                     "false": len(false_iv),
                     "perclos_max": _r(np.nanmax(po)) if np.isfinite(po).any() else float("nan"),
                     "perclos_max_clean": _r(np.nanmax(pc)) if np.isfinite(pc).any() else float("nan"),
                     "share_above_severe": _r(np.nanmean(po >= settings.perclos_severe)) if np.isfinite(po).any() else float("nan"),
                     "share_above_severe_clean": _r(np.nanmean(pc >= settings.perclos_severe)) if np.isfinite(pc).any() else float("nan"),
                     "sub_score_shift_max": _r(np.nanmax(so - sc)) if np.isfinite(so - sc).any() else 0.0})
    df = pd.DataFrame(rows)
    f = df[df["recording"] == focus].iloc[0].to_dict() if (df["recording"] == focus).any() else {}
    numbers = {"recordings_v2": len(df), "false_long_closures_total": int(df["false"].sum()),
               "recordings_with_false": int((df["false"] > 0).sum()),
               "focus": focus, **{f"focus_{k}": v for k, v in f.items() if k != "recording"},
               "sub_score_shift_max_any": _r(df["sub_score_shift_max"].max())}
    shift = f.get("sub_score_shift_max", 0.0)
    verdict = "confirmed" if shift >= threshold else "minor" if shift > 0 else "not_confirmed"
    statement = (f"{numbers['false_long_closures_total']} detected long closures in "
                 f"{numbers['recordings_with_false']} of {len(df)} v2 recordings match no annotation. In {focus} "
                 f"({f.get('false', 0)} false), treating their frames as open lowers the maximum PERCLOS from "
                 f"{f.get('perclos_max')} to {f.get('perclos_max_clean')} and the time at or above the severe "
                 f"anchor from {f.get('share_above_severe', 0) * 100:.0f} % to "
                 f"{f.get('share_above_severe_clean', 0) * 100:.0f} %; the PERCLOS sub-score drops by up to {shift}.")
    return ReviewItem("R4", "PERCLOS sensitivity to false long closures",
                      "How much of PERCLOS in the yawn sequence D is produced by squints that the baseline "
                      "classifies as long closures?",
                      f"confirmed if the PERCLOS sub-score in {focus} shifts by >= {threshold}", verdict,
                      statement, numbers, df.to_dict("records"))


# ------------------------------------------------------------------ R5
def review_ear_weight_share(spearman_long: pd.DataFrame, settings: FatigueSettings,
                            threshold: float = 0.5) -> ReviewItem:
    """Three EAR-derived features carry most of the baseline weight; are they
    redundant? Reports the pairwise Spearman rho (with block-bootstrap CI)
    and the effective number of independent features (participation ratio
    of the eigenvalues of their correlation matrix: 3 = independent,
    1 = one feature in three guises)."""
    ear = ("perclos", "long_closure", "blink_duration")
    weights = {n: getattr(settings, f"{n}_weight") for n in CORE_FEATURES}
    share = sum(weights[n] for n in ear) / sum(weights.values())
    sel = spearman_long[spearman_long["a"].isin(ear) & spearman_long["b"].isin(ear) & (spearman_long["a"] != spearman_long["b"])]
    mat = np.eye(3)
    rows = []
    for row in sel.itertuples(index=False):
        i, j = ear.index(row.a), ear.index(row.b)
        mat[i, j] = mat[j, i] = row.r if np.isfinite(row.r) else 0.0
        rows.append({"a": row.a, "b": row.b, "rho": _r(row.r), "ci_lo": _r(row.ci_lo), "ci_hi": _r(row.ci_hi), "n": row.n})
    lam = np.clip(np.linalg.eigvalsh(mat), 0, None)
    eff = float(lam.sum() ** 2 / (lam ** 2).sum())
    mean_rho = float(np.mean([r["rho"] for r in rows]))
    numbers = {"weight_share": _r(share), "mean_abs_rho": _r(float(np.mean([abs(r["rho"]) for r in rows]))),
               "mean_rho": _r(mean_rho), "effective_features": _r(eff, 2)}
    verdict = "confirmed" if abs(mean_rho) >= threshold else "minor" if abs(mean_rho) >= 0.3 else "not_confirmed"
    pairs = "; ".join(f"{r['a']}/{r['b']} {r['rho']} [{r['ci_lo']}, {r['ci_hi']}]" for r in rows)
    statement = (f"PERCLOS, long closures and blink duration carry {share * 100:.0f} % of the weight. Their "
                 f"pairwise Spearman rho: {pairs}. Effective number of independent features: {eff:.2f} of 3.")
    return ReviewItem("R5", "Redundancy of the EAR-derived features",
                      "Are the three EAR-derived features, which carry 65 % of the weight, redundant?",
                      f"confirmed if the mean pairwise rho is >= {threshold} (minor from 0.3)", verdict,
                      statement, numbers, rows)


# ------------------------------------------------------------------ R6
def _alert_only(table: pd.DataFrame, name: str, normal: float) -> dict[str, float]:
    v = table.loc[table["scenario"] == "alert", name].to_numpy(float)
    v = v[np.isfinite(v)]
    return {"alert_n": int(v.size), "alert_share_above_normal": _r(np.mean(v > normal)) if v.size else float("nan")}


def review_anchors(table: pd.DataFrame, reference: tuple[str, ...], settings: FatigueSettings,
                   threshold: float = 0.25) -> ReviewItem:
    """Population anchors against P1's own alert data: how often does an
    alert recording already sit above the 'normal' anchor, or at the
    'severe' one? A feature that is above normal most of the time while
    alert contributes a constant offset to the index, not a signal."""
    ref = table[table["scenario"].isin(reference)]
    rows = []
    for name in CORE_FEATURES:
        v = ref[name].to_numpy(float)
        v = v[np.isfinite(v)]
        normal, severe = normal_anchor(name, settings), float(getattr(settings, f"{name}_severe"))
        rows.append({"feature": name, "n": int(v.size), "normal": normal, "severe": severe,
                     "median": _r(np.median(v)) if v.size else float("nan"),
                     "p95": _r(np.percentile(v, 95)) if v.size else float("nan"),
                     "share_above_normal": _r(np.mean(v > normal)) if v.size else float("nan"),
                     "share_at_severe": _r(np.mean(v >= severe)) if v.size else float("nan"),
                     **_alert_only(table, name, normal)})
    flagged = [r["feature"] for r in rows if np.isfinite(r["share_above_normal"]) and r["share_above_normal"] >= threshold]
    numbers = {"reference_samples": len(ref), "flagged": flagged,
               **{f"{r['feature']}_share_above_normal": r["share_above_normal"] for r in rows},
               **{f"{r['feature']}_share_at_severe": r["share_at_severe"] for r in rows}}
    verdict = "confirmed" if flagged else "not_confirmed"
    detail = "; ".join(f"{r['feature']} {r['share_above_normal'] * 100:.0f} % above normal "
                       f"({r['share_at_severe'] * 100:.0f} % at severe)" for r in rows if np.isfinite(r["share_above_normal"]))
    statement = (f"In P1's alert and control recordings ({len(ref)} samples): {detail}. "
                 f"Flagged (>= {threshold * 100:.0f} % above normal while alert): {', '.join(flagged) or 'none'}.")
    return ReviewItem("R6", "Population anchors vs. P1's alert data",
                      "Do the literature anchors fit the one person the system was built on?",
                      f"confirmed if a feature is above its normal anchor in >= {threshold * 100:.0f} % of "
                      f"alert samples", verdict, statement, numbers, rows)


def review_all(sources: list[Source], table: pd.DataFrame, spearman_long: pd.DataFrame,
               reference: tuple[str, ...], spec: WindowSpec | None = None,
               settings: FatigueSettings | None = None) -> list[ReviewItem]:
    cfg = settings or FatigueSettings()
    spec = spec or WindowSpec.baseline(cfg)
    return [
        review_blink_rate(sources, spec, cfg),
        review_window_lengths(sources, spec, cfg),
        review_closure_overlap(sources, table),
        review_false_long_closures(sources, spec, cfg),
        review_ear_weight_share(spearman_long, cfg),
        review_anchors(table, reference, cfg),
    ]
