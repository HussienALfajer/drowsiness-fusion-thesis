"""Feature analysis for RQ1: which camera features suit a combined index?

Everything here runs on the per-frame cache (PLAN-01), never on video. The
unit of analysis is the 1 s feature series of every recording: the six core
features at the baseline's windows, masked to the samples where the
baseline would *use* them (its availability rule), plus the extended
candidates over a 60 s window. All rows are inside a scoring segment (after
the eye calibration).

Truth used: staged scenario labels (P1 acted alert or drowsy on cue) and the
v2 event annotations. Neither is drowsiness ground truth; effect sizes here
measure whether a feature separates *staged* cues from alert recordings.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from blinkdetect.config import FatigueSettings

from drowsyfusion.analysis.stats import (block_bootstrap_indices, cliffs_delta, cohens_d, kendall,
                                         percentile_ci, random_tie_ranks, spearman)
from drowsyfusion.truth import Truth
from drowsyfusion.windows import CORE_FEATURES, EXTENDED_FEATURES, WindowSpec, core_features, extended_features

ALL_FEATURES = CORE_FEATURES + EXTENDED_FEATURES
ID_COLUMNS = ("recording", "scenario", "subject", "t")
EVENT_KINDS = ("long_closure", "yawn", "head_drop")


@dataclass(frozen=True)
class Source:
    """One recording as the analyses see it."""

    id: str
    scenario: str
    subject: str
    cache: pd.DataFrame
    truth: Truth | None = field(default=None, compare=False)


def feature_table(sources: list[Source], spec: WindowSpec | None = None, step_s: float = 1.0,
                  extended_window_s: float = 60.0) -> pd.DataFrame:
    """Pooled 1 s feature series, one block of rows per recording.

    Core features are NaN where the baseline would not use them; every
    feature has an `avail_<name>` column. Only in-segment samples are kept.
    """
    blocks = []
    for src in sources:
        core = core_features(src.cache, spec, step_s=step_s)
        ext = extended_features(src.cache, window_s=extended_window_s, step_s=step_s)
        if not np.allclose(core["t"].to_numpy(), ext["t"].to_numpy()):
            raise AssertionError(f"{src.id}: core and extended features are sampled differently")
        block = pd.DataFrame({"recording": src.id, "scenario": src.scenario, "subject": src.subject,
                              "t": core["t"].to_numpy()})
        for name in CORE_FEATURES:
            avail = core[f"avail_{name}"].to_numpy(bool)
            block[name] = np.where(avail, core[name].to_numpy(float), np.nan)
            block[f"avail_{name}"] = avail
        for name in EXTENDED_FEATURES:
            values = ext[name].to_numpy(float)
            block[name] = values
            block[f"avail_{name}"] = np.isfinite(values)
        blocks.append(block[core["in_segment"].to_numpy(bool)])
    table = pd.concat(blocks, ignore_index=True)
    return table


def group_blocks(table: pd.DataFrame) -> tuple[list[int], list[str]]:
    """Lengths and scenarios of the consecutive per-recording blocks (the
    bootstrap groups and their strata)."""
    rec = table["recording"].to_numpy()
    if len(rec) == 0:
        return [], []
    cut = np.flatnonzero(rec[1:] != rec[:-1]) + 1
    bounds = np.r_[0, cut, len(rec)]
    names = rec[bounds[:-1]]
    if len(set(names)) != len(names):
        raise ValueError("recording blocks are not contiguous")
    return [int(n) for n in np.diff(bounds)], list(table["scenario"].to_numpy()[bounds[:-1]])


# --------------------------------------------------------------- descriptive
def _describe(values: np.ndarray) -> dict[str, float]:
    total = values.size
    v = values[np.isfinite(values)]
    if v.size == 0:
        return {"n": 0, "missing_share": 1.0 if total else np.nan, "mean": np.nan, "median": np.nan,
                "q25": np.nan, "q75": np.nan, "iqr": np.nan, "p5": np.nan, "p95": np.nan}
    p5, q25, med, q75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": int(v.size), "missing_share": 1.0 - v.size / total, "mean": float(v.mean()),
            "median": float(med), "q25": float(q25), "q75": float(q75), "iqr": float(q75 - q25),
            "p5": float(p5), "p95": float(p95)}


def descriptive(table: pd.DataFrame, by: str, features: tuple[str, ...] = ALL_FEATURES) -> pd.DataFrame:
    """Descriptive statistics per feature and value of `by` (`recording` or
    `scenario`). `missing_share` is the share of in-segment samples without
    a usable value."""
    rows = []
    for key, part in table.groupby(by, sort=False):
        for name in features:
            rows.append({by: key, "feature": name, **_describe(part[name].to_numpy(float))})
    return pd.DataFrame(rows)


def availability(table: pd.DataFrame, features: tuple[str, ...] = ALL_FEATURES) -> pd.DataFrame:
    """Share of in-segment time each feature is available, per scenario and
    over all recordings. Samples are 1 s apart, so the sample share is the
    time share (to within one sample per recording)."""
    rows = []
    groups = [*table.groupby("scenario", sort=False), ("all", table)]
    for scenario, part in groups:
        for name in features:
            rows.append({"scenario": scenario, "feature": name, "n": len(part),
                         "available_share": float(part[f"avail_{name}"].mean()) if len(part) else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------- redundancy
def _pairwise(x: np.ndarray, fn) -> np.ndarray:
    k = x.shape[1]
    out = np.full((k, k), np.nan)
    for i in range(k):
        out[i, i] = 1.0 if np.nanstd(x[:, i]) > 0 else np.nan
        for j in range(i + 1, k):
            out[i, j] = out[j, i] = fn(x[:, i], x[:, j])
    return out


def correlation(table: pd.DataFrame, method: str = "spearman", features: tuple[str, ...] = ALL_FEATURES,
                n_boot: int = 1000, block: int = 60, seed: int = 0,
                resample_recordings: bool = True) -> pd.DataFrame:
    """Pairwise rank correlation (pairwise-complete) with block-bootstrap
    percentile 95 % CIs (recordings resampled within scenario when
    `resample_recordings`). Long format, one row per unordered pair plus
    the diagonal."""
    fn = {"spearman": spearman, "kendall": kendall}[method]
    x = table[list(features)].to_numpy(float)
    point = _pairwise(x, fn)
    lengths, strata = group_blocks(table)
    strata = strata if resample_recordings else None
    rng = np.random.default_rng(seed)
    reps = np.full((n_boot, *point.shape), np.nan)
    for b in range(n_boot):
        reps[b] = _pairwise(x[block_bootstrap_indices(lengths, block, rng, strata)], fn)
    rows = []
    for i, a in enumerate(features):
        for j in range(i, len(features)):
            m = np.isfinite(x[:, i]) & np.isfinite(x[:, j])
            lo, hi = percentile_ci(reps[:, i, j]) if i != j else (np.nan, np.nan)
            rows.append({"a": a, "b": features[j], "method": method, "n": int(m.sum()),
                         "r": point[i, j], "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def as_matrix(long: pd.DataFrame, value: str = "r", features: tuple[str, ...] = ALL_FEATURES) -> pd.DataFrame:
    mat = pd.DataFrame(np.nan, index=list(features), columns=list(features))
    for row in long.itertuples(index=False):
        mat.loc[row.a, row.b] = mat.loc[row.b, row.a] = getattr(row, value)
    return mat


def mutual_information(table: pd.DataFrame, features: tuple[str, ...] = ALL_FEATURES,
                       n_neighbors: int = 3, seed: int = 0, min_n: int = 30) -> pd.DataFrame:
    """Symmetrised k-NN mutual information (nats) between feature pairs on
    pairwise-complete samples, estimated on ranks with random tie-breaking
    (MI is invariant under monotone transforms; the tie-breaking removes the
    artefact of piecewise-constant window series). MI also captures
    non-monotone dependence that a rank correlation misses."""
    x = table[list(features)].to_numpy(float)
    rng = np.random.default_rng(seed)
    rows = []
    for i, a in enumerate(features):
        for j in range(i + 1, len(features)):
            m = np.isfinite(x[:, i]) & np.isfinite(x[:, j])
            xi, xj = x[m, i], x[m, j]
            if m.sum() < min_n or np.ptp(xi) == 0 or np.ptp(xj) == 0:
                mi = np.nan
            else:
                ri, rj = random_tie_ranks(xi, rng), random_tie_ranks(xj, rng)
                zi, zj = (ri - ri.mean()) / ri.std(), (rj - rj.mean()) / rj.std()
                mi_ij = mutual_info_regression(zi[:, None], zj, n_neighbors=n_neighbors, random_state=seed)[0]
                mi_ji = mutual_info_regression(zj[:, None], zi, n_neighbors=n_neighbors, random_state=seed)[0]
                mi = float((mi_ij + mi_ji) / 2.0)
            rows.append({"a": a, "b": features[j], "n": int(m.sum()), "mi": mi})
    return pd.DataFrame(rows)


# ----------------------------------------------------------- discriminability
def effect_sizes(table: pd.DataFrame, reference: tuple[str, ...], groups: tuple[str, ...],
                 features: tuple[str, ...] = ALL_FEATURES, n_boot: int = 1000, block: int = 60,
                 seed: int = 0, resample_recordings: bool = True) -> pd.DataFrame:
    """Cliff's delta and Cohen's d of each staged cue scenario against the
    reference scenarios (positive = larger in the staged scenario), with
    block-bootstrap 95 % CIs (recordings resampled within scenario when
    `resample_recordings`, circular blocks within every recording)."""
    rows = []
    for g_index, group in enumerate(groups):
        part = table[table["scenario"].isin((*reference, group))].reset_index(drop=True)
        if not (part["scenario"] == group).any():
            continue
        is_group = (part["scenario"] == group).to_numpy()
        x = part[list(features)].to_numpy(float)
        lengths, strata = group_blocks(part)
        strata = strata if resample_recordings else None

        def measure(idx: np.ndarray) -> np.ndarray:
            g = is_group[idx]
            xs = x[idx]
            return np.array([[cliffs_delta(xs[g, f], xs[~g, f]), cohens_d(xs[g, f], xs[~g, f])]
                             for f in range(len(features))])

        point = measure(np.arange(len(part)))
        rng = np.random.default_rng(seed + g_index)
        reps = np.array([measure(block_bootstrap_indices(lengths, block, rng, strata)) for _ in range(n_boot)])
        for f, name in enumerate(features):
            d_lo, d_hi = percentile_ci(reps[:, f, 0])
            c_lo, c_hi = percentile_ci(reps[:, f, 1])
            rows.append({"scenario": group, "feature": name,
                         "n_group": int(np.isfinite(x[is_group, f]).sum()),
                         "n_reference": int(np.isfinite(x[~is_group, f]).sum()),
                         "cliffs_delta": point[f, 0], "cliffs_lo": d_lo, "cliffs_hi": d_hi,
                         "cohens_d": point[f, 1], "cohens_lo": c_lo, "cohens_hi": c_hi})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- latency
def normal_anchor(name: str, settings: FatigueSettings | None = None) -> float:
    return float(getattr(settings or FatigueSettings(), f"{name}_normal"))


def event_lags(sources: list[Source], spec: WindowSpec | None = None, horizon_s: float = 30.0,
               settings: FatigueSettings | None = None) -> pd.DataFrame:
    """Time from the start of each annotated event to the first frame at
    which a core feature is available and above its normal anchor.

    `status` is `crossed`, `not_reached` (not within `horizon_s`) or
    `already_above` (above the anchor on the last frame before the event,
    so the event cannot be credited with the crossing). Only v2 truth.
    Feature values are evaluated on every frame, so the lag resolution is
    one frame, not one second.
    """
    cfg = settings or FatigueSettings()
    rows = []
    for src in sources:
        if src.truth is None or src.truth.version < 2:
            continue
        core = core_features(src.cache, spec, step_s=None, fatigue=cfg)
        t = core["t"].to_numpy(float)
        for kind in EVENT_KINDS:
            for start, end in src.truth.events(kind) or ():
                for name in CORE_FEATURES:
                    anchor = normal_anchor(name, cfg)
                    above = core[f"avail_{name}"].to_numpy(bool) & (core[name].to_numpy(float) > anchor)
                    before = np.flatnonzero(t < start)
                    if before.size and above[before[-1]]:
                        status, lag = "already_above", np.nan
                    else:
                        hit = np.flatnonzero((t >= start) & (t <= start + horizon_s) & above)
                        status, lag = ("crossed", float(t[hit[0]] - start)) if hit.size else ("not_reached", np.nan)
                    rows.append({"recording": src.id, "kind": kind, "start": start, "end": end,
                                 "duration_s": end - start, "feature": name, "anchor": anchor,
                                 "status": status, "lag_s": lag})
    return pd.DataFrame(rows, columns=["recording", "kind", "start", "end", "duration_s", "feature",
                                       "anchor", "status", "lag_s"])


def lag_summary(lags: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (kind, name), part in lags.groupby(["kind", "feature"], sort=False):
        crossed = part.loc[part["status"] == "crossed", "lag_s"]
        rows.append({"kind": kind, "feature": name, "events": len(part),
                     "crossed": len(crossed), "already_above": int((part["status"] == "already_above").sum()),
                     "not_reached": int((part["status"] == "not_reached").sum()),
                     "lag_median_s": float(crossed.median()) if len(crossed) else np.nan,
                     "lag_max_s": float(crossed.max()) if len(crossed) else np.nan})
    return pd.DataFrame(rows)
