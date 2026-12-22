"""Statistical comparison of several approaches on the same recordings.

Follows the usual recipe for many methods on many data sets (Demšar 2006):
a Friedman test over the ranks, Nemenyi's critical difference as post-hoc
test, and pairwise Wilcoxon signed-rank tests with Holm's correction plus an
effect size. Every recording is one block.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class FriedmanResult:
    names: tuple[str, ...]
    mean_ranks: tuple[float, ...]
    """1 = best."""
    blocks: int
    statistic: float
    p_value: float
    critical_difference: float
    """Nemenyi, alpha = 0.05: mean ranks further apart differ significantly."""

    def cliques(self) -> list[tuple[int, int]]:
        """Maximal runs of approaches (positions in rank order) that are not
        significantly different; the bars of a critical-difference diagram."""
        r = np.sort(np.asarray(self.mean_ranks))
        runs = []
        for i in range(len(r)):
            j = int(np.searchsorted(r, r[i] + self.critical_difference, side="right")) - 1
            if j > i and not any(a <= i and j <= b for a, b in runs):
                runs.append((i, j))
        return runs


def nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    """q_alpha sqrt(k (k + 1) / (6 n)); q from the studentised range with
    infinite degrees of freedom, divided by sqrt(2)."""
    q = float(stats.studentized_range.ppf(1.0 - alpha, k, np.inf)) / np.sqrt(2.0)
    return q * np.sqrt(k * (k + 1) / (6.0 * n))


def friedman(table: pd.DataFrame, higher_is_better: bool = True) -> FriedmanResult:
    """`table`: one row per recording, one column per approach. Rows with a
    missing value are left out (`blocks` says how many remained)."""
    x = table.dropna().to_numpy(float)
    n, k = x.shape
    names = tuple(map(str, table.columns))
    if n < 2 or k < 3:
        raise ValueError("the Friedman test needs at least 2 recordings and 3 approaches")
    ranks = np.apply_along_axis(stats.rankdata, 1, -x if higher_is_better else x)
    if np.all(ranks == ranks[:, :1]):  # every approach tied everywhere
        statistic, p = 0.0, 1.0
    else:
        res = stats.friedmanchisquare(*x.T)
        statistic, p = float(res.statistic), float(res.pvalue)
    return FriedmanResult(names, tuple(ranks.mean(axis=0).tolist()), n, statistic, p, nemenyi_cd(k, n))


def holm(p: Sequence[float]) -> np.ndarray:
    """Holm's step-down adjusted p values; NaN stays NaN and does not count."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, (len(order) - i) * p[k])
        out[k] = min(1.0, running)
    return out


def rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation of the differences: +1 if all
    are positive, -1 if all are negative."""
    d = d[np.isfinite(d) & (d != 0)]
    if d.size == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def pairwise_wilcoxon(table: pd.DataFrame) -> pd.DataFrame:
    """All pairs of columns: Wilcoxon signed-rank test, Holm-adjusted p and
    rank-biserial effect size (positive = first approach larger)."""
    rows = []
    for a, b in combinations(table.columns, 2):
        d = (table[a] - table[b]).dropna().to_numpy(float)
        nonzero = d[np.abs(d) > 1e-12]
        p = float(stats.wilcoxon(nonzero).pvalue) if nonzero.size else 1.0
        rows.append({"a": a, "b": b, "n": d.size, "n_nonzero": nonzero.size, "median_difference": float(np.median(d)) if d.size else np.nan,
                     "effect": rank_biserial(nonzero), "p": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].to_numpy())
    return out


def bootstrap_recordings(strata: Sequence[str], statistic: Callable[[np.ndarray], np.ndarray | float], n_boot: int,
                         seed: int) -> np.ndarray:
    """Replicates of `statistic(indices)` with recordings drawn with
    replacement within each stratum."""
    strata = np.asarray(strata)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    rng = np.random.default_rng(seed)
    return np.array([statistic(np.concatenate([rng.choice(g, g.size) for g in groups])) for _ in range(n_boot)])


def pareto_front(points: np.ndarray) -> np.ndarray:
    """Mask of the non-dominated rows; every column is better when larger."""
    x = np.asarray(points, float)
    return np.array([not any(np.all(o >= p) and np.any(o > p) for o in x) for p in x])
