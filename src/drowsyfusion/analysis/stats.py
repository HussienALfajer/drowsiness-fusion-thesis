"""Statistics shared by the analyses: rank correlations, effect sizes and a
moving-block bootstrap that respects autocorrelation within a recording.

Feature series are sampled every second but computed over windows of tens of
seconds, so neighbouring samples are strongly dependent. An i.i.d. bootstrap
would give confidence intervals that are far too narrow. The moving-block
bootstrap resamples contiguous blocks of `block` samples *within* each
recording (recordings are never spliced into one block), which keeps the
dependence inside a block and the recording structure of the pooled sample.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats


def block_bootstrap_indices(lengths: list[int] | np.ndarray, block: int, rng: np.random.Generator,
                            strata: list[str] | np.ndarray | None = None) -> np.ndarray:
    """Row indices of one bootstrap replicate of a pooled table made of
    consecutive groups (recordings) with the given lengths.

    Two stages. (1) If `strata` is given (one label per group), groups are
    drawn with replacement within their stratum, so the between-recording
    variation of a scenario enters the interval. (2) Within each drawn
    group, a circular block bootstrap (Politis & Romano 1992) draws blocks
    of `block` samples with wrap-around and trims to the group's length.
    The circular form gives every sample the same inclusion probability; the
    plain moving-block form under-weights the start and end of a recording,
    which biases statistics of series that trend over the recording.
    """
    if block < 1:
        raise ValueError("block must be >= 1")
    lengths = np.asarray(lengths, int)
    offsets = np.r_[0, np.cumsum(lengths)[:-1]]
    chosen = np.arange(len(lengths))
    if strata is not None:
        strata = np.asarray(strata)
        if len(strata) != len(lengths):
            raise ValueError("one stratum label per group is required")
        chosen = np.empty(len(lengths), int)
        for s in dict.fromkeys(strata.tolist()):
            members = np.flatnonzero(strata == s)
            chosen[members] = rng.choice(members, size=members.size, replace=True)
    out = []
    for g in chosen:
        n, offset = int(lengths[g]), int(offsets[g])
        if n <= 0:
            continue
        b = min(block, n)
        k = -(-n // b)
        starts = rng.integers(0, n, size=k)
        idx = ((starts[:, None] + np.arange(b)[None, :]) % n).ravel()[:n]
        out.append(offset + idx)
    return np.concatenate(out) if out else np.zeros(0, int)


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    samples = np.asarray(samples, float)
    samples = samples[np.isfinite(samples)]
    if samples.size < 2:
        return (np.nan, np.nan)
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(samples, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def _complete(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


def spearman(x: np.ndarray, y: np.ndarray, min_n: int = 10) -> float:
    """Spearman's rho on pairwise-complete samples; NaN if either side is
    constant or fewer than `min_n` pairs exist."""
    x, y = _complete(np.asarray(x, float), np.asarray(y, float))
    if x.size < min_n or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def kendall(x: np.ndarray, y: np.ndarray, min_n: int = 10) -> float:
    """Kendall's tau-b on pairwise-complete samples (NaN as for `spearman`)."""
    x, y = _complete(np.asarray(x, float), np.asarray(y, float))
    if x.size < min_n or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(stats.kendalltau(x, y).statistic)


def cliffs_delta(treated: np.ndarray, reference: np.ndarray) -> float:
    """P(X > Y) - P(X < Y) for X from `treated`, Y from `reference`; ties
    count half. Computed from mid-ranks in O(n log n)."""
    x = np.asarray(treated, float)
    y = np.asarray(reference, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    n1, n2 = x.size, y.size
    if n1 == 0 or n2 == 0:
        return np.nan
    ranks = stats.rankdata(np.r_[x, y])
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    return float(2.0 * u / (n1 * n2) - 1.0)


def cohens_d(treated: np.ndarray, reference: np.ndarray) -> float:
    """Standardised mean difference with the pooled standard deviation."""
    x = np.asarray(treated, float)
    y = np.asarray(reference, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    n1, n2 = x.size, y.size
    if n1 < 2 or n2 < 2:
        return np.nan
    pooled = ((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2)
    if pooled <= 0:
        return np.nan
    return float((x.mean() - y.mean()) / np.sqrt(pooled))


def bootstrap(statistic: Callable[[np.ndarray], float], lengths: list[int], block: int,
              n_boot: int, seed: int, strata: list[str] | None = None) -> np.ndarray:
    """Replicates of `statistic(indices)` under `block_bootstrap_indices`."""
    rng = np.random.default_rng(seed)
    return np.array([statistic(block_bootstrap_indices(lengths, block, rng, strata)) for _ in range(n_boot)])


def random_tie_ranks(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ranks 0..n-1 with ties broken at random. The window features are
    piecewise constant, and a k-NN mutual-information estimator reads long
    runs of identical values as near-perfect dependence; random tie-breaking
    removes that artefact while keeping the order of distinct values."""
    x = np.asarray(x, float)
    perm = rng.permutation(x.size)
    order = perm[np.argsort(x[perm], kind="stable")]
    ranks = np.empty(x.size)
    ranks[order] = np.arange(x.size)
    return ranks
