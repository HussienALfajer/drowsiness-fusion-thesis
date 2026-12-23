"""Global sensitivity analysis with numpy/scipy only.

- *Morris* elementary effects (Morris 1991; mu* after Campolongo et al.
  2007): cheap screening. mu* measures how much an input matters, sigma how
  non-linear or interaction-driven its effect is.
- *Sobol* indices on a Saltelli design: S1 is the share of the output
  variance explained by an input alone, ST the share including all its
  interactions. Estimators: Saltelli et al. (2010) for S1, Jansen (1999) for
  ST; percentile confidence intervals by resampling the N base samples.

Every function works on the unit cube; `scale` maps to the input ranges.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import qmc


def scale(u: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    bounds = np.asarray(bounds, float)
    if np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("every input needs low < high")
    return bounds[:, 0] + u * (bounds[:, 1] - bounds[:, 0])


# -------------------------------------------------------------------- Morris
def morris_design(d: int, trajectories: int, levels: int, seed: int) -> np.ndarray:
    """(trajectories, d + 1, d) points; consecutive points of a trajectory
    differ in exactly one input by delta = levels / (2 (levels - 1))."""
    if levels < 4 or levels % 2:
        raise ValueError("levels must be an even number >= 4")
    rng = np.random.default_rng(seed)
    delta = levels / (2.0 * (levels - 1))
    starts = np.arange(levels // 2) / (levels - 1)
    out = np.empty((trajectories, d + 1, d))
    for r in range(trajectories):
        x = rng.choice(starts, d)
        up = rng.random(d) < 0.5
        x = np.where(up, x, x + delta)
        out[r, 0] = x
        for k, j in enumerate(rng.permutation(d), 1):
            x = x.copy()
            x[j] += delta if up[j] else -delta
            out[r, k] = x
    return out


def morris_effects(design: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """mu, mu* and sigma per input; `y` has shape (trajectories, d + 1)."""
    r, _, d = design.shape
    effects = np.full((r, d), np.nan)
    for i in range(r):
        step = np.diff(design[i], axis=0)
        j = np.abs(step).argmax(axis=1)
        effects[i, j] = np.diff(y[i]) / step[np.arange(d), j]
    return {"mu": np.nanmean(effects, axis=0), "mu_star": np.nanmean(np.abs(effects), axis=0),
            "sigma": np.nanstd(effects, axis=0, ddof=1)}


# --------------------------------------------------------------------- Sobol
def saltelli_design(d: int, n: int, seed: int) -> np.ndarray:
    """(n (d + 2), d) points: A, B, then A with column i from B for each i."""
    if n < 2 or n & (n - 1):
        raise ValueError("n must be a power of two (balance of the Sobol sequence)")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        base = qmc.Sobol(2 * d, scramble=True, seed=seed).random(n)
    a, b = base[:, :d], base[:, d:]
    blocks = [a, b]
    for i in range(d):
        ab = a.copy()
        ab[:, i] = b[:, i]
        blocks.append(ab)
    return np.vstack(blocks)


def _indices(ya: np.ndarray, yb: np.ndarray, yab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    variance = np.r_[ya, yb].var(ddof=1)
    if not variance > 0:
        return np.full(yab.shape[1], np.nan), np.full(yab.shape[1], np.nan)
    s1 = (yb[:, None] * (yab - ya[:, None])).mean(axis=0) / variance
    st = 0.5 * ((ya[:, None] - yab) ** 2).mean(axis=0) / variance
    return s1, st


def sobol_indices(y: np.ndarray, d: int, bootstrap: int = 0, seed: int = 0) -> dict[str, np.ndarray]:
    """S1 and ST per input from the outputs of `saltelli_design`, with 95 %
    bootstrap intervals when `bootstrap` > 0."""
    y = np.asarray(y, float)
    n = y.size // (d + 2)
    if y.size != n * (d + 2) or not np.all(np.isfinite(y)):
        raise ValueError("y must hold n (d + 2) finite outputs")
    y = y - y[:2 * n].mean()  # centring makes the S1 estimator far less noisy
    ya, yb, yab = y[:n], y[n:2 * n], y[2 * n:].reshape(d, n).T
    s1, st = _indices(ya, yb, yab)
    out = {"S1": s1, "ST": st}
    if bootstrap:
        rng = np.random.default_rng(seed)
        reps = np.empty((bootstrap, 2, d))
        for b in range(bootstrap):
            k = rng.integers(0, n, n)
            reps[b] = _indices(ya[k], yb[k], yab[k])
        for m, name in enumerate(("S1", "ST")):
            out[f"{name}_lo"], out[f"{name}_hi"] = np.nanpercentile(reps[:, m], [2.5, 97.5], axis=0)
    return out
