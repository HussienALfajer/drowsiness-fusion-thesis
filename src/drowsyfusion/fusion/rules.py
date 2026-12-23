"""The closed-form fusion rules: linear, power mean, decorrelated, Bayesian
and Dempster-Shafer. The Mamdani rule is in `fuzzy.py`, the supervised
models in `supervised.py`.

All of them read sub-scores in [0, 1] (0 = the feature looks alert, 1 = the
feature looks severely drowsy) and relative weights. Missing features are
left out by the first four (the remaining weights are renormalised) and
become ignorance in the evidential rule.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

import numpy as np

from drowsyfusion.fusion.base import RuleResult, proportional, weight_share


def _shares(used: np.ndarray, w: np.ndarray) -> np.ndarray:
    active = used * w
    return active / active.sum(axis=1, keepdims=True)


# -------------------------------------------------------------------- linear
@dataclass(frozen=True)
class WeightedLinear:
    """Weighted arithmetic mean, the baseline's rule. Fully compensatory."""

    kind: str = field(default="linear", init=False)
    monotone: bool = field(default=True, init=False)
    gated: bool = field(default=True, init=False)

    def combine(self, s: np.ndarray, used: np.ndarray, w: np.ndarray, coverage: np.ndarray) -> RuleResult:
        # Summed term by term in feature order, so that the result is the
        # baseline's floating-point number and not merely close to it.
        total, available = np.zeros(len(s)), np.zeros(len(s))
        for j in range(s.shape[1]):
            total = total + np.where(used[:, j], w[j] * s[:, j], 0.0)
            available = available + np.where(used[:, j], w[j], 0.0)
        index = 100.0 * total / available
        contributions = np.where(used, 100.0 * w * s / available[:, None], 0.0)
        return RuleResult(index, contributions, weight_share(used, w, coverage))

    def to_params(self) -> dict[str, Any]:
        return {}


# ---------------------------------------------------------------- power mean
@dataclass(frozen=True)
class PowerMean:
    """Weighted power mean `(sum w_i s_i^p)^(1/p)`.

    One parameter says how compensatory the fusion is: p = 1 is the linear
    mean, p = 0 the geometric mean, p -> +inf the maximum (OR), p -> -inf the
    minimum (AND). For p <= 0 a single sub-score of 0 makes the index 0.

    Contributions follow from Euler's theorem: the mean M is homogeneous of
    degree 1, so `M = sum s_i dM/ds_i = sum M w_i (s_i / M)^p` exactly.
    """

    p: float = 2.0
    kind: str = field(default="power", init=False)
    monotone: bool = field(default=True, init=False)
    gated: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        if math.isnan(self.p):
            raise ValueError("p must be a number or +-infinity")

    def combine(self, s: np.ndarray, used: np.ndarray, w: np.ndarray, coverage: np.ndarray) -> RuleResult:
        share = _shares(used, w)
        n, m = s.shape
        if math.isinf(self.p):
            fill = -np.inf if self.p > 0 else np.inf
            masked = np.where(used, s, fill)
            mean = masked.max(axis=1) if self.p > 0 else masked.min(axis=1)
            tied = (masked == mean[:, None]) * share
            parts = mean[:, None] * tied / tied.sum(axis=1, keepdims=True)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                logs = np.where(used, np.log(s), 0.0)
                if self.p == 0.0:
                    log_mean = (share * np.where(share > 0, logs, 0.0)).sum(axis=1)
                else:
                    terms = np.where(share > 0, np.log(np.where(share > 0, share, 1.0)) + self.p * logs, -np.inf)
                    top = terms.max(axis=1)
                    shifted = np.where(np.isfinite(top)[:, None], terms - top[:, None], -np.inf)
                    log_mean = np.where(np.isfinite(top), top + np.log(np.exp(shifted).sum(axis=1)), top) / self.p
                mean = np.clip(np.nan_to_num(np.exp(log_mean), nan=0.0), 0.0, 1.0)
                positive = mean > 0
                parts = np.zeros((n, m))
                if self.p == 0.0:
                    parts = mean[:, None] * share
                else:
                    ratio = np.where(share > 0, self.p * (logs - np.where(positive, log_mean, 0.0)[:, None]), -np.inf)
                    parts = np.where(positive[:, None], mean[:, None] * share * np.exp(ratio), 0.0)
        return RuleResult(100.0 * mean, 100.0 * parts, weight_share(used, w, coverage))

    def to_params(self) -> dict[str, Any]:
        return {"p": self.p if math.isfinite(self.p) else ("inf" if self.p > 0 else "-inf")}


# -------------------------------------------------------------- decorrelated
@dataclass(frozen=True)
class Decorrelated:
    """Linear fusion whose weights are corrected for redundancy.

    `inverse`: `w' = max(0, C^-1 w)` with C the feature correlation matrix,
    shrunk towards the identity by `shrinkage`. Two perfectly redundant
    features then share the weight of one. `pca`: the first principal
    component of the standardised sub-scores, `w'_i = max(0, l_i) / sd_i`;
    the literature weights are ignored except that a weight of 0 still
    switches a feature off.

    C is estimated from data (`fit`) without the recording that is scored.
    """

    mode: str = "inverse"
    shrinkage: float = 0.1
    sd_floor: float = 0.1
    corr: tuple[tuple[float, ...], ...] | None = None
    sd: tuple[float, ...] | None = None
    kind: str = field(default="decorrelated", init=False)
    monotone: bool = field(default=True, init=False)
    gated: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        if self.mode not in ("inverse", "pca"):
            raise ValueError(f"unknown decorrelation mode {self.mode!r}")
        if not 0 < self.shrinkage <= 1:
            raise ValueError("shrinkage must be in (0, 1]")

    def fit(self, s: np.ndarray, used: np.ndarray) -> "Decorrelated":
        """Pairwise-complete Pearson correlation of the sub-scores; pairs
        with fewer than 10 samples or a constant side count as 0."""
        m = s.shape[1]
        corr, sd = np.eye(m), np.full(m, self.sd_floor)
        for i in range(m):
            x = s[used[:, i], i]
            if x.size > 1:
                sd[i] = max(self.sd_floor, float(x.std(ddof=1)))
            for j in range(i + 1, m):
                both = used[:, i] & used[:, j]
                a, b = s[both, i], s[both, j]
                if both.sum() >= 10 and np.ptp(a) > 0 and np.ptp(b) > 0:
                    corr[i, j] = corr[j, i] = float(np.corrcoef(a, b)[0, 1])
        return replace(self, corr=tuple(map(tuple, corr.tolist())), sd=tuple(sd.tolist()))

    def effective_weights(self, w: np.ndarray) -> np.ndarray:
        """Weights of the features with w > 0, scaled to the sum of `w`."""
        if self.corr is None or self.sd is None:
            raise RuntimeError("the decorrelated rule needs a correlation matrix; call fit() first")
        on = np.flatnonzero(w > 0)
        c = np.asarray(self.corr)[np.ix_(on, on)]
        c = (1.0 - self.shrinkage) * c + self.shrinkage * np.eye(len(on))
        if self.mode == "inverse":
            v = np.linalg.solve(c, w[on])
        else:
            _, vectors = np.linalg.eigh(c)
            loading = vectors[:, -1]
            v = loading * (1.0 if loading.sum() >= 0 else -1.0) / np.asarray(self.sd)[on]
        v = np.maximum(v, 0.0)
        out = np.zeros_like(w)
        out[on] = v if v.sum() > 0 else w[on]
        return out * (w.sum() / out.sum())

    def combine(self, s: np.ndarray, used: np.ndarray, w: np.ndarray, coverage: np.ndarray) -> RuleResult:
        w_eff = self.effective_weights(w)
        active = used & (w_eff > 0)
        some = active.any(axis=1)
        index, parts = np.full(len(s), np.nan), np.full(s.shape, np.nan)
        if some.any():
            res = WeightedLinear().combine(s[some], active[some], w_eff, coverage[some])
            index[some], parts[some] = res.index, res.contributions
        return RuleResult(index, parts, weight_share(active, w_eff, coverage))

    def to_params(self) -> dict[str, Any]:
        return {"mode": self.mode, "shrinkage": self.shrinkage, "sd_floor": self.sd_floor,
                "corr": None if self.corr is None else [list(r) for r in self.corr],
                "sd": None if self.sd is None else list(self.sd)}


# --------------------------------------------------------------- naive Bayes
@dataclass(frozen=True)
class NaiveBayes:
    """Posterior probability of "drowsy" under conditional independence.

    Each sub-score is Gaussian with the same deviation in both classes, so
    its log-likelihood ratio is linear: `llr_i = (d_i - a_i) / sd_i^2 *
    (s_i - (d_i + a_i) / 2)`.

    *Prior mode* (default): the class means are the literature anchors, i.e.
    a = 0 and d = 1, and `sd` = 0.5 places each anchor two deviations from the
    other: one feature alone moves the log-odds by at most +-2. *Data mode*:
    means and pooled deviation from labelled samples (`fit`). A fitted
    feature may then point the other way (P1 blinks *less* in the staged
    drowsy scenarios), so data mode does not claim monotonicity.

    `weighted` raises each likelihood to the power w_i / mean(w) (a
    log-linear opinion pool); without it the literature weights only switch
    features on or off.
    """

    prior: float = 0.5
    sd: float = 0.5
    weighted: bool = False
    alert_mean: tuple[float, ...] | None = None
    drowsy_mean: tuple[float, ...] | None = None
    pooled_sd: tuple[float, ...] | None = None
    kind: str = field(default="bayes", init=False)
    gated: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        if not 0 < self.prior < 1 or self.sd <= 0:
            raise ValueError("bayes needs 0 < prior < 1 and sd > 0")

    @property
    def monotone(self) -> bool:  # type: ignore[override]
        return self.alert_mean is None

    def fit(self, s: np.ndarray, used: np.ndarray, drowsy: np.ndarray) -> "NaiveBayes":
        m = s.shape[1]
        a, d, sd = np.zeros(m), np.zeros(m), np.full(m, self.sd)
        for j in range(m):
            x0, x1 = s[used[:, j] & ~drowsy, j], s[used[:, j] & drowsy, j]
            if x0.size < 2 or x1.size < 2:
                continue  # equal means: the feature is uninformative
            a[j], d[j] = x0.mean(), x1.mean()
            pooled = ((x0.size - 1) * x0.var(ddof=1) + (x1.size - 1) * x1.var(ddof=1)) / (x0.size + x1.size - 2)
            sd[j] = max(0.1, math.sqrt(pooled))
        return replace(self, alert_mean=tuple(a.tolist()), drowsy_mean=tuple(d.tolist()),
                       pooled_sd=tuple(sd.tolist()))

    def _llr(self, s: np.ndarray) -> np.ndarray:
        if self.alert_mean is None:
            return (s - 0.5) / self.sd ** 2
        a, d, sd = (np.asarray(v) for v in (self.alert_mean, self.drowsy_mean, self.pooled_sd))
        return (d - a) / sd ** 2 * (s - (d + a) / 2.0)

    def combine(self, s: np.ndarray, used: np.ndarray, w: np.ndarray, coverage: np.ndarray) -> RuleResult:
        power = w / w[w > 0].mean() if self.weighted else (w > 0).astype(float)
        llr = np.where(used, power * self._llr(s), 0.0)
        logit = math.log(self.prior / (1.0 - self.prior)) + llr.sum(axis=1)
        p = 1.0 / (1.0 + np.exp(-np.clip(logit, -700, 700)))
        index = 100.0 * p
        # The evidence each feature adds over the least drowsy value it can take.
        least = np.minimum(self._llr(np.zeros_like(s)), self._llr(np.ones_like(s)))
        parts = proportional(index, np.where(used, power * (self._llr(s) - least), 0.0), used * w)
        certainty = np.abs(2.0 * p - 1.0)
        return RuleResult(index, parts, certainty * weight_share(used, w, coverage), {"logit": logit})

    def to_params(self) -> dict[str, Any]:
        out: dict[str, Any] = {"prior": self.prior, "sd": self.sd, "weighted": self.weighted}
        for name in ("alert_mean", "drowsy_mean", "pooled_sd"):
            value = getattr(self, name)
            out[name] = None if value is None else list(value)
        return out


# ---------------------------------------------------------- Dempster-Shafer
@dataclass(frozen=True)
class Evidential:
    """Dempster's rule on the frame {drowsy, alert}.

    Feature i supports "drowsy" with mass `r_i s_i` and "alert" with
    `r_i (1 - s_i)`; the rest, `1 - r_i`, is ignorance. The reliability is
    `r_i = max_reliability * w_i / max(w) * coverage_i`, so a half-observed
    window argues half as strongly and a missing feature not at all, where
    the other rules renormalise the gap away.

    For two hypotheses the combination has a closed form: with
    `D = prod(1 - r_i (1 - s_i))`, `A = prod(1 - r_i s_i)` and
    `T = prod(1 - r_i)`, the unnormalised masses are D - T, A - T and T and
    the conflict is `K = 1 - (D + A - T)`. The index is the pignistic
    probability `m(drowsy) + m(ignorance) / 2`. No index is given while the
    combined ignorance exceeds `max_ignorance`.
    """

    max_reliability: float = 0.6
    max_ignorance: float = 0.5
    kind: str = field(default="evidential", init=False)
    monotone: bool = field(default=True, init=False)
    gated: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if not 0 < self.max_reliability < 1 or not 0 < self.max_ignorance <= 1:
            raise ValueError("evidential needs 0 < max_reliability < 1 and 0 < max_ignorance <= 1")

    def _masses(self, s: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d = np.prod(1.0 - r * (1.0 - s), axis=1)
        a = np.prod(1.0 - r * s, axis=1)
        t = np.prod(1.0 - r, axis=1)
        norm = d + a - t
        return (d - t) / norm, (a - t) / norm, t / norm, 1.0 - norm

    def combine(self, s: np.ndarray, used: np.ndarray, w: np.ndarray, coverage: np.ndarray) -> RuleResult:
        r = np.where(used, self.max_reliability * w / w.max() * np.clip(coverage, 0.0, 1.0), 0.0)
        drowsy, _alert, ignorance, conflict = self._masses(s, r)
        index = 100.0 * (drowsy + ignorance / 2.0)
        effect = np.zeros_like(s)
        for j in range(s.shape[1]):
            s0 = s.copy()
            s0[:, j] = 0.0
            d0, _, i0, _ = self._masses(s0, r)
            effect[:, j] = index - 100.0 * (d0 + i0 / 2.0)
        parts = proportional(index, effect, used * w)
        index = np.where(ignorance <= self.max_ignorance, index, np.nan)
        return RuleResult(index, parts, 1.0 - ignorance, {"conflict": conflict, "ignorance": ignorance})

    def to_params(self) -> dict[str, Any]:
        return {"max_reliability": self.max_reliability, "max_ignorance": self.max_ignorance}


def parse_p(value: Any) -> float:
    """JSON has no infinity: accept the strings "inf" and "-inf"."""
    if isinstance(value, str):
        if value not in ("inf", "+inf", "-inf"):
            raise ValueError(f"p must be a number, 'inf' or '-inf', got {value!r}")
        return float(value)
    return float(value)


RuleParams = Mapping[str, Any]
