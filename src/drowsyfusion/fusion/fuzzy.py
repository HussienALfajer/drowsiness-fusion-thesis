"""Mamdani fuzzy inference, written out (no fuzzy-logic dependency).

Every sub-score is described by three overlapping sets low / medium / high
that sum to 1. The rule base has 18 single-feature rules ("PERCLOS is high ->
drowsiness is high") whose strength is scaled by the feature's relative
weight, and four rules for combinations that the literature treats as
stronger evidence than either sign alone. AND is the minimum, implication
clips the output set (minimum), aggregation is the maximum, and the index is
the centroid of the aggregated set.

The centroid of the pure "low" set is not 0 and that of the pure "high" set
not 100, so the raw centroid is stretched linearly to the full range; the
thresholds of the level mapping then mean the same as for the other rules.

Maximum aggregation with a centroid is *not* monotone in general: a medium
rule that fades while the high rule is not yet dominant can pull the centroid
down. The class therefore claims no monotonicity and PLAN-05 measures how
often it is violated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from drowsyfusion.fusion.base import RuleResult, proportional, weight_share
from drowsyfusion.windows import CORE_FEATURES

LOW, MEDIUM, HIGH = range(3)
TERMS = ("low", "medium", "high")

COMBINATIONS: tuple[tuple[tuple[tuple[str, int], ...], int], ...] = (
    ((("perclos", HIGH), ("long_closure", HIGH)), HIGH),
    ((("perclos", MEDIUM), ("blink_duration", HIGH)), HIGH),
    ((("perclos", MEDIUM), ("head_drop", HIGH)), HIGH),
    ((("yawn", HIGH), ("blink_duration", MEDIUM)), MEDIUM),
)
"""(antecedents, consequent) of the combination rules, all at full strength."""


def trapezoid(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Membership rising a..b, 1 on b..c, falling c..d (a == b or c == d make
    a shoulder)."""
    x = np.asarray(x, float)
    up = np.ones_like(x) if a == b else np.clip((x - a) / (b - a), 0.0, 1.0)
    down = np.ones_like(x) if c == d else np.clip((d - x) / (d - c), 0.0, 1.0)
    return np.minimum(up, down)


@dataclass(frozen=True)
class Mamdani:
    low_until: float = 0.2
    """Up to here a sub-score is fully low; symmetric for high."""
    grid: int = 101
    kind: str = field(default="fuzzy", init=False)
    monotone: bool = field(default=False, init=False)
    gated: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        if not 0 <= self.low_until < 0.5 or self.grid < 11:
            raise ValueError("fuzzy needs 0 <= low_until < 0.5 and grid >= 11")

    def memberships(self, x: np.ndarray) -> np.ndarray:
        """(..., 3) membership of x in low / medium / high; sums to 1."""
        q = self.low_until
        return np.stack([trapezoid(x, 0.0, 0.0, q, 0.5), trapezoid(x, q, 0.5, 0.5, 1.0 - q),
                         trapezoid(x, 0.5, 1.0 - q, 1.0, 1.0)], axis=-1)

    def rule_base(self) -> list[str]:
        """The rules in words, for the thesis appendix and the UI."""
        single = [f"IF {f} IS {TERMS[k]} THEN drowsiness IS {TERMS[k]}" for f in CORE_FEATURES for k in range(3)]
        multi = ["IF " + " AND ".join(f"{f} IS {TERMS[k]}" for f, k in ante) + f" THEN drowsiness IS {TERMS[c]}"
                 for ante, c in COMBINATIONS]
        return single + multi

    def _index(self, s: np.ndarray, used: np.ndarray, w: np.ndarray, features: tuple[str, ...]) -> np.ndarray:
        mu = self.memberships(s) * used[..., None]
        strength = mu * (w / w.max())[None, :, None]
        fire = strength.max(axis=1)
        for antecedents, consequent in COMBINATIONS:
            if any(w[features.index(f)] <= 0 for f, _ in antecedents):
                continue
            degree = np.min([mu[:, features.index(f), k] for f, k in antecedents], axis=0)
            fire[:, consequent] = np.maximum(fire[:, consequent], degree)
        y = np.linspace(0.0, 1.0, self.grid)
        sets = self.memberships(y).T                                     # (3, grid)
        aggregated = np.minimum(fire[:, :, None], sets[None]).max(axis=1)  # (n, grid)
        centroid = (aggregated * y).sum(axis=1) / aggregated.sum(axis=1)
        lo, hi = ((sets[k] * y).sum() / sets[k].sum() for k in (LOW, HIGH))
        return 100.0 * np.clip((centroid - lo) / (hi - lo), 0.0, 1.0)

    def combine(self, s: np.ndarray, used: np.ndarray, w: np.ndarray, coverage: np.ndarray) -> RuleResult:
        features = CORE_FEATURES
        index = self._index(s, used, w, features)
        effect = np.zeros_like(s)
        for j in np.flatnonzero(w > 0):
            s0 = s.copy()
            s0[:, j] = 0.0
            effect[:, j] = np.where(used[:, j], index - self._index(s0, used, w, features), 0.0)
        parts = proportional(index, effect, used * w)
        return RuleResult(index, parts, weight_share(used, w, coverage))

    def to_params(self) -> dict[str, Any]:
        return {"low_until": self.low_until, "grid": self.grid}
