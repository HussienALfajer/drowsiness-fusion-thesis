"""Normalisation: raw feature values to sub-scores in [0, 1].

- `anchors`: the baseline's linear ramp between a normal and a severe value
  from the literature. The same for everybody.
- `zscore`: distance from the person's own alert behaviour in standard
  deviations. Needs a reference sample recorded while alert.
- `percentile`: rank within the person's own alert sample; robust to skewed
  features such as event counts.

The two personal normalisers are *fitted*. In every experiment the reference
sample excludes the recording that is scored (leave-one-recording-out).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping

import numpy as np

from drowsyfusion.fusion.base import literature_anchors


@dataclass(frozen=True)
class AnchorNormaliser:
    anchors: Mapping[str, tuple[float, float]] = field(default_factory=literature_anchors)
    kind: str = field(default="anchors", init=False)

    def __post_init__(self) -> None:
        for name, (normal, severe) in self.anchors.items():
            if severe <= normal:
                raise ValueError(f"{name}: the severe anchor must exceed the normal anchor")

    def sub_scores(self, values: np.ndarray, features: tuple[str, ...]) -> np.ndarray:
        lo = np.array([self.anchors[n][0] for n in features])
        hi = np.array([self.anchors[n][1] for n in features])
        return np.clip((values - lo) / (hi - lo), 0.0, 1.0)

    def to_params(self) -> dict[str, Any]:
        return {"kind": self.kind, "anchors": {k: list(v) for k, v in self.anchors.items()}}


@dataclass(frozen=True)
class ZScoreNormaliser:
    """`clip((z - z_normal) / (z_severe - z_normal), 0, 1)` with z against the
    person's alert mean and standard deviation.

    A feature that never varied while alert (no yawn, no head drop) has no
    usable deviation. The deviation is therefore floored at `sd_floor` times
    the distance between the literature anchors."""

    mean: Mapping[str, float] | None = None
    sd: Mapping[str, float] | None = None
    z_normal: float = 1.0
    z_severe: float = 3.0
    sd_floor: float = 0.1
    kind: str = field(default="zscore", init=False)

    def __post_init__(self) -> None:
        if self.z_severe <= self.z_normal or self.sd_floor <= 0:
            raise ValueError("zscore needs z_severe > z_normal and sd_floor > 0")

    def fit(self, reference: np.ndarray, features: tuple[str, ...]) -> "ZScoreNormaliser":
        anchors = literature_anchors()
        mean, sd = {}, {}
        for j, name in enumerate(features):
            x = reference[:, j]
            x = x[np.isfinite(x)]
            normal, severe = anchors[name]
            mean[name] = float(x.mean()) if x.size else normal
            spread = float(x.std(ddof=1)) if x.size > 1 else 0.0
            sd[name] = max(spread, self.sd_floor * (severe - normal))
        return replace(self, mean=mean, sd=sd)

    def sub_scores(self, values: np.ndarray, features: tuple[str, ...]) -> np.ndarray:
        if self.mean is None or self.sd is None:
            raise RuntimeError("the z-score normaliser needs an alert reference; call fit() first")
        mu = np.array([self.mean[n] for n in features])
        sd = np.array([self.sd[n] for n in features])
        z = (values - mu) / sd
        return np.clip((z - self.z_normal) / (self.z_severe - self.z_normal), 0.0, 1.0)

    def to_params(self) -> dict[str, Any]:
        return {"kind": self.kind, "z_normal": self.z_normal, "z_severe": self.z_severe,
                "sd_floor": self.sd_floor, "mean": None if self.mean is None else dict(self.mean),
                "sd": None if self.sd is None else dict(self.sd)}


@dataclass(frozen=True)
class PercentileNormaliser:
    """Mid-rank of the value within the alert sample, scaled from `p_normal`
    (sub-score 0) to `p_severe` (sub-score 1)."""

    reference: Mapping[str, tuple[float, ...]] | None = None
    p_normal: float = 0.5
    p_severe: float = 1.0
    kind: str = field(default="percentile", init=False)

    def __post_init__(self) -> None:
        if not 0 <= self.p_normal < self.p_severe <= 1:
            raise ValueError("percentile needs 0 <= p_normal < p_severe <= 1")

    def fit(self, reference: np.ndarray, features: tuple[str, ...]) -> "PercentileNormaliser":
        ref = {}
        for j, name in enumerate(features):
            x = np.sort(reference[:, j][np.isfinite(reference[:, j])])
            ref[name] = tuple(x.tolist()) or (literature_anchors()[name][0],)
        return replace(self, reference=ref)

    def sub_scores(self, values: np.ndarray, features: tuple[str, ...]) -> np.ndarray:
        if self.reference is None:
            raise RuntimeError("the percentile normaliser needs an alert reference; call fit() first")
        out = np.full(values.shape, np.nan)
        for j, name in enumerate(features):
            ref = np.asarray(self.reference[name], float)
            x = values[:, j]
            ok = np.isfinite(x)
            rank = (np.searchsorted(ref, x[ok], "left") + np.searchsorted(ref, x[ok], "right")) / (2.0 * ref.size)
            out[ok, j] = np.clip((rank - self.p_normal) / (self.p_severe - self.p_normal), 0.0, 1.0)
        return out

    def to_params(self) -> dict[str, Any]:
        return {"kind": self.kind, "p_normal": self.p_normal, "p_severe": self.p_severe,
                "reference": None if self.reference is None else {k: list(v) for k, v in self.reference.items()}}


NORMALISERS = {"anchors": AnchorNormaliser, "zscore": ZScoreNormaliser, "percentile": PercentileNormaliser}
AnyNormaliser = AnchorNormaliser | ZScoreNormaliser | PercentileNormaliser


def build_normaliser(config: Mapping[str, Any] | None) -> AnyNormaliser:
    params = dict(config or {})
    kind = params.pop("kind", "anchors")
    if kind not in NORMALISERS:
        raise ValueError(f"unknown normaliser {kind!r}; known: {sorted(NORMALISERS)}")
    if kind == "anchors" and "anchors" in params:
        params["anchors"] = literature_anchors() | {k: (float(a), float(b)) for k, (a, b) in params["anchors"].items()}
    try:
        return NORMALISERS[kind](**params)
    except TypeError as e:
        raise ValueError(f"normaliser {kind!r}: {e}") from None
