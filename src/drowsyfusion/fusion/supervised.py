"""Supervised fusion: logistic regression and a gradient-boosted tree ensemble.

These two need real drowsiness labels. The baseline recordings only carry
*staged* scenario names, so `fit` refuses them; the models are used once a
labelled dataset or KSS self-reports exist (PLAN-08).

Leakage guard: a fitted model remembers the subjects it was trained on.
`for_subject` returns a scorer for one subject and raises `LeakageError` if
that subject was in the training data. Running without naming the subject is
an error, so a leave-one-subject-out mistake cannot pass silently.
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from drowsyfusion.fusion.base import FeatureBatch, FeatureVector, Fuser, FusionOutput, FusionSeries, RuleResult, proportional
from drowsyfusion.fusion.normalise import AnchorNormaliser

REAL_LABELS = ("dataset", "self_report")


class LeakageError(RuntimeError):
    """A supervised model was asked to score a subject it was trained on."""


@dataclass
class _ModelRule:
    """Wraps a fitted scikit-learn classifier; sees raw values, not sub-scores."""

    kind: str
    model: Any = None
    center: np.ndarray | None = None
    scale: np.ndarray | None = None
    params: dict[str, Any] = field(default_factory=dict)
    monotone: bool = False
    gated: bool = True

    def design(self, x: np.ndarray, used: np.ndarray) -> np.ndarray:
        assert self.center is not None and self.scale is not None
        if self.kind == "tree":
            return np.where(used, x, np.nan)  # the trees learn where missing values go
        z = np.where(used, (x - self.center) / self.scale, 0.0)
        return np.hstack([z, (~used).astype(float)])

    def probability(self, x: np.ndarray, used: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return self.model.predict_proba(self.design(x, used))[:, 1]

    def combine(self, s: np.ndarray, used: np.ndarray, w: np.ndarray, coverage: np.ndarray) -> RuleResult:
        assert self.center is not None
        p = self.probability(s, used)
        effect = np.zeros_like(s)
        for j in range(s.shape[1]):  # occlusion: replace one feature by its training mean
            s0 = s.copy()
            s0[:, j] = self.center[j]
            effect[:, j] = np.where(used[:, j], p - self.probability(s0, used), 0.0)
        index = 100.0 * p
        parts = proportional(index, effect, used * w)
        return RuleResult(index, parts, np.abs(2.0 * p - 1.0))

    def to_params(self) -> dict[str, Any]:
        return dict(self.params)


class SupervisedFuser(Fuser):
    """Index = 100 x predicted probability of the drowsy class."""

    def __init__(self, name: str, kind: str, params: dict[str, Any] | None = None, seed: int = 0,
                 **stages: Any) -> None:
        if kind not in ("logistic", "tree"):
            raise ValueError(f"unknown supervised model {kind!r}")
        defaults = {"C": 1.0} if kind == "logistic" else {"max_depth": 3, "max_iter": 150, "learning_rate": 0.05}
        unknown = set(params or {}) - set(defaults)
        if unknown:
            raise ValueError(f"unknown parameters for {kind}: {sorted(unknown)}")
        super().__init__(name, _ModelRule(kind, params=defaults | dict(params or {})),
                         stages.pop("normaliser", None) or AnchorNormaliser(), **stages)
        self.seed = seed
        self.trained_on: frozenset[str] = frozenset()
        self.subject: str | None = None

    @property
    def model_rule(self) -> _ModelRule:
        return self.rule  # type: ignore[return-value]

    def fit(self, x: np.ndarray, used: np.ndarray, drowsy: np.ndarray, subjects: np.ndarray,
            label_kind: str) -> "SupervisedFuser":
        """A fitted copy. Subjects are weighted equally, whatever their number
        of samples."""
        if label_kind not in REAL_LABELS:
            raise ValueError(f"supervised fusion needs real drowsiness labels ({', '.join(REAL_LABELS)}), "
                             f"not {label_kind!r} ones")
        drowsy = np.asarray(drowsy, bool)
        if drowsy.all() or not drowsy.any():
            raise ValueError("training data contain only one class")
        subjects = np.asarray(subjects).astype(str)
        out = copy.copy(self)
        rule = _ModelRule(self.model_rule.kind, params=dict(self.model_rule.params))
        masked = np.where(used, x, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            center, scale = np.nanmean(masked, axis=0), np.nanstd(masked, axis=0)
        rule.center = np.nan_to_num(center)
        rule.scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
        names, counts = np.unique(subjects, return_counts=True)
        weight = (1.0 / counts[np.searchsorted(names, subjects)]) * len(subjects) / len(names)
        if rule.kind == "logistic":
            rule.model = LogisticRegression(C=rule.params["C"], class_weight="balanced", max_iter=2000)
        else:
            rule.model = HistGradientBoostingClassifier(random_state=self.seed, class_weight="balanced",
                                                        early_stopping=False, **rule.params)
        rule.model.fit(rule.design(x, used), drowsy, sample_weight=weight)
        out.rule = rule
        out.trained_on, out.subject = frozenset(names.tolist()), None
        out.reset()
        return out

    def for_subject(self, subject: str) -> "SupervisedFuser":
        if self.model_rule.model is None:
            raise RuntimeError(f"{self.name} has not been fitted; it needs labelled data (PLAN-08)")
        if subject in self.trained_on:
            raise LeakageError(f"{self.name} was trained on subject {subject!r} and must not score it")
        out = copy.copy(self)
        out.subject = subject
        out.reset()
        return out

    def _guard(self) -> None:
        if self.model_rule.model is None:
            raise RuntimeError(f"{self.name} has not been fitted; it needs labelled data (PLAN-08)")
        if self.subject is None:
            raise LeakageError(f"name the subject first: {self.name}.for_subject(...)")

    def sub_scores(self, batch: FeatureBatch) -> tuple[np.ndarray, np.ndarray]:
        """The model reads raw values; only the availability rule is shared."""
        used = np.isfinite(batch.values) & (self.w > 0) & (batch.coverage >= self.gates.min_coverage)
        return np.where(used, np.nan_to_num(batch.values), 0.0), used

    def run(self, batch: FeatureBatch) -> FusionSeries:
        self._guard()
        return super().run(batch)

    def update(self, x: FeatureVector) -> FusionOutput:
        self._guard()
        return super().update(x)
