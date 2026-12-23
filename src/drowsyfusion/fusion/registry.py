"""Fusers from JSON, their parameter catalogue, and fitting without leakage.

A fuser config looks like this (everything except `type` is optional):

    {"type": "power", "name": "power_2", "params": {"p": 2},
     "weights": {"perclos": 30, ...}, "normaliser": {"kind": "anchors"},
     "smoothing": {"kind": "ema", "seconds": 5},
     "gates": {"min_coverage": 0.5}, "levels": {"yellow_from": 31}}
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Collection, Mapping, Sequence

import numpy as np

from drowsyfusion.fusion.base import FeatureBatch, Fuser, Gates, LevelMap, Smoothing, literature_weights
from drowsyfusion.fusion.fuzzy import Mamdani
from drowsyfusion.fusion.normalise import PercentileNormaliser, ZScoreNormaliser, build_normaliser
from drowsyfusion.fusion.rules import Decorrelated, Evidential, NaiveBayes, PowerMean, WeightedLinear, parse_p
from drowsyfusion.fusion.supervised import SupervisedFuser
from drowsyfusion.windows import CORE_FEATURES

RULES = {"linear": WeightedLinear, "power": PowerMean, "decorrelated": Decorrelated, "fuzzy": Mamdani,
         "bayes": NaiveBayes, "evidential": Evidential}
SUPERVISED = ("logistic", "tree")
FITTED_PARAMS = {"corr", "sd", "alert_mean", "drowsy_mean", "pooled_sd"}
"""Rule parameters produced by `fit`, never written by hand."""


@dataclass(frozen=True)
class FuserInfo:
    """What the UI and the thesis need to know about an approach."""

    type: str
    label_de: str
    label_en: str
    summary_de: str
    summary_en: str
    params: tuple[dict[str, Any], ...] = ()
    needs_reference: bool = False
    needs_labels: bool = False


def _p(name: str, default: Any, lo: float, hi: float, step: float, de: str, en: str) -> dict[str, Any]:
    return {"name": name, "type": "number", "default": default, "min": lo, "max": hi, "step": step,
            "label_de": de, "label_en": en}


CATALOGUE: tuple[FuserInfo, ...] = (
    FuserInfo("linear", "Gewichtetes Mittel", "Weighted mean",
              "Lineares Mittel der Teilwerte, das Verfahren des Ausgangssystems.",
              "Linear mean of the sub-scores, the rule of the baseline."),
    FuserInfo("power", "Potenzmittel", "Power mean",
              "Ein Parameter p steuert, wie stark einzelne hohe Merkmale durchschlagen.",
              "One parameter p controls how far a single high feature carries through.",
              (_p("p", 2.0, -5.0, 10.0, 0.5, "Exponent p", "Exponent p"),)),
    FuserInfo("decorrelated", "Redundanzbereinigt", "Decorrelated",
              "Lineares Mittel mit Gewichten, die gemeinsame Information nur einmal zählen.",
              "Linear mean whose weights count shared information only once.",
              ({"name": "mode", "type": "choice", "default": "inverse", "choices": ["inverse", "pca"],
                "label_de": "Verfahren", "label_en": "Method"},
               _p("shrinkage", 0.1, 0.05, 1.0, 0.05, "Schrumpfung", "Shrinkage")), needs_reference=True),
    FuserInfo("fuzzy", "Fuzzy (Mamdani)", "Fuzzy (Mamdani)",
              "Regelbasis mit den Mengen niedrig, mittel und hoch, Schwerpunkt-Defuzzifizierung.",
              "Rule base on the sets low, medium and high with centroid defuzzification.",
              (_p("low_until", 0.2, 0.0, 0.45, 0.05, "Breite der Randmengen", "Width of the outer sets"),)),
    FuserInfo("bayes", "Naiver Bayes", "Naive Bayes",
              "A-posteriori-Wahrscheinlichkeit für „müde“ bei unabhängigen Merkmalen.",
              "Posterior probability of “drowsy” assuming independent features.",
              (_p("prior", 0.5, 0.05, 0.95, 0.05, "A-priori-Wahrscheinlichkeit", "Prior probability"),
               _p("sd", 0.5, 0.25, 1.5, 0.05, "Streuung der Klassen", "Class deviation"),
               {"name": "weighted", "type": "boolean", "default": False,
                "label_de": "Literaturgewichte anwenden", "label_en": "Apply literature weights"})),
    FuserInfo("evidential", "Dempster-Shafer", "Dempster-Shafer",
              "Fehlende Merkmale zählen als Unwissen, der Konflikt K wird ausgewiesen.",
              "Missing features count as ignorance; the conflict K is reported.",
              (_p("max_reliability", 0.6, 0.1, 0.95, 0.05, "Höchste Zuverlässigkeit", "Maximum reliability"),
               _p("max_ignorance", 0.5, 0.1, 1.0, 0.05, "Zulässiges Unwissen", "Accepted ignorance"))),
    FuserInfo("logistic", "Logistische Regression", "Logistic regression",
              "Überwacht gelernt; braucht Müdigkeitslabels.", "Supervised; needs drowsiness labels.",
              (_p("C", 1.0, 0.01, 100.0, 0.01, "Regularisierung C", "Regularisation C"),), needs_labels=True),
    FuserInfo("tree", "Baum-Ensemble", "Tree ensemble",
              "Überwacht gelernt (Gradient Boosting); braucht Müdigkeitslabels.",
              "Supervised (gradient boosting); needs drowsiness labels.",
              (_p("max_depth", 3, 1, 8, 1, "Baumtiefe", "Tree depth"),), needs_labels=True),
)
UNSUPERVISED = tuple(info.type for info in CATALOGUE if not info.needs_labels)


def info(kind: str) -> FuserInfo:
    for item in CATALOGUE:
        if item.type == kind:
            return item
    raise ValueError(f"unknown fuser type {kind!r}; known: {[i.type for i in CATALOGUE]}")


def _stage(cls: type, params: Mapping[str, Any] | None, what: str) -> Any:
    try:
        return cls(**dict(params or {}))
    except TypeError as e:
        raise ValueError(f"{what}: {e}") from None


def build_fuser(config: Mapping[str, Any]) -> Fuser:
    """A fuser from its JSON config. Unknown keys are errors, not ignored."""
    config = dict(config)
    if "type" not in config:
        raise ValueError("a fuser config needs a 'type'")
    kind = config.pop("type")
    info(kind)
    name = str(config.pop("name", kind))
    params = dict(config.pop("params", None) or {})
    stages: dict[str, Any] = {
        "gates": _stage(Gates, config.pop("gates", None), "gates"),
        "smoothing": _stage(Smoothing, config.pop("smoothing", None), "smoothing"),
        "levels": _stage(LevelMap, config.pop("levels", None), "levels"),
        "weights": config.pop("weights", None) or literature_weights(),
        "normaliser": build_normaliser(config.pop("normaliser", None)),
    }
    if config:
        raise ValueError(f"unknown keys in fuser config: {sorted(config)}")
    if kind in SUPERVISED:
        return SupervisedFuser(name, kind, params, **stages)
    if kind == "power" and "p" in params:
        params["p"] = parse_p(params["p"])
    known = set(inspect.signature(RULES[kind]).parameters)
    unknown = set(params) - known
    if unknown:
        raise ValueError(f"unknown parameters for {kind}: {sorted(unknown)}; known: {sorted(known - FITTED_PARAMS)}")
    for key in FITTED_PARAMS & set(params):
        value = params[key]
        if isinstance(value, list):
            params[key] = tuple(tuple(v) if isinstance(v, list) else v for v in value)
    return Fuser(name, RULES[kind](**params), **stages)


def to_config(fuser: Fuser) -> dict[str, Any]:
    """The JSON config that rebuilds this fuser, fitted parameters included."""
    return {"type": fuser.rule.kind, "name": fuser.name, "params": fuser.rule.to_params(), "weights": fuser.weights,
            "normaliser": fuser.normaliser.to_params(), "smoothing": vars(fuser.smoothing).copy(),
            "gates": vars(fuser.gates).copy(), "levels": vars(fuser.levels).copy()}


# ------------------------------------------------------------------- fitting
@dataclass(frozen=True)
class Reference:
    """One recording that may be used for fitting."""

    recording: str
    batch: FeatureBatch
    alert: bool
    """Recorded while alert (alert or control): the personal reference."""
    drowsy: bool | None = None
    """Label for the data mode of `bayes`; None = not used there."""


def needs_fit(fuser: Fuser) -> bool:
    n, r = fuser.normaliser, fuser.rule
    return (isinstance(n, ZScoreNormaliser) and n.mean is None) or \
        (isinstance(n, PercentileNormaliser) and n.reference is None) or \
        (isinstance(r, Decorrelated) and r.corr is None)


def _usable(batch: FeatureBatch, min_coverage: float) -> np.ndarray:
    keep = batch.in_segment[:, None] & (batch.coverage >= min_coverage)
    return np.where(keep, batch.values, np.nan)


def fit_fuser(fuser: Fuser, references: Sequence[Reference], exclude: str | Collection[str] | None = None,
              bayes_from_data: bool = False) -> Fuser:
    """Estimate everything that comes from data, never from the recording or
    recordings in `exclude`.

    Personal normalisers use the alert recordings only; the correlation
    matrix uses all of them.
    """
    left_out = {exclude} if isinstance(exclude, str) else set(exclude or ())
    refs = [r for r in references if r.recording not in left_out]
    if not refs:
        raise ValueError("no reference recordings left to fit on")
    share = fuser.gates.min_coverage
    normaliser, rule = fuser.normaliser, fuser.rule
    if isinstance(normaliser, (ZScoreNormaliser, PercentileNormaliser)):
        alert = [_usable(r.batch, share) for r in refs if r.alert]
        if not alert:
            raise ValueError("a personal normaliser needs at least one other alert recording")
        normaliser = normaliser.fit(np.vstack(alert), fuser.features)
    fitted = fuser.replaced(normaliser=normaliser)
    if isinstance(rule, Decorrelated) or (isinstance(rule, NaiveBayes) and bayes_from_data):
        rows = []
        for r in refs:
            s, used = fitted.sub_scores(r.batch)
            rows.append((s[r.batch.in_segment], used[r.batch.in_segment], r.drowsy))
        if isinstance(rule, Decorrelated):
            rule = rule.fit(np.vstack([s for s, _, _ in rows]), np.vstack([u for _, u, _ in rows]))
        else:
            labelled = [(s, u, np.full(len(s), bool(d))) for s, u, d in rows if d is not None]
            if not labelled:
                raise ValueError("the data mode of bayes needs labelled recordings")
            rule = rule.fit(*(np.concatenate(column) for column in zip(*labelled)))
        fitted = fitted.replaced(rule=rule)
    return fitted


def default_configs() -> list[dict[str, Any]]:
    """The six unsupervised approaches with their default parameters."""
    return [{"type": kind, "name": kind} for kind in UNSUPERVISED]


__all__ = ["CATALOGUE", "CORE_FEATURES", "FuserInfo", "Reference", "RULES", "SUPERVISED", "UNSUPERVISED", "build_fuser",
           "default_configs", "fit_fuser", "info", "needs_fit", "to_config"]
