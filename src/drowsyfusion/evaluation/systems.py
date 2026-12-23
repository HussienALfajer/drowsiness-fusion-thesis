"""The systems that are compared: every fusion rule with its default
parameters and with parameters selected without the scored recording.

Selection is nested leave-one-recording-out. For the held-out recording r,
each candidate is scored on the other recordings; the fitted parts of a
candidate that scores r' are estimated without r *and* without r'. The best
candidate is then fitted without r and scores r. Nothing about r, not even
its alert statistics, reaches its own score.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from drowsyfusion.evaluation.metrics import ALERT_SCENARIOS, auc, ordering_tau
from drowsyfusion.experiments.design import parse_subset, subset_name, subset_weights
from drowsyfusion.fusion.base import FeatureBatch, Fuser
from drowsyfusion.fusion.registry import Reference, build_fuser, fit_fuser, needs_fit


@dataclass(frozen=True)
class System:
    """A named system: which configuration scores which recording."""

    name: str
    rule: str
    tuned: bool
    configs: Mapping[str, Mapping[str, Any]]

    def fuser(self, recording: str, references: Sequence[Reference]) -> Fuser:
        fuser = build_fuser(self.configs[recording])
        return fit_fuser(fuser, references, exclude=recording) if needs_fit(fuser) else fuser


def candidates(rule: str, spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The grid of one rule: its parameter values x normalisers x feature
    sets, in a fixed order. The first one is the default configuration."""
    params = spec["params"].get(rule) or [{}]
    out = []
    for p, kind, subset in product(params, spec["normalisers"], spec["feature_sets"]):
        out.append({"type": rule, "name": rule, "params": p, "normaliser": {"kind": kind}, "weights": subset_weights(parse_subset(subset))})
    return out


def describe(config: Mapping[str, Any]) -> str:
    """Short text of a candidate, e.g. `p=4, zscore, LDGK`."""
    parts = [f"{k}={v}" for k, v in config.get("params", {}).items()]
    active = [f for f, w in config["weights"].items() if w > 0]
    return ", ".join([*parts, config["normaliser"]["kind"], subset_name(active)])


def _median(fuser: Fuser, batch: FeatureBatch) -> float:
    x = fuser.run(batch).index
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else np.nan


_refs: list[Reference] = []


def _init(refs: list[Reference]) -> None:
    global _refs
    _refs = refs


def inner_medians(config: Mapping[str, Any], refs: list[Reference] | None = None) -> np.ndarray:
    """M[r, s]: median index of recording s when r is held out (NaN on the
    diagonal)."""
    refs = refs or _refs
    n = len(refs)
    fuser = build_fuser(config)
    out = np.full((n, n), np.nan)
    if not needs_fit(fuser):
        out[:] = [_median(fuser, r.batch) for r in refs]
        np.fill_diagonal(out, np.nan)
        return out
    for i in range(n):
        for j in range(i + 1, n):
            fitted = fit_fuser(fuser, refs, exclude=(refs[i].recording, refs[j].recording))
            out[i, j] = _median(fitted, refs[j].batch)
            out[j, i] = _median(fitted, refs[i].batch)
    return out


def criterion(median: np.ndarray, scenario: np.ndarray, scored_target: int) -> tuple[float, float, float, float]:
    """The ranking criterion fixed in PLAN-04: AUC, then ordering, then
    contrast. A candidate that leaves more recordings unscored than the
    default configuration comes last."""
    alert = np.isin(scenario, ALERT_SCENARIOS)
    ok = np.isfinite(median)
    if not (ok & alert).any() or not (ok & ~alert).any():
        return (0.0, 0.0, -1.0, 0.0)
    return (float(ok.sum() >= scored_target), auc(median[~alert], median[alert]),
            float(np.nan_to_num(ordering_tau(median, scenario), nan=-1.0)),
            float(np.mean(median[ok & ~alert]) - np.mean(median[ok & alert])))


def select(rule: str, spec: Mapping[str, Any], refs: list[Reference], scenario: np.ndarray,
           pool: ProcessPoolExecutor | None = None) -> tuple[System, System, dict[str, Any]]:
    """(default system, tuned system, configuration chosen on all data)."""
    grid = candidates(rule, spec)
    medians = list(pool.map(inner_medians, grid, chunksize=1)) if pool else [inner_medians(c, refs) for c in grid]
    ids = [r.recording for r in refs]
    chosen = {}
    for i, rec in enumerate(ids):
        others = np.arange(len(ids)) != i
        target = int(np.isfinite(medians[0][i, others]).sum())
        scores = [criterion(m[i, others], scenario[others], target) for m in medians]
        chosen[rec] = grid[max(range(len(grid)), key=lambda c: (*scores[c], -c))]
    # For use outside the evaluation: every recording scored once, by a
    # candidate fitted without it.
    full = []
    for c, m in zip(grid, medians):
        fuser = build_fuser(c)
        if needs_fit(fuser):
            m = np.array([_median(fit_fuser(fuser, refs, exclude=r.recording), r.batch) for r in refs])
        else:
            m = np.array([m[(i + 1) % len(ids), i] for i in range(len(ids))])
        full.append(m)
    target = int(np.isfinite(full[0]).sum())
    best = max(range(len(grid)), key=lambda c: (*criterion(full[c], scenario, target), -c))
    default = System(rule, rule, False, {r: grid[0] for r in ids})
    return default, System(f"{rule}_tuned", rule, True, chosen), grid[best]


def save_systems(systems: Sequence[System], final: Mapping[str, Any], path: Path) -> None:
    path.write_text(json.dumps({
        "systems": [{"name": s.name, "rule": s.rule, "tuned": s.tuned, "configs": s.configs} for s in systems],
        "chosen_on_all": final}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_systems(path: Path) -> list[System]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [System(s["name"], s["rule"], s["tuned"], s["configs"]) for s in data["systems"]]
