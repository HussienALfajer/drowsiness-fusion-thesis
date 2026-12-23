"""Which configurations a sweep contains. Pure generators, no scoring."""
from __future__ import annotations

from itertools import combinations, product
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from drowsyfusion.experiments.engine import Run, make_run
from drowsyfusion.fusion.base import literature_weights
from drowsyfusion.windows import CORE_FEATURES

SHORT = {"perclos": "P", "long_closure": "L", "blink_duration": "D", "yawn": "G", "head_drop": "K", "blink_rate": "R"}
"""One letter per feature for subset names: PERCLOS, langer Lidschluss,
Blinzeldauer, Gähnen, Kopfnicken, Blinzelrate."""


# ------------------------------------------------------------------- subsets
def subsets(features: Sequence[str] = CORE_FEATURES) -> list[tuple[str, ...]]:
    """All non-empty subsets, smallest first."""
    return [c for k in range(1, len(features) + 1) for c in combinations(features, k)]


def subset_name(subset: Sequence[str]) -> str:
    return "".join(SHORT[f] for f in CORE_FEATURES if f in subset)


def subset_weights(subset: Sequence[str], weights: Mapping[str, float] | None = None) -> dict[str, float]:
    base = weights or literature_weights()
    return {f: base[f] if f in subset else 0.0 for f in CORE_FEATURES}


def subset_runs(rules: Sequence[str]) -> dict[str, Run]:
    return {f"{rule}/{subset_name(s)}": make_run({"type": rule, "weights": subset_weights(s)})
            for rule in rules for s in subsets()}


def parse_subset(name: str) -> tuple[str, ...]:
    letters = {v: k for k, v in SHORT.items()}
    return tuple(letters[c] for c in name)


# ------------------------------------------------------------------- weights
def dirichlet_weights(n: int, alpha: float, seed: int) -> np.ndarray:
    """n weight vectors that sum to 1, uniform on the simplex for alpha = 1."""
    return np.random.default_rng(seed).dirichlet(np.full(len(CORE_FEATURES), alpha), n)


def one_at_a_time(change: float) -> Iterator[tuple[str, dict[str, float]]]:
    base = literature_weights()
    for f in CORE_FEATURES:
        for sign, tag in ((-1, "minus"), (1, "plus")):
            yield f"oat/{f}/{tag}", base | {f: base[f] * (1 + sign * change)}


def weight_runs(change: float, n: int, alpha: float, seed: int) -> dict[str, Run]:
    runs = {"literature": make_run({"type": "linear"}),
            "equal": make_run({"type": "linear", "weights": dict.fromkeys(CORE_FEATURES, 1.0)}),
            "decorrelated_inverse": make_run({"type": "decorrelated", "params": {"mode": "inverse"}}),
            "decorrelated_equal": make_run({"type": "decorrelated", "params": {"mode": "inverse"},
                                            "weights": dict.fromkeys(CORE_FEATURES, 1.0)}),
            "pca": make_run({"type": "decorrelated", "params": {"mode": "pca"}})}
    runs |= {name: make_run({"type": "linear", "weights": w}) for name, w in one_at_a_time(change)}
    for i, w in enumerate(dirichlet_weights(n, alpha, seed)):
        runs[f"dirichlet/{i:05d}"] = make_run({"type": "linear", "weights": dict(zip(CORE_FEATURES, w.tolist()))})
    return runs


# ------------------------------------------------------------------- windows
def windows_of(perclos: float, blink: float, event: float) -> dict[str, float]:
    return {"perclos_s": perclos, "blink_s": blink, "blink_rate_s": blink, "long_closure_s": event, "yawn_s": event,
            "head_drop_s": event}


def window_runs(config: Mapping[str, Any]) -> dict[str, Run]:
    runs: dict[str, Run] = {"baseline": make_run({"type": "linear"})}
    for scaling in config["anchor_scaling"]:
        for p, b, e in product(config["perclos_s"], config["blink_s"], config["event_s"]):
            runs[f"grid/{scaling}/{p}/{b}/{e}"] = make_run({"type": "linear"}, windows_of(p, b, e), scaling)
        for u in config["uniform_s"]:
            runs[f"uniform/{scaling}/{u}"] = make_run({"type": "linear"}, windows_of(u, u, u), scaling)
    for tau in config["ema_s"]:
        runs[f"ema/{tau}"] = make_run({"type": "linear", "smoothing": {"kind": "ema", "seconds": tau}})
    for width in config["median_s"]:
        runs[f"median/{width}"] = make_run({"type": "linear", "smoothing": {"kind": "median", "seconds": width}})
    for h in config["hysteresis"]:
        runs[f"hysteresis/{h}"] = make_run({"type": "linear", "levels": {"hysteresis": h}})
    for kind in config["normalisers"]:
        runs[f"normaliser/{kind}"] = make_run({"type": "linear", "normaliser": {"kind": kind}})
    return runs


# --------------------------------------------------------------- sensitivity
def sensitivity_run(point: Mapping[str, float], anchor_scaling: str) -> Run:
    """A run from named inputs `w_<feature>`, `<window>_s` and `ema_s`."""
    weights = literature_weights() | {k[2:]: v for k, v in point.items() if k.startswith("w_")}
    windows = {k: v for k, v in point.items() if k.endswith("_s") and k != "ema_s"}
    if "blink_s" in windows:
        windows["blink_rate_s"] = windows["blink_s"]
    fuser: dict[str, Any] = {"type": "linear", "weights": weights}
    if point.get("ema_s"):
        fuser["smoothing"] = {"kind": "ema", "seconds": point["ema_s"]}
    return make_run(fuser, windows, anchor_scaling)
