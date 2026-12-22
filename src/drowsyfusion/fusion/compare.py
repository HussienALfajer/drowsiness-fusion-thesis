"""`python -m drowsyfusion fuse`: several fusers on one recording.

Fitted fusers are estimated on the other recordings of the dataset, never on
the one that is shown.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from drowsyfusion.analysis import plots
from drowsyfusion.datasets import Recording, iter_recordings
from drowsyfusion.evaluation.metrics import ALERT_SCENARIOS
from drowsyfusion.extract import cache_path, load_cache
from drowsyfusion.fusion.base import GREEN, RED, YELLOW, Fuser, FusionSeries, batch_from_cache
from drowsyfusion.fusion.registry import Reference, build_fuser, fit_fuser, info, needs_fit
from drowsyfusion.truth import load_truth
from drowsyfusion.windows import WindowSpec


def load_references(dataset: str, spec: WindowSpec | None = None, step_s: float = 1.0) -> list[Reference]:
    return [Reference(r.id, batch_from_cache(load_cache(r), spec, step_s), r.scenario in ALERT_SCENARIOS,
                      r.scenario not in ALERT_SCENARIOS)
            for r in iter_recordings(dataset) if cache_path(r).is_file()]


def fuse_recording(recording: Recording, configs: Sequence[Mapping[str, Any]], spec: WindowSpec | None = None,
                   step_s: float | None = None) -> dict[str, tuple[Fuser, FusionSeries]]:
    batch = batch_from_cache(load_cache(recording), spec, step_s)
    references: list[Reference] | None = None
    out = {}
    for config in configs:
        fuser = build_fuser(config)
        if needs_fit(fuser):
            references = references or load_references(recording.dataset, spec)
            fuser = fit_fuser(fuser, references, exclude=recording.id)
        out[fuser.name] = (fuser, fuser.run(batch))
    return out


def summary(results: Mapping[str, tuple[Fuser, FusionSeries]]) -> pd.DataFrame:
    rows = []
    for name, (_, series) in results.items():
        known = np.isfinite(series.index)
        x = series.index[known]
        levels = series.level[known]
        rows.append({"fuser": name, "scored": known.mean(),
                     "median": np.median(x) if x.size else np.nan, "p90": np.percentile(x, 90) if x.size else np.nan,
                     "max": x.max() if x.size else np.nan, "green": (levels == GREEN).mean() if x.size else np.nan,
                     "yellow": (levels == YELLOW).mean() if x.size else np.nan,
                     "red": (levels == RED).mean() if x.size else np.nan})
    return pd.DataFrame(rows)


TRUTH_COLOURS = {"long_closure": "#898781", "yawn": "#c3c1b8", "head_drop": "#52514e"}
TRUTH_LABELS = {"long_closure": "Langer Lidschluss", "yawn": "Gähnen", "head_drop": "Kopfnicken"}


def plot_comparison(recording: Recording, results: Mapping[str, tuple[Fuser, FusionSeries]], out: Path) -> list[Path]:
    """One small panel per approach on a common axis, annotated events below."""
    import matplotlib.pyplot as plt

    plots.apply_style()
    truth = load_truth(recording)
    n = len(results)
    fig, axes = plt.subplots(n + 1, 1, sharex=True, figsize=(plots.TEXT_WIDTH_IN, 0.85 * n + 0.9),
                             gridspec_kw={"height_ratios": [1] * n + [0.45]})
    for ax, (name, (fuser, series)) in zip(axes, results.items()):
        for y in (fuser.levels.yellow_from, fuser.levels.red_from):
            ax.axhline(y, color=plots.GRID, lw=0.8, ls=(0, (3, 2)), zorder=0)
        ax.plot(series.t, series.index, color=plots.BLUE, lw=1.3)
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 50, 100])
        kind = getattr(fuser.rule, "kind", name)
        ax.set_title(info(kind).label_de if name == kind else name, loc="left", fontsize=8, pad=2)
    ax = axes[-1]
    kinds = ("long_closure", "yawn", "head_drop")
    for row, kind in enumerate(kinds):
        for a, b in (truth.events(kind) or ()) if truth else ():
            ax.barh(len(kinds) - 1 - row, max(b - a, 0.3), left=a, height=0.7, color=TRUTH_COLOURS[kind])
    ax.set_yticks(range(len(kinds)), [TRUTH_LABELS[k] for k in reversed(kinds)], fontsize=6.5)
    ax.set_ylim(-0.6, len(kinds) - 0.4)
    ax.set_xlabel("Zeit in s")
    fig.supylabel("Müdigkeitsindex", fontsize=9)
    fig.tight_layout(h_pad=0.35)
    return plots.save(fig, out, f"fusers_{recording.id}")
