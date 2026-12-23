"""Thesis figures: serif 10 pt, colour-blind-safe colours, PDF + PNG.

Colours come from one validated palette: a single blue for marks and
sequential scales, blue <-> grey <-> red for diverging (correlation) scales.
Identity is never colour alone: every panel is labelled and values are
written into heatmap cells.
"""
from __future__ import annotations

import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

BLUE, BLUE_DARK, RED, GREY_MID = "#2a78d6", "#184f95", "#e34948", "#f0efec"
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
TEXT_WIDTH_IN = 6.1  # ~15.5 cm, the thesis text width
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", [BLUE_DARK, BLUE, GREY_MID, RED, "#a32625"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_seq", ["#f4f8fd", "#b7d3f6", "#5598e7", "#1c5cab", "#0d366b"])

FEATURE_LABELS = {
    "perclos": "PERCLOS", "long_closure": "Lange Lidschlüsse", "blink_duration": "Blinzeldauer",
    "yawn": "Gähnen", "head_drop": "Kopfnicken", "blink_rate": "Blinzelrate",
    "blink_duration_median": "Blinzeldauer (Median)", "blink_duration_p90": "Blinzeldauer (P90)",
    "blink_amplitude": "Blinzelamplitude", "blink_avr": "AVR (Proxy)", "ear_open_std": "EAR-Streuung (offen)",
    "pitch_std": "Nick-Streuung", "yaw_std": "Gier-Streuung", "yawn_rate": "Gähnrate",
    "long_closure_rate": "Rate lange Lidschlüsse", "head_drop_rate": "Kopfnick-Rate",
}
SCENARIO_LABELS = {
    "control": "Kontrolle", "alert": "Wach (A)", "frequent_blinks": "Häufiges Blinzeln",
    "long_closures": "Lange Lidschlüsse", "slow_blinks": "Langsames Blinzeln", "yawns": "Gähnen",
    "combined": "Kombiniert (E)", "all": "Alle",
}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6, "savefig.dpi": 200,
        "pdf.fonttype": 42, "svg.hashsalt": "drowsyfusion",
    })


class _CommaFormatter(ScalarFormatter):
    """Axis numbers with the German decimal comma, independent of the locale."""

    def __call__(self, x: float, pos: int | None = None) -> str:
        return super().__call__(x, pos).replace(".", ",")


def german_numbers(fig: plt.Figure) -> None:
    """Decimal commas on all axes and in all written values."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(_CommaFormatter())
    for text in fig.findobj(Text):
        text.set_text(re.sub(r"(?<=\d)\.(?=\d)", ",", text.get_text()))


def save(fig: plt.Figure, out: Path, stem: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    german_numbers(fig)
    paths = [out / f"{stem}.pdf", out / f"{stem}.png"]
    fig.savefig(paths[0], bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(paths[1], bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return paths


def label(name: str) -> str:
    return FEATURE_LABELS.get(name, SCENARIO_LABELS.get(name, name))


def heatmap(matrix: pd.DataFrame, out: Path, stem: str, title: str, vmin: float, vmax: float,
            cmap=DIVERGING, fmt: str = "{:.2f}", cbar_label: str = "") -> list[Path]:
    apply_style()
    n_rows, n_cols = matrix.shape
    size = 6 if n_rows > 8 else 8
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, min(0.34 * n_rows + 1.8, 8.0)))
    data = matrix.to_numpy(float)
    masked = np.ma.masked_invalid(data)
    cm = cmap.copy() if hasattr(cmap, "copy") else cmap
    cm.set_bad("#ffffff")
    im = ax.imshow(masked, cmap=cm, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(n_cols), [label(c) for c in matrix.columns], rotation=55, ha="right")
    ax.set_yticks(range(n_rows), [label(r) for r in matrix.index])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    span = vmax - vmin
    for i in range(n_rows):
        for j in range(n_cols):
            v = data[i, j]
            if np.isfinite(v):
                frac = (v - vmin) / span
                dark = frac < 0.2 or frac > 0.8 if cmap is DIVERGING else frac > 0.6
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=size,
                        color="#ffffff" if dark else INK)
            else:
                ax.text(j, i, "–", ha="center", va="center", fontsize=size, color=MUTED)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=7, length=0)
    if cbar_label:
        cbar.set_label(cbar_label, fontsize=8)
    ax.set_title(title, loc="left", color=INK)
    return save(fig, out, stem)


def forest(effects: pd.DataFrame, out: Path, stem: str, features: tuple[str, ...]) -> list[Path]:
    """Cliff's delta with 95 % CI, one panel per staged scenario, shared rows."""
    apply_style()
    scenarios = list(dict.fromkeys(effects["scenario"]))
    fig, axes = plt.subplots(1, len(scenarios), sharey=True,
                             figsize=(TEXT_WIDTH_IN, 0.24 * len(features) + 1.0))
    axes = np.atleast_1d(axes)
    y = np.arange(len(features))[::-1]
    for ax, scenario in zip(axes, scenarios):
        part = effects[effects["scenario"] == scenario].set_index("feature").reindex(list(features))
        d = part["cliffs_delta"].to_numpy(float)
        lo, hi = part["cliffs_lo"].to_numpy(float), part["cliffs_hi"].to_numpy(float)
        ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
        for x in (-0.474, 0.474):  # Romano et al.: |delta| >= 0.474 "large"
            ax.axvline(x, color=GRID, lw=0.8, ls=(0, (2, 2)), zorder=0)
        ok = np.isfinite(d)
        ax.hlines(y[ok], lo[ok], hi[ok], color=BLUE, lw=1.4, zorder=2)
        ax.plot(d[ok], y[ok], "o", ms=4, color=BLUE_DARK, mec="#ffffff", mew=0.6, zorder=3)
        for yy in y[~ok]:
            ax.text(0, yy, "n/a", ha="center", va="center", fontsize=6, color=MUTED)
        ax.set_xlim(-1.05, 1.05)
        ax.set_xticks([-1, 0, 1])
        ax.set_title(textwrap.fill(label(scenario), 12), fontsize=8, color=INK)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(y, [label(f) for f in features])
    fig.supxlabel("Cliff's δ gegenüber wach/Kontrolle (95 %-KI, Block-Bootstrap)", fontsize=8, y=0.0)
    fig.tight_layout(w_pad=0.6)
    return save(fig, out, stem)


def distributions(table: pd.DataFrame, out: Path, stem: str, features: tuple[str, ...],
                  scenarios: list[str], units: dict[str, str] | None = None, ncols: int = 3) -> list[Path]:
    """Per-scenario box plots, one small multiple per feature."""
    apply_style()
    units = units or {}
    nrows = -(-len(features) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(TEXT_WIDTH_IN, 1.9 * nrows), squeeze=False)
    for ax, name in zip(axes.ravel(), features):
        data = [table.loc[table["scenario"] == s, name].dropna().to_numpy() for s in scenarios]
        pos = [i for i, d in enumerate(data) if d.size]
        if pos:
            bp = ax.boxplot([data[i] for i in pos], positions=pos, widths=0.6, showfliers=False,
                            patch_artist=True, medianprops={"color": INK, "lw": 1.2},
                            whiskerprops={"color": MUTED, "lw": 0.8}, capprops={"color": MUTED, "lw": 0.8})
            for patch in bp["boxes"]:
                patch.set(facecolor="#b7d3f6", edgecolor=BLUE, lw=0.8)
        ax.set_xticks(range(len(scenarios)), [label(s) for s in scenarios], rotation=60, ha="right", fontsize=6.5)
        ax.set_xlim(-0.6, len(scenarios) - 0.4)
        ax.set_title(label(name) + (f" [{units[name]}]" if name in units else ""), fontsize=8, loc="left", color=INK)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    for ax in axes.ravel()[len(features):]:
        ax.set_visible(False)
    fig.tight_layout(h_pad=0.8, w_pad=0.8)
    return save(fig, out, stem)
