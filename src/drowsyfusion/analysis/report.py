"""Experiment kind `feature_analysis` (PLAN-02): run every analysis from one
config, write CSV tables, figures and a generated `findings.md`.

`findings.md` is written by this code from the computed numbers, so a
number quoted in the thesis chapter can be traced to a config and a table.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from blinkdetect.config import FatigueSettings

from drowsyfusion.analysis import plots
from drowsyfusion.analysis.features import (ALL_FEATURES, Source, as_matrix, availability, correlation,
                                            descriptive, effect_sizes, event_lags, feature_table, lag_summary,
                                            mutual_information)
from drowsyfusion.analysis.review import ReviewItem, review_all
from drowsyfusion.datasets import SCENARIOS, iter_recordings
from drowsyfusion.extract import cache_path, load_cache
from drowsyfusion.truth import load_truth
from drowsyfusion.windows import CORE_FEATURES, EXTENDED_FEATURES, WindowSpec

UNITS = {"blink_duration": "ms", "blink_rate": "1/min", "blink_duration_median": "ms",
         "blink_duration_p90": "ms", "blink_avr": "1/s", "pitch_std": "°", "yaw_std": "°",
         "yawn_rate": "1/min", "long_closure_rate": "1/min", "head_drop_rate": "1/min",
         "long_closure": "Anzahl/120 s", "yawn": "Anzahl/300 s", "head_drop": "Anzahl/300 s"}
SAME_SOURCE = ({"head_drop", "head_drop_rate"}, {"yawn", "yawn_rate"}, {"long_closure", "long_closure_rate"},
               {"blink_duration", "blink_duration_median", "blink_duration_p90"}, {"blink_amplitude", "blink_avr"})
"""Feature groups computed from the same events: their redundancy is by construction."""
LARGE_DELTA = 0.474
"""Romano et al. (2006) threshold for a 'large' Cliff's delta."""


def load_sources(dataset: str) -> list[Source]:
    sources = []
    for rec in iter_recordings(dataset):
        if not cache_path(rec).is_file():
            raise FileNotFoundError(f"no cache for {rec.key}; run `python -m drowsyfusion extract --dataset {dataset}`")
        sources.append(Source(rec.id, rec.scenario, rec.subject, load_cache(rec), load_truth(rec)))
    return sources


def _csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")


def run_feature_analysis(config: dict[str, Any], out: Path, progress=print) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    boot = config.get("bootstrap", {})
    n_boot, n_kendall = int(boot.get("n", 1000)), int(boot.get("n_kendall", boot.get("n", 1000)))
    block_s, seed = float(boot.get("block_s", 60.0)), int(boot.get("seed", 0))
    resample = bool(boot.get("resample_recordings", True))
    step_s = float(config.get("step_s", 1.0))
    block = max(1, int(round(block_s / step_s)))
    reference = tuple(config["reference_scenarios"])
    staged = tuple(config["staged_scenarios"])
    settings = FatigueSettings()
    spec = WindowSpec.baseline(settings)

    sources = load_sources(config.get("dataset", "baseline"))
    progress(f"{len(sources)} recordings loaded")
    table = feature_table(sources, spec, step_s=step_s, extended_window_s=float(config.get("extended_window_s", 60.0)))
    progress(f"feature table: {len(table)} in-segment samples")

    desc_rec = descriptive(table, "recording")
    desc_sc = descriptive(table, "scenario")
    avail = availability(table)
    progress(f"correlations ({n_boot} / {n_kendall} block-bootstrap replicates, block {block} samples)")
    rho = correlation(table, "spearman", n_boot=n_boot, block=block, seed=seed, resample_recordings=resample)
    tau = correlation(table, "kendall", n_boot=n_kendall, block=block, seed=seed + 1, resample_recordings=resample)
    mi_cfg = config.get("mutual_information", {})
    mi = mutual_information(table, n_neighbors=int(mi_cfg.get("n_neighbors", 3)), seed=int(mi_cfg.get("seed", 0)))
    progress("effect sizes")
    eff = effect_sizes(table, reference, staged, n_boot=n_boot, block=block, seed=seed + 2,
                       resample_recordings=resample)
    lags = event_lags(sources, spec, horizon_s=float(config.get("lag_horizon_s", 30.0)), settings=settings)
    lag_sum = lag_summary(lags)
    progress("review of baseline calculations")
    review = review_all(sources, table, rho, reference, spec, settings)

    tables = {"descriptive_by_recording": desc_rec, "descriptive_by_scenario": desc_sc,
              "availability": avail, "corr_spearman": rho, "corr_kendall": tau,
              "mutual_information": mi, "effect_sizes": eff, "event_lags": lags, "event_lag_summary": lag_sum,
              "review": pd.DataFrame([{"id": r.id, "title": r.title, "verdict": r.verdict,
                                       "rule": r.rule, "statement": r.statement} for r in review])}
    for name, df in tables.items():
        _csv(df, out / f"{name}.csv")
    (out / "review.json").write_text(json.dumps([r.to_dict() for r in review], indent=2, ensure_ascii=False,
                                                default=_json_default) + "\n", encoding="utf-8")

    progress("figures")
    scen_order = [s for s in SCENARIOS if (table["scenario"] == s).any()]
    figures = []
    figures += plots.heatmap(as_matrix(rho), out, "corr_spearman", "Spearman-ρ (gepoolt, 1-s-Reihen)", -1, 1,
                             cbar_label="ρ")
    core = list(CORE_FEATURES)
    figures += plots.heatmap(as_matrix(rho).loc[core, core], out, "corr_core", "Spearman-ρ (gepoolt, 1-s-Reihen)", -1, 1, cbar_label="ρ")
    figures += plots.heatmap(as_matrix(tau), out, "corr_kendall", "Kendall-τ (gepoolt, 1-s-Reihen)", -1, 1,
                             cbar_label="τ")
    mi_mat = as_matrix(mi.rename(columns={"mi": "r"}))
    np.fill_diagonal(mi_mat.values, np.nan)
    figures += plots.heatmap(mi_mat, out, "mutual_information", "Transinformation (nats, k-NN)", 0,
                             float(np.nanmax(mi_mat.values)) if np.isfinite(mi_mat.values).any() else 1.0,
                             cmap=plots.SEQUENTIAL, cbar_label="nats")
    av = avail.pivot(index="feature", columns="scenario", values="available_share").reindex(
        index=list(ALL_FEATURES), columns=[*scen_order, "all"])
    figures += plots.heatmap(av, out, "availability", "Verfügbarkeit je Szenario (Anteil der Segmentzeit)",
                             0, 1, cmap=plots.SEQUENTIAL, cbar_label="Anteil")
    figures += plots.heatmap(av.loc[core], out, "availability_core", "Verfügbarkeit je Szenario (Anteil der Segmentzeit)",
                             0, 1, cmap=plots.SEQUENTIAL, cbar_label="Anteil")
    figures += plots.forest(eff, out, "effect_sizes", ALL_FEATURES)
    figures += plots.distributions(table, out, "distributions_core", CORE_FEATURES, scen_order, UNITS)
    figures += plots.distributions(table, out, "distributions_extended", EXTENDED_FEATURES, scen_order, UNITS, ncols=4)

    findings = write_findings(out / "findings.md", config, table, rho, mi, avail, eff, lag_sum, review)
    return {"samples": len(table), "recordings": len(sources), "figures": [p.name for p in figures],
            "tables": [f"{n}.csv" for n in tables], "review": {r.id: r.verdict for r in review},
            "findings": findings}


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def _fmt(x: float, nd: int = 2) -> str:
    return "n/a" if not np.isfinite(x) else f"{x:.{nd}f}"


def write_findings(path: Path, config: dict[str, Any], table: pd.DataFrame, rho: pd.DataFrame,
                   mi: pd.DataFrame, avail: pd.DataFrame, eff: pd.DataFrame, lag_sum: pd.DataFrame,
                   review: list[ReviewItem]) -> int:
    lab = plots.label
    lines = [f"# Findings — {config['name']}", "",
             "Generated by `python -m drowsyfusion run experiments/02_feature_analysis.json`; "
             "do not edit by hand. Every number below is in a CSV next to this file.", "",
             "**Truth used:** staged scenario labels (P1 acted alert or drowsy on cue) and v2 event "
             "annotations. One person, staged cues: effect sizes are *staged* evidence, not drowsiness "
             "validation.", ""]
    counts = table.groupby("scenario", sort=False)["recording"].agg(["nunique", "size"])
    lines += ["## Data", "",
              f"- {table['recording'].nunique()} recordings, {len(table)} in-segment 1 s samples "
              f"(core features at the baseline's windows, extended features over "
              f"{config.get('extended_window_s', 60)} s).",
              "- Per scenario: " + "; ".join(f"{lab(s)} {int(r['nunique'])} rec./{int(r['size'])} s"
                                            for s, r in counts.iterrows()) + ".", ""]
    n = 0

    # Redundancy
    pairs = rho[(rho["a"] != rho["b"]) & rho["r"].notna()].copy()
    pairs["abs"] = pairs["r"].abs()
    strong = pairs[pairs["abs"] >= 0.7].sort_values("abs", ascending=False)
    lines += ["## Redundancy (Spearman ρ, block-bootstrap 95 % CI)", ""]
    for row in strong.itertuples(index=False):
        n += 1
        tag = " *(same events, redundant by construction)*" if any({row.a, row.b} <= g for g in SAME_SOURCE) else ""
        lines.append(f"- F{n}: {lab(row.a)} / {lab(row.b)}: ρ = {_fmt(row.r)} "
                     f"[{_fmt(row.ci_lo)}, {_fmt(row.ci_hi)}], n = {row.n}{tag}.")
    if strong.empty:
        lines.append("- No pair with |ρ| ≥ 0.7.")
    core_pairs = pairs[pairs["a"].isin(CORE_FEATURES) & pairs["b"].isin(CORE_FEATURES)].sort_values("abs", ascending=False)
    n += 1
    lines.append(f"- F{n}: among the six core features the strongest pair is "
                 + ", ".join(f"{lab(r.a)}/{lab(r.b)} ρ = {_fmt(r.r)} [{_fmt(r.ci_lo)}, {_fmt(r.ci_hi)}]"
                             for r in core_pairs.head(3).itertuples(index=False)) + ".")
    top_mi = mi.dropna().sort_values("mi", ascending=False).head(3)
    n += 1
    lines.append(f"- F{n}: highest mutual information: "
                 + ", ".join(f"{lab(r.a)}/{lab(r.b)} {_fmt(r.mi)} nats" for r in top_mi.itertuples(index=False)) + ".")
    lines.append("")

    # Availability
    overall = avail[avail["scenario"] == "all"].set_index("feature")["available_share"]
    lines += ["## Availability (share of in-segment time)", ""]
    n += 1
    lines.append(f"- F{n}: core features overall: " + ", ".join(
        f"{lab(f)} {overall[f] * 100:.0f} %" for f in CORE_FEATURES) + ".")
    low = avail[(avail["scenario"] != "all") & (avail["feature"].isin(CORE_FEATURES))].sort_values("available_share").head(3)
    n += 1
    lines.append(f"- F{n}: lowest core availability: " + ", ".join(
        f"{lab(r.feature)} in {lab(r.scenario)} {r.available_share * 100:.0f} %" for r in low.itertuples(index=False)) + ".")
    lines.append("")

    # Discriminability
    lines += [f"## Discriminability vs. {', '.join(lab(s) for s in config['reference_scenarios'])} "
              f"(Cliff's δ, 95 % CI; large = |δ| ≥ {LARGE_DELTA})", ""]
    for scenario, part in eff.groupby("scenario", sort=False):
        part = part.dropna(subset=["cliffs_delta"])
        sig = part[(part["cliffs_lo"] > 0) | (part["cliffs_hi"] < 0)]
        large = sig[sig["cliffs_delta"].abs() >= LARGE_DELTA].sort_values("cliffs_delta", key=np.abs, ascending=False)
        n += 1
        best = large.head(4) if not large.empty else sig.sort_values("cliffs_delta", key=np.abs, ascending=False).head(2)
        desc = ", ".join(f"{lab(r.feature)} δ = {_fmt(r.cliffs_delta)} [{_fmt(r.cliffs_lo)}, {_fmt(r.cliffs_hi)}]"
                         for r in best.itertuples(index=False)) or "none"
        lines.append(f"- F{n}: {lab(scenario)}: {len(large)} features with a large effect whose CI excludes 0; "
                     f"strongest: {desc}.")
    lines.append("")

    # Latency
    lines += ["## Latency to a staged event (first frame above the normal anchor after the annotated start)", ""]
    for kind, feats in (("long_closure", ("perclos", "long_closure", "blink_duration")),
                        ("yawn", ("yawn",)), ("head_drop", ("head_drop",))):
        part = lag_sum[(lag_sum["kind"] == kind) & lag_sum["feature"].isin(feats)]
        if part.empty:
            continue
        n += 1
        lines.append(f"- F{n}: {kind.replace('_', ' ')} events ({int(part['events'].iloc[0])}): " + "; ".join(
            f"{lab(r.feature)} median {_fmt(r.lag_median_s)} s (crossed {r.crossed}, already above "
            f"{r.already_above}, not reached {r.not_reached})" for r in part.itertuples(index=False)) + ".")
    lines.append("")

    # Review
    lines += ["## Review of the baseline calculations", ""]
    for item in review:
        lines.append(f"- **{item.id} {item.title}** — verdict `{item.verdict}` ({item.rule}). {item.statement}")
    lines += ["", "## Caveats", "",
              "- One subject (P1), staged behaviour; recordings are 80–141 s, so 300 s windows never fill.",
              "- Samples are pooled across recordings; correlations mix within- and between-recording variation.",
              "- Core features are masked by the baseline's availability rule, so a feature's statistics only "
              "cover the time the baseline would use it.",
              "- `blink_avr` is a proxy (amplitude over half the closure duration), not a measured "
              "amplitude–velocity ratio.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return n
