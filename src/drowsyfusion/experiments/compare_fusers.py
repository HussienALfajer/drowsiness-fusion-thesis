"""PLAN-05, first experiment: all unsupervised approaches on the same
recordings, with default and with selected parameters.

Truth is the staged scenario label of one person. Every fitted or selected
part of a system is chosen without the recording it scores, but all
recordings show the same person: the results generalise to other
recordings of P1, not to other people.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from drowsyfusion.analysis import plots
from drowsyfusion.analysis.stats import bootstrap, cliffs_delta, percentile_ci
from drowsyfusion.datasets import iter_recordings
from drowsyfusion.evaluation import systems as sy
from drowsyfusion.evaluation.inference import FriedmanResult, bootstrap_recordings, friedman, pairwise_wilcoxon
from drowsyfusion.evaluation.metrics import ALERT_SCENARIOS, SUMMARY_METRICS, recording_metrics, summarise
from drowsyfusion.evaluation.response import INJECTIONS, inject, injection_time, latency, monotonicity
from drowsyfusion.experiments.report import FUSER_COLOURS, METRIC_LABELS, _start, write_csv
from drowsyfusion.extract import cache_path, load_cache
from drowsyfusion.fusion.base import batch_from_cache
from drowsyfusion.fusion.registry import Reference, info
from drowsyfusion.numbers import camel
from drowsyfusion.truth import load_truth

EVENT_KINDS = ("long_closure", "yawn", "head_drop")
INJECTION_LABELS = {"long_closure": "Langer Lidschluss", "yawn": "Gähnen", "head_drop": "Kopfnicken",
                    "closed_time": "PERCLOS +5 %", "longer_blinks": "Blinzeln +100 ms"}
MEASURES = ("placement", "level_accuracy", "stability")
"""Per-recording measures for the rank tests; all are better when larger."""
MEASURE_LABELS = {"placement": "Trennung", "level_accuracy": "Stufengenauigkeit", "stability": "Stabilität"}


def references(dataset: str, step_s: float) -> tuple[list[Reference], np.ndarray, dict[str, Any], dict[str, pd.DataFrame]]:
    """(references, scenario per recording, recordings by id, caches by id)."""
    recs = [r for r in iter_recordings(dataset) if cache_path(r).is_file()]
    caches = {r.id: load_cache(r) for r in recs}
    refs = [Reference(r.id, batch_from_cache(caches[r.id], step_s=step_s), r.scenario in ALERT_SCENARIOS,
                      r.scenario not in ALERT_SCENARIOS) for r in recs]
    return refs, np.array([r.scenario for r in recs]), {r.id: r for r in recs}, caches


def label(system: str) -> str:
    rule = system.removesuffix("_tuned")
    return info(rule).label_de + (" (gewählt)" if system.endswith("_tuned") else "")


def workers(tasks: int) -> int:
    return max(1, min(tasks, (os.cpu_count() or 2) // 2))


# --------------------------------------------------- per-recording measures
def placement(median: np.ndarray, alert: np.ndarray) -> np.ndarray:
    """For every recording the share of recordings of the other group that it
    is ordered correctly against (ties 1/2). The mean over the recordings of
    either group is the AUC."""
    out = np.full(median.shape, np.nan)
    for i in np.flatnonzero(np.isfinite(median)):
        other = median[(alert != alert[i]) & np.isfinite(median)]
        if other.size:
            d = (other - median[i]) if alert[i] else (median[i] - other)
            out[i] = float(np.mean((d > 0) + 0.5 * (d == 0)))
    return out


def level_accuracy(share_yellow: np.ndarray, alert: np.ndarray) -> np.ndarray:
    """Share of the scored time on the expected side of the yellow limit."""
    return np.where(alert, 1.0 - share_yellow, share_yellow)


def index_spread(values: np.ndarray) -> float:
    """5th to 95th percentile of all scored samples: the range an approach
    really uses. Changes are divided by it, so that an index that hardly
    moves at all does not count as stable."""
    v = values[np.isfinite(values)]
    return float(np.subtract(*np.percentile(v, [95, 5]))) if v.size else np.nan


# ------------------------------------------------------------------ workers
def _boot_summary(args: tuple[pd.DataFrame, list[str], int, int]) -> pd.DataFrame:
    rows, strata, n, seed = args

    def stat(i: np.ndarray) -> np.ndarray:
        s = summarise(rows.iloc[i])
        return np.array([s[m] for m in SUMMARY_METRICS])
    return pd.DataFrame(bootstrap_recordings(strata, stat, n, seed), columns=list(SUMMARY_METRICS))


def _evaluate(args: tuple) -> dict[str, pd.DataFrame]:
    """Everything about one system that needs its fusers."""
    system, refs, recs, caches, config = args
    rows, samples, events, injected = [], [], [], []
    r_cfg = config["response"]
    for ref in refs:
        rec, cache, batch = recs[ref.recording], caches[ref.recording], ref.batch
        fuser = system.fuser(rec.id, refs)
        series = fuser.run(batch)
        head = {"system": system.name, "recording": rec.id, "scenario": rec.scenario, "subject": rec.subject}
        rows.append(head | recording_metrics(series, batch.in_segment))
        samples.append(pd.DataFrame(head | {"t": batch.t, "index": np.where(batch.in_segment, series.index, np.nan)}))
        truth = load_truth(rec)
        intervals = [(k, a) for k in EVENT_KINDS for a, _ in ((truth.events(k) or ()) if truth else ())]
        if intervals:
            fine = batch_from_cache(cache, step_s=r_cfg["step_s"])
            index = np.where(fine.in_segment, fuser.run(fine).index, np.nan)
            for kind, start in intervals:
                value = latency(fine.t, index, start, r_cfg["rise"], r_cfg["horizon_s"])
                events.append(head | {"event": kind, "start": start, "scored": value is not None,
                                      "latency_s": np.nan if value is None else value})
        at = injection_time(series, batch.in_segment) if ref.alert else None
        if at is not None:
            for kind in INJECTIONS:
                after = fuser.run(batch_from_cache(inject(cache, kind, at), step_s=config["step_s"]))
                since = at if kind in EVENT_KINDS else -np.inf
                injected.append(head | {"injection": kind, "at": at} | monotonicity(series, after, since))
    return {"rows": pd.DataFrame(rows), "samples": pd.concat(samples, ignore_index=True), "events": pd.DataFrame(events),
            "injected": pd.DataFrame(injected)}


# ------------------------------------------------------------------ figures
def cd_panel(ax: plt.Axes, res: FriedmanResult, title: str) -> None:
    """Critical-difference diagram: mean ranks on one axis, bars join
    approaches that do not differ significantly."""
    order = np.argsort(res.mean_ranks, kind="stable")
    k = len(order)
    left = (k + 1) // 2
    ax.set_xlim(0.6, k + 0.4)
    ax.axis("off")
    ax.hlines(0, 1, k, color=plots.INK_2, lw=1)
    for x in range(1, k + 1):
        ax.vlines(x, 0, 0.12, color=plots.INK_2, lw=1)
        ax.text(x, 0.2, str(x), ha="center", va="bottom", fontsize=7, color=plots.INK_2)
    cliques = res.cliques()
    for i, (a, b) in enumerate(cliques):
        ax.hlines(-0.2 - 0.17 * i, res.mean_ranks[order[a]] - 0.04, res.mean_ranks[order[b]] + 0.04, color=plots.INK, lw=2.6)
    base = -0.35 - 0.17 * len(cliques)
    for pos, i in enumerate(order):
        r = res.mean_ranks[i]
        side = pos < left
        y = base - 0.45 * (pos if side else k - 1 - pos)
        end = 0.75 if side else k + 0.25
        name = res.names[i]
        ax.plot([r, r, end], [0, y, y], color=plots.MUTED, lw=0.8)
        ax.plot(r, 0, "o", ms=4.5, color=FUSER_COLOURS[name.removesuffix("_tuned")], mec="#ffffff", mew=0.6, zorder=3)
        text = info(name.removesuffix("_tuned")).label_de + (" *" if name.endswith("_tuned") else "")
        ax.text(end, y + 0.04, text, ha="left" if side else "right", va="bottom", fontsize=6.5, color=plots.INK)
    ax.set_ylim(base - 0.45 * left, 1.35)
    ax.hlines(0.85, 1, 1 + res.critical_difference, color=plots.INK, lw=1.6)
    ax.text(1 + res.critical_difference + 0.12, 0.85, f"KD = {res.critical_difference:.2f}", va="center", fontsize=7)
    p = "p < 0.001" if res.p_value < 0.001 else f"p = {res.p_value:.3f}"
    ax.set_title(f"{title} (n = {res.blocks}, {p})", fontsize=8, loc="left")


def _forest(summary: pd.DataFrame, out: Path) -> None:
    metrics = ("separation_auc", "ordering_tau", "cliffs_delta", "alert_yellow_share")
    names = {**METRIC_LABELS, "cliffs_delta": "Cliffs δ", "ordering_tau": "Kendall-τ", "alert_yellow_share": "Ab Gelb (wach)"}
    order = list(summary["system"])
    y = np.array([len(order) - i + (0.12 if i % 2 else 0.0) for i in range(len(order))], float)
    fig, axes = plt.subplots(1, 4, sharey=True, figsize=(plots.TEXT_WIDTH_IN, 0.25 * len(order) + 0.9))
    for ax, m in zip(axes, metrics):
        for yy, r in zip(y, summary.to_dict("records")):
            colour = FUSER_COLOURS[r["system"].removesuffix("_tuned")]
            ax.hlines(yy, r[f"{m}_lo"], r[f"{m}_hi"], color=colour, lw=1.5)
            tuned = r["system"].endswith("_tuned")
            ax.plot(r[m], yy, "o", ms=5, mfc=colour if tuned else "#ffffff", mec=colour, mew=1.2)
        if m != "alert_yellow_share":
            ax.axvline(0.5 if m == "separation_auc" else 0, color=plots.MUTED, lw=0.8, ls=(0, (3, 2)), zorder=0)
        ax.set_title(names[m], fontsize=7.5, loc="left")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
    axes[0].set_yticks(y, [label(s) for s in order], fontsize=7)
    fig.tight_layout(w_pad=0.5)
    plots.save(fig, out, "comparison_forest")


# ------------------------------------------------------------------- tables
def booktabs(rows: Sequence[Sequence[str]], header: Sequence[str], align: str) -> str:
    """A LaTeX table body; an empty row becomes a rule."""
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" if r else "\\midrule" for r in rows]
    return "\n".join(["% generated, do not edit", *lines, "\\bottomrule", "\\end{tabular}", ""])


def de(v: float, digits: int = 2) -> str:
    """A number for a German table; a dash when it does not exist."""
    if not np.isfinite(v):
        return "--"
    text = f"{v:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return f"${text.replace('.', '{,}')}$"


def table_name(system: str) -> str:
    return info(system.removesuffix("_tuned")).label_de + ("$^{*}$" if system.endswith("_tuned") else "")


# --------------------------------------------------------------- experiment
def run_compare_fusers(config: dict[str, Any], out: Path, progress=print) -> dict[str, Any]:
    numbers = _start(out)
    refs, scenario, recs, caches = references(config["dataset"], config["step_s"])
    alert = np.isin(scenario, ALERT_SCENARIOS)
    b = config["bootstrap"]
    strata = np.where(alert, "alert", "staged").tolist()
    systems: list[sy.System] = []
    final: dict[str, Any] = {}
    with ProcessPoolExecutor(workers(64), initializer=sy._init, initargs=(refs,)) as pool:
        for rule in config["rules"]:
            default, tuned, best = sy.select(rule, config["candidates"], refs, scenario, pool)
            systems += [default, tuned]
            final[rule] = best
            progress(f"selected {rule}: {sy.describe(best)}")
        parts = list(pool.map(_evaluate, [(s, refs, recs, caches, config) for s in systems]))
        rows, samples, events, injected = (pd.concat([p[k] for p in parts], ignore_index=True)
                                           for k in ("rows", "samples", "events", "injected"))
        by_system = {s.name: rows[rows["system"] == s.name].reset_index(drop=True) for s in systems}
        progress("bootstrap")
        boots = dict(zip(by_system, pool.map(_boot_summary, [(r, strata, b["n"], b["seed"]) for r in by_system.values()])))
    sy.save_systems(systems, final, out / "systems.json")
    write_csv(rows, out / "recordings.csv")
    chosen = pd.DataFrame([{"rule": s.rule, "candidate": c, "recordings": n} for s in systems if s.tuned
                           for c, n in _counted(s.configs.values())])
    write_csv(chosen, out / "selection.csv")

    # Configuration-level metrics with intervals.
    names = [s.name for s in systems]
    records: list[dict[str, Any]] = []
    for name in names:
        summary = summarise(by_system[name])
        x = samples[(samples["system"] == name) & samples["index"].notna()]
        groups = [g for _, g in x.groupby("recording", sort=False)]
        v = np.concatenate([g["index"].to_numpy() for g in groups])
        is_alert = np.concatenate([g["scenario"].isin(ALERT_SCENARIOS).to_numpy() for g in groups])
        block = max(1, int(round(b["block_s"] / config["step_s"])))
        reps = bootstrap(lambda i: cliffs_delta(v[i][~is_alert[i]], v[i][is_alert[i]]), [len(g) for g in groups], block, b["n"],
                         b["seed"], ["alert" if g["scenario"].iloc[0] in ALERT_SCENARIOS else "staged" for g in groups])
        record = {"system": name, "recordings": int((by_system[name]["scored_s"] > 0).sum())} | summary
        for m in SUMMARY_METRICS:
            record[f"{m}_lo"], record[f"{m}_hi"] = percentile_ci(boots[name][m].to_numpy())
        record["cliffs_delta"] = cliffs_delta(v[~is_alert], v[is_alert])
        record["cliffs_delta_lo"], record["cliffs_delta_hi"] = percentile_ci(reps)
        record["spread"] = index_spread(v)
        # Same seed, same strata: replicate i draws the same recordings for
        # every system, so the differences are paired.
        delta = (boots[name]["separation_auc"] - boots["linear"]["separation_auc"]).to_numpy()
        record["auc_minus_baseline"] = summary["separation_auc"] - (records[0] if records else record)["separation_auc"]
        record["auc_minus_baseline_lo"], record["auc_minus_baseline_hi"] = percentile_ci(delta)
        inj = injected[injected["system"] == name]
        record["violation_share"] = float(inj["violations"].sum() / max(1, inj["samples"].sum()))
        record["mean_response"] = float(inj["mean_change"].mean())
        ev = events[(events["system"] == name) & events["scored"]]
        hit = ev.loc[np.isfinite(ev["latency_s"]), "latency_s"]
        record["events_scored"], record["response_share"] = len(ev), len(hit) / len(ev) if len(ev) else np.nan
        record["latency_median_s"] = float(hit.median()) if len(hit) else np.nan
        records.append(record)
    summary = pd.DataFrame(records)
    write_csv(summary, out / "comparison.csv")
    write_csv(events.groupby(["system", "event"], sort=False).agg(
        events=("scored", "size"), scored=("scored", "sum"), responded=("latency_s", lambda v: int(np.isfinite(v).sum())),
        latency_median_s=("latency_s", lambda v: float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else np.nan)).reset_index(),
        out / "response.csv")
    write_csv(injected.groupby(["system", "injection"], sort=False).agg(
        recordings=("samples", "size"), samples=("samples", "sum"), violations=("violations", "sum"), mean_change=("mean_change", "mean"),
        worst_drop=("worst_drop", "max")).reset_index(), out / "monotonicity.csv")

    # Rank tests, one block per recording.
    spread = summary.set_index("system")["spread"]
    measures = {m: pd.DataFrame(index=list(recs), columns=names, dtype=float) for m in MEASURES}
    for name in names:
        r = by_system[name]
        measures["placement"][name] = placement(r["median"].to_numpy(float), alert)
        measures["level_accuracy"][name] = level_accuracy(r["share_yellow"].to_numpy(float), alert)
        rate = r["variation"] / (r["scored_s"] / 60.0).where(r["scored_s"] > 0)
        measures["stability"][name] = (-rate / spread[name]).to_numpy(float)
    families = {"default": [n for n in names if not n.endswith("_tuned")],
                "tuned": ["linear", *(n for n in names if n.endswith("_tuned"))]}
    tests: dict[tuple[str, str], FriedmanResult] = {}
    friedmans, pairs = [], []
    for fam, members in families.items():
        for m, table in measures.items():
            res = tests[fam, m] = friedman(table[members])
            friedmans.append({"family": fam, "measure": m, "recordings": res.blocks, "statistic": res.statistic, "p": res.p_value,
                              "critical_difference": res.critical_difference} | {f"rank_{k}": v for k, v in zip(res.names, res.mean_ranks)})
            pairs.append(pairwise_wilcoxon(table[members].dropna()).assign(family=fam, measure=m))
    pairwise = pd.concat(pairs, ignore_index=True)
    pairwise = pairwise[["family", "measure", *[c for c in pairwise.columns if c not in ("family", "measure")]]]
    write_csv(pd.DataFrame(friedmans), out / "friedman.csv")
    write_csv(pairwise, out / "wilcoxon.csv")
    write_csv(pd.concat([t.rename_axis("recording").reset_index().assign(measure=m) for m, t in measures.items()]), out / "measures.csv")

    # Figures.
    _forest(summary, out)
    fig, axes = plt.subplots(2, 2, figsize=(plots.TEXT_WIDTH_IN, 4.6))
    for col, (fam, text) in enumerate((("default", "Standard"), ("tuned", "gewählt"))):
        for row, m in enumerate(("placement", "stability")):
            cd_panel(axes[row, col], tests[fam, m], f"{MEASURE_LABELS[m]}, {text}")
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    plots.save(fig, out, "critical_difference")
    m = injected.groupby(["system", "injection"])["mean_change"].mean().unstack()[list(INJECTIONS)].loc[families["default"]]
    m.index = [info(n).label_de for n in m.index]
    m.columns = [INJECTION_LABELS[c] for c in m.columns]
    bound = float(np.nanmax(np.abs(m.to_numpy())))
    low = 0.0 if float(np.nanmin(m.to_numpy())) >= 0 else -bound
    plots.heatmap(m, out, "injection_response", "Mittlere Änderung des Index in Punkten", low, bound,
                  cmap=plots.SEQUENTIAL if low == 0 else plots.DIVERGING, fmt="{:+.1f}")

    # Tables: default systems first, then the selected ones.
    t = summary.set_index("system")

    def ci(n: str, metric: str) -> str:
        return f"{de(t.loc[n, metric])} [{de(t.loc[n, metric + '_lo'])}; {de(t.loc[n, metric + '_hi'])}]"

    first, second = families["default"], families["tuned"][1:]
    grouped = [*first, None, *second]
    (out / "comparison.tex").write_text(booktabs(
        [[] if n is None else [table_name(n), ci(n, "separation_auc"), ci(n, "ordering_tau"), de(t.loc[n, "alert_index"], 1),
                               de(t.loc[n, "staged_index"], 1), de(100 * t.loc[n, "alert_yellow_share"], 0)] for n in grouped],
        ["Verfahren", "AUC [95\\,\\%-KI]", "Kendall-$\\tau$ [95\\,\\%-KI]", "wach", "müde", "ab Gelb in \\%"], "lccrrr"), encoding="utf-8")
    (out / "dynamics.tex").write_text(booktabs(
        [[] if n is None else [table_name(n), de(t.loc[n, "flips_per_min"], 1), de(t.loc[n, "variation_per_min"] / t.loc[n, "spread"], 2),
                               de(t.loc[n, "split_half_diff"], 1), de(100 * t.loc[n, "response_share"], 0),
                               de(t.loc[n, "latency_median_s"], 1), de(100 * t.loc[n, "violation_share"], 1)] for n in grouped],
        ["Verfahren", "Wechsel", "Variation", "Hälften", "Reaktion", "Latenz", "Verletzungen"], "lrrrrrr"), encoding="utf-8")

    # Numbers the text may quote.
    for n in names:
        c, r = f"Cmp{camel(n)}", t.loc[n]
        for tag, key in (("Auc", "separation_auc"), ("Delta", "cliffs_delta"), ("Diff", "auc_minus_baseline"), ("Tau", "ordering_tau")):
            numbers.add(c + tag, r[key])
            numbers.interval(c + tag, r[key + "_lo"], r[key + "_hi"])
        for tag, key, factor, digits in (
                ("AlertYellow", "alert_yellow_share", 100, 0), ("AlertIndex", "alert_index", 1, 1), ("StagedIndex", "staged_index", 1, 1),
                ("Violations", "violation_share", 100, 1), ("Response", "response_share", 100, 0), ("Latency", "latency_median_s", 1, 1)):
            numbers.add(c + tag, factor * r[key], digits)
    for (fam, m), res in tests.items():
        c = camel(fam) + camel(m)
        numbers.add(f"Friedman{c}P", res.p_value, 3)
        numbers.add(f"Friedman{c}Stat", res.statistic, 1)
        numbers.add(f"Friedman{c}Cd", res.critical_difference)
        sig = pairwise.loc[(pairwise["family"] == fam) & (pairwise["measure"] == m), "p_holm"] < 0.05
        numbers.add(f"Wilcoxon{c}Significant", sig.sum(), 0)
        numbers.add(f"Wilcoxon{c}Pairs", len(sig), 0)
    scored = (by_system["linear"]["scored_s"] > 0).to_numpy()
    numbers.add("CmpAlertScored", (alert & scored).sum(), 0)
    numbers.add("CmpStagedScored", (~alert & scored).sum(), 0)
    numbers.add("CmpCandidates", sum(len(sy.candidates(r, config["candidates"])) for r in config["rules"]), 0)
    numbers.add("CmpEventsScored", t.loc["linear", "events_scored"], 0)
    numbers.add("CmpEventsAll", (events["system"] == "linear").sum(), 0)
    for rule, c in final.items():
        numbers.text(f"CmpChosen{camel(rule)}", sy.describe(c))
    numbers.write(out)
    _write_findings(out, config, summary, friedmans, pairwise, chosen, tests)
    return {"systems": len(systems), "recordings_scored": int(scored.sum()), "highest_auc": t["separation_auc"].idxmax()}


def _counted(configs: Any) -> list[tuple[str, int]]:
    seen: dict[str, int] = {}
    for c in configs:
        text = sy.describe(c)
        seen[text] = seen.get(text, 0) + 1
    return sorted(seen.items(), key=lambda x: -x[1])


def _write_findings(out: Path, config: Mapping[str, Any], s: pd.DataFrame, friedmans: list[dict], pairwise: pd.DataFrame,
                    chosen: pd.DataFrame, tests: Mapping[tuple[str, str], FriedmanResult]) -> None:
    lines = [f"# Findings — {config['name']}", "",
             f"Generated by `python -m drowsyfusion run experiments/{config['name']}.json`; do not edit by hand.", "",
             "**Truth used:** staged scenario labels and v2 event annotations of one person (P1). Fitted and selected parts of every "
             "system exclude the scored recording, but not the person. `_tuned` = parameters, normaliser and features chosen by nested "
             "leave-one-recording-out.", "", "## Comparison", ""]
    for r in s.to_dict("records"):
        lines.append(f"- {r['system']}: AUC {r['separation_auc']:.2f} [{r['separation_auc_lo']:.2f}, {r['separation_auc_hi']:.2f}], minus baseline "
                     f"{r['auc_minus_baseline']:+.2f} [{r['auc_minus_baseline_lo']:+.2f}, {r['auc_minus_baseline_hi']:+.2f}]; tau {r['ordering_tau']:.2f}; "
                     f"Cliff's delta {r['cliffs_delta']:.2f} [{r['cliffs_delta_lo']:.2f}, {r['cliffs_delta_hi']:.2f}]; alert time at yellow or above "
                     f"{100 * r['alert_yellow_share']:.0f} %; responds to {100 * r['response_share']:.0f} % of {r['events_scored']} scored events "
                     f"(median {r['latency_median_s']:.1f} s); injection violations {100 * r['violation_share']:.1f} %.")
    lines += ["", "## Rank tests", ""]
    for f in friedmans:
        sub = pairwise[(pairwise["family"] == f["family"]) & (pairwise["measure"] == f["measure"])]
        sig = sub[sub["p_holm"] < 0.05]
        res = tests[f["family"], f["measure"]]
        far = [f"{a} above {b}" for i, a in enumerate(res.names) for j, b in enumerate(res.names)
               if res.mean_ranks[j] - res.mean_ranks[i] > res.critical_difference]
        lines.append(f"- {f['family']} / {f['measure']}: Friedman chi2 {f['statistic']:.1f}, p {f['p']:.4f}, {f['recordings']} recordings, "
                     f"CD {f['critical_difference']:.2f}; Nemenyi: {', '.join(far) or 'no pair differs'}; Wilcoxon-Holm: "
                     + (", ".join(f"{p.a} vs {p.b} (effect {p.effect:+.2f}, p {p.p_holm:.3f})" for p in sig.itertuples()) or "no pair differs") + ".")
    lines += ["", "## Selected configurations (how many held-out recordings chose them)", ""]
    for rule, part in chosen.groupby("rule", sort=False):
        lines.append(f"- {rule}: " + "; ".join(f"{p.candidate} ({p.recordings})" for p in part.itertuples()) + ".")
    (out / "findings.md").write_text("\n".join([*lines, ""]), encoding="utf-8")
