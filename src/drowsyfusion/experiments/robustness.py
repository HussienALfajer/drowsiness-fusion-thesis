"""PLAN-05, second experiment: how far disturbances move each index, and the
multi-criteria summary of all approaches.

The systems (rule, parameters, held-out selection) come from the first
experiment. A disturbed recording is compared with the undisturbed run of
the same recording by the same fuser, so no drowsiness label is needed
except for the AUC under disturbance.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from drowsyfusion.analysis import plots
from drowsyfusion.analysis.stats import percentile_ci
from drowsyfusion.datasets import REPO_ROOT
from drowsyfusion.evaluation import systems as sy
from drowsyfusion.evaluation.inference import bootstrap_recordings, friedman, pareto_front
from drowsyfusion.evaluation.metrics import ALERT_SCENARIOS, auc, cohens_kappa
from drowsyfusion.evaluation.perturb import Perturbation, perturb
from drowsyfusion.experiments.compare_fusers import booktabs, de, label, references, table_name, workers
from drowsyfusion.experiments.report import FUSER_COLOURS, _start, write_csv
from drowsyfusion.fusion.base import FeatureBatch, FusionSeries, batch_from_cache
from drowsyfusion.fusion.registry import info
from drowsyfusion.numbers import camel
from drowsyfusion.windows import CORE_FEATURES

LABELS = {"noise": "Rauschen (Anteil EAR-Abstand)", "drop": "Verlorene Bilder (Anteil)", "fps": "Bildrate in 1/s",
          "face_loss": "Gesichtsverluste je min", "false_closure": "Falsche Lidschlüsse je min"}
DETERMINISTIC = ("fps",)
AXES = (("separation", "Trennung"), ("ordering", "Rang-\nordnung"), ("quiet", "Ruhe\n(wach)"), ("stability", "Stabilität"),
        ("response", "Reaktion"), ("robustness", "Robustheit"))


def without_feature(batch: FeatureBatch, feature: str) -> FeatureBatch:
    """The batch as if one feature could never be measured."""
    j = batch.features.index(feature)
    values, coverage = batch.values.copy(), batch.coverage.copy()
    values[:, j], coverage[:, j] = np.nan, 0.0
    return FeatureBatch(batch.t, values, coverage, batch.warning, batch.valid_time, batch.in_segment, batch.features)


def deviation(before: FusionSeries, after: FusionSeries, step_s: float, t0: float) -> dict[str, float]:
    """Deviation on the common time grid. A disturbed recording may have lost
    the exact frame of a step, so both are matched by step number."""
    def grid(s: FusionSeries) -> tuple[np.ndarray, np.ndarray]:
        k = np.floor((s.t - t0) / step_s + 1e-9).astype(int)
        return np.unique(k, return_index=True)

    ka, ia = grid(before)
    kb, ib = grid(after)
    _, pa, pb = np.intersect1d(ka, kb, return_indices=True)
    a, b = ia[pa], ib[pb]
    known = np.isfinite(before.index)
    both = np.isfinite(before.index[a]) & np.isfinite(after.index[b])
    out = {"scored": int(known.sum()), "kept": float(both.sum() / max(1, np.isfinite(before.index[a]).sum()))}
    if not both.any():
        return out | {"mae": np.nan, "max": np.nan, "bias": np.nan, "kappa": np.nan, "same_level": np.nan, "median": np.nan}
    d = after.index[b][both] - before.index[a][both]
    la, lb = before.index_level[a][both], after.index_level[b][both]
    x = after.index[np.isfinite(after.index)]
    return out | {"mae": float(np.abs(d).mean()), "max": float(np.abs(d).max()), "bias": float(d.mean()),
                  "kappa": cohens_kappa(la, lb), "same_level": float((la == lb).mean()), "median": float(np.median(x))}


_ctx: dict[str, Any] = {}


def _setup(dataset: str, step_s: float, path: str) -> None:
    refs, _, recs, caches = references(dataset, step_s)
    systems = sy.load_systems(Path(path))
    _ctx.update(refs=refs, recs=recs, caches=caches, systems=systems, step_s=step_s, fusers={}, by_id={r.recording: r for r in refs})


def _fusers(recording: str) -> dict[str, tuple[Any, FusionSeries]]:
    if recording not in _ctx["fusers"]:
        batch = _ctx["by_id"][recording].batch
        built = {s.name: s.fuser(recording, _ctx["refs"]) for s in _ctx["systems"]}
        _ctx["fusers"][recording] = {n: (f, f.run(batch)) for n, f in built.items()}
    return _ctx["fusers"][recording]


def _disturb(task: tuple[str, str, float | str, int]) -> list[dict[str, Any]]:
    recording, kind, amount, seed = task
    cache, base = _ctx["caches"][recording], _ctx["by_id"][recording].batch
    if kind == "dropout":
        batch = without_feature(base, str(amount))
    else:
        batch = batch_from_cache(perturb(cache, Perturbation(kind, float(amount), seed)), step_s=_ctx["step_s"])
    head = {"recording": recording, "scenario": _ctx["recs"][recording].scenario, "kind": kind, "amount": amount, "seed": seed}
    return [head | {"system": n} | deviation(before, fuser.run(batch), _ctx["step_s"], float(base.t[0]))
            for n, (fuser, before) in _fusers(recording).items()]


def _under_disturbance(rows: pd.DataFrame) -> pd.DataFrame:
    """One line per system, kind and amount: mean over recordings of the mean
    over seeds, and the AUC of the disturbed medians."""
    def one(g: pd.DataFrame) -> pd.Series:
        per = g.groupby("recording")[["mae", "max", "kappa", "same_level", "kept", "bias"]].mean()
        aucs = [auc(s.loc[~s["scenario"].isin(ALERT_SCENARIOS), "median"].to_numpy(), s.loc[s["scenario"].isin(ALERT_SCENARIOS), "median"].to_numpy())
                for _, s in g.groupby("seed")]
        return pd.Series(per.mean().to_dict() | {"recordings": int(per["mae"].notna().sum()), "auc": float(np.mean(aucs))})
    return rows.groupby(["system", "kind", "amount"], sort=False)[list(rows.columns)].apply(one).reset_index()


def run_robustness(config: dict[str, Any], out: Path, progress=print) -> dict[str, Any]:
    numbers = _start(out)
    source = REPO_ROOT / config["compare"]
    if not (source / "systems.json").is_file():
        raise FileNotFoundError(f"{source / 'systems.json'} is missing; run experiments/05_compare_fusers.json first")
    step = float(config["step_s"])
    comparison = pd.read_csv(source / "comparison.csv").set_index("system")
    names = list(comparison.index)
    recordings = pd.read_csv(source / "recordings.csv")
    scored = recordings[(recordings["system"] == "linear") & (recordings["scored_s"] > 0)]["recording"].tolist()
    tasks = [(r, kind, a, s) for r in scored for kind, amounts in config["perturbations"].items() for a in amounts
             for s in (config["seeds"][:1] if kind in DETERMINISTIC else config["seeds"])]
    if config.get("feature_dropout"):
        tasks += [(r, "dropout", f, 0) for r in scored for f in CORE_FEATURES]
    progress(f"{len(tasks)} disturbed recordings x {len(names)} systems")
    with ProcessPoolExecutor(workers(len(tasks)), initializer=_setup, initargs=(config["dataset"], step, str(source / "systems.json"))) as pool:
        chunks = []
        for k, chunk in enumerate(pool.map(_disturb, tasks, chunksize=4), 1):
            chunks += chunk
            if k % max(1, len(tasks) // 8) == 0:
                progress(f"{k}/{len(tasks)}")
    rows = pd.DataFrame(chunks)
    curves = _under_disturbance(rows)
    write_csv(curves, out / "robustness.csv")
    spread = comparison["spread"]
    rows["mae_rel"] = rows["mae"] / rows["system"].map(spread)
    signal = rows[rows["kind"] != "dropout"]

    # Per recording: mean over kinds of the mean over amounts and seeds, so
    # that a kind with more amounts does not count more.
    per = signal.groupby(["system", "recording", "kind"])["mae_rel"].mean().groupby(["system", "recording"]).mean().unstack(0)[names]
    abs_per = signal.groupby(["system", "recording", "kind"])["mae"].mean().groupby(["system", "recording"]).mean().unstack(0)[names]
    kap_per = signal.groupby(["system", "recording", "kind"])["kappa"].mean().groupby(["system", "recording"]).mean().unstack(0)[names]
    per.reset_index().pipe(write_csv, out / "relative_deviation.csv")
    is_alert = per.index.map(recordings.drop_duplicates("recording").set_index("recording")["scenario"]).isin(ALERT_SCENARIOS)
    strata = np.where(is_alert, "alert", "staged").tolist()
    records = []
    for n in names:
        lo, hi = percentile_ci(bootstrap_recordings(strata, lambda i: float(np.nanmean(per[n].to_numpy()[i])), config.get("bootstrap", 2000), 20261223))
        d = curves[(curves["system"] == n) & (curves["kind"] == "dropout")]
        records.append({"system": n, "mae": float(abs_per[n].mean()), "mae_rel": float(per[n].mean()), "mae_rel_lo": lo, "mae_rel_hi": hi,
                        "kappa": float(kap_per[n].mean()), "worst_auc": float(curves[(curves["system"] == n) & (curves["kind"] != "dropout")]["auc"].min()),
                        "dropout_mae": float(d["mae"].mean()) if len(d) else np.nan, "dropout_auc_min": float(d["auc"].min()) if len(d) else np.nan})
    robust = pd.DataFrame(records).set_index("system")
    write_csv(robust.reset_index(), out / "summary.csv")
    families = {"default": [n for n in names if not n.endswith("_tuned")], "tuned": ["linear", *(n for n in names if n.endswith("_tuned"))]}
    tests = {fam: friedman(per[m], higher_is_better=False) for fam, m in families.items()}
    write_csv(pd.DataFrame([{"family": f, "statistic": r.statistic, "p": r.p_value, "recordings": r.blocks, "critical_difference": r.critical_difference}
                            | {f"rank_{k}": v for k, v in zip(r.names, r.mean_ranks)} for f, r in tests.items()]), out / "friedman.csv")

    criteria = pd.DataFrame({
        "separation": comparison["separation_auc"], "ordering": comparison["ordering_tau"], "quiet": 1.0 - comparison["alert_yellow_share"],
        "stability": -comparison["variation_per_min"] / comparison["spread"], "response": comparison["response_share"],
        "robustness": -robust["mae_rel"]}).loc[names]
    front = pareto_front(criteria[["separation", "stability", "robustness"]].to_numpy())
    criteria["pareto"] = front
    write_csv(criteria.reset_index(names="system"), out / "criteria.csv")
    _figures(out, config, curves, criteria, names)
    (out / "robustness.tex").write_text(booktabs(
        [[] if n is None else [table_name(n), de(robust.loc[n, "mae"], 1), de(robust.loc[n, "mae_rel"], 3), de(robust.loc[n, "kappa"]),
                               de(robust.loc[n, "worst_auc"]), de(robust.loc[n, "dropout_mae"], 1), "ja" if criteria.loc[n, "pareto"] else "nein"]
         for n in [*families["default"], None, *families["tuned"][1:]]],
        ["Verfahren", "MAE", "MAE rel.", "$\\kappa$", "min. AUC", "Ausfall", "Pareto"], "lrrrrrc"), encoding="utf-8")

    for n in names:
        c = f"Rob{camel(n)}"
        numbers.add(c + "Mae", robust.loc[n, "mae"], 1)
        numbers.add(c + "Rel", 100 * robust.loc[n, "mae_rel"], 1)
        numbers.interval(c + "Rel", 100 * robust.loc[n, "mae_rel_lo"], 100 * robust.loc[n, "mae_rel_hi"], 1)
        numbers.add(c + "Kappa", robust.loc[n, "kappa"])
        numbers.add(c + "WorstAuc", robust.loc[n, "worst_auc"])
        numbers.add(c + "Dropout", robust.loc[n, "dropout_mae"], 1)
    lin = curves[curves["system"] == "linear"]
    for kind, amounts in config["perturbations"].items():
        worst = lin[lin["kind"] == kind].sort_values("mae").iloc[-1]
        numbers.add(f"RobKind{camel(kind)}Mae", worst["mae"], 1)
        numbers.add(f"RobKind{camel(kind)}Kappa", worst["kappa"])
    for fam, r in tests.items():
        numbers.add(f"RobFriedman{camel(fam)}P", r.p_value, 3)
        numbers.add(f"RobFriedman{camel(fam)}Stat", r.statistic, 1)
    pareto_names = [n for n, f in zip(names, front) if f]
    numbers.text("RobPareto", ", ".join(label(n) for n in pareto_names))
    numbers.add("RobRuns", len(tasks), 0)
    numbers.write(out)
    _findings(out, config, curves, robust, criteria, tests, pareto_names)
    return {"disturbed": len(tasks), "pareto": pareto_names}


# ------------------------------------------------------------------ figures
def _figures(out: Path, config: Mapping[str, Any], curves: pd.DataFrame, criteria: pd.DataFrame, names: list[str]) -> None:
    default = [n for n in names if not n.endswith("_tuned")]
    kinds = list(config["perturbations"])
    fig, axes = plt.subplots(2, len(kinds), sharey="row", figsize=(plots.TEXT_WIDTH_IN, 3.9))
    for j, kind in enumerate(kinds):
        for n in default:
            g = curves[(curves["system"] == n) & (curves["kind"] == kind)]
            x = g["amount"].astype(float).to_numpy()
            order = np.argsort(x)
            for i, metric in enumerate(("mae", "kappa")):
                axes[i, j].plot(x[order], g[metric].to_numpy()[order], "-o", ms=3.2, lw=1.4, color=FUSER_COLOURS[n], label=info(n).label_de)
        for i in range(2):
            axes[i, j].grid(axis="y")
            if kind == "fps":
                axes[i, j].set_xlim(16, 9)
                axes[i, j].set_xticks([15, 10])
        axes[1, j].set_xlabel(LABELS[kind].replace(" (", "\n(").replace(" je", "\nje").replace(" in", "\nin"), fontsize=7)
        axes[0, j].tick_params(labelbottom=False)
    axes[0, 0].set_ylabel("MAE in Punkten", fontsize=8)
    axes[1, 0].set_ylabel("Stufen (Cohens κ)", fontsize=8)
    axes[0, 0].set_ylim(bottom=0)
    axes[1, 0].set_ylim(top=1.02)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncols=3, frameon=False, bbox_to_anchor=(0.52, 1.1), fontsize=7.5)
    fig.tight_layout(w_pad=0.5)
    plots.save(fig, out, "degradation")

    drop = curves[(curves["kind"] == "dropout") & curves["system"].isin(default)]
    if len(drop):
        m = drop.pivot(index="system", columns="amount", values="mae").loc[default, list(CORE_FEATURES)].astype(float)
        m.index = [info(n).label_de for n in m.index]
        plots.heatmap(m, out, "dropout", "Mittlere Abweichung ohne ein Merkmal in Punkten", 0, float(np.nanmax(m.to_numpy())), cmap=plots.SEQUENTIAL, fmt="{:.1f}")

    # Parallel coordinates, every criterion scaled to its range over all systems.
    keys = [k for k, _ in AXES]
    c = criteria[keys]
    unit = (c - c.min()) / (c.max() - c.min()).replace(0, 1)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(plots.TEXT_WIDTH_IN, 2.7))
    for ax, group, title in ((axes[0], default, "Standard"), (axes[1], [n for n in names if n.endswith("_tuned")], "gewählt")):
        for n in group:
            ax.plot(range(len(keys)), unit.loc[n], "-o", ms=3.5, lw=1.5, color=FUSER_COLOURS[n.removesuffix("_tuned")],
                    label=info(n.removesuffix("_tuned")).label_de)
        for x in range(len(keys)):
            ax.axvline(x, color=plots.GRID, lw=0.8, zorder=0)
        ax.set_xticks(range(len(keys)), [t for _, t in AXES], fontsize=6.5, rotation=40, ha="right")
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_yticks([0, 1], ["schlechtester", "bester"])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=3, frameon=False, bbox_to_anchor=(0.52, 1.15), fontsize=7.5)
    fig.tight_layout()
    plots.save(fig, out, "criteria")

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(plots.TEXT_WIDTH_IN, 2.8))
    for ax, key, text in ((axes[0], "stability", "Variation je min (Anteil der Spannweite)"), (axes[1], "robustness", "Abweichung bei Störungen (Anteil der Spannweite)")):
        for n in names:
            colour, tuned = FUSER_COLOURS[n.removesuffix("_tuned")], n.endswith("_tuned")
            ax.plot(-criteria.loc[n, key], criteria.loc[n, "separation"], "s" if tuned else "o", ms=6.5 if criteria.loc[n, "pareto"] else 5,
                    mfc=colour, mec=plots.INK if criteria.loc[n, "pareto"] else "#ffffff", mew=1.2 if criteria.loc[n, "pareto"] else 0.6)
        ax.set_xlabel(text, fontsize=7.5)
        ax.invert_xaxis()
        ax.grid()
    axes[0].set_ylabel("Trennung (AUC)", fontsize=8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=FUSER_COLOURS[n], label=info(n).label_de) for n in default]
    handles += [Line2D([], [], marker="s", ls="", color=plots.MUTED, label="gewählte Parameter"),
                Line2D([], [], marker="o", ls="", mfc="#ffffff", mec=plots.INK, mew=1.2, label="Pareto-optimal")]
    fig.legend(handles=handles, loc="upper center", ncols=4, frameon=False, bbox_to_anchor=(0.52, 1.14), fontsize=7.5)
    fig.tight_layout()
    plots.save(fig, out, "pareto")


def _findings(out: Path, config: Mapping[str, Any], curves: pd.DataFrame, robust: pd.DataFrame, criteria: pd.DataFrame, tests: Mapping[str, Any],
              pareto_names: list[str]) -> None:
    lines = [f"# Findings — {config['name']}", "", f"Generated by `python -m drowsyfusion run experiments/{config['name']}.json`; do not edit by hand.", "",
             "**Truth used:** the undisturbed run of the same recording (staged labels only for the AUC). Disturbances start after the guided "
             "calibration; a disturbed calibration is not covered. Relative deviation = mean absolute deviation divided by the 5-95 % range of the "
             "approach's own index.", "", "## Robustness", ""]
    for n, r in robust.iterrows():
        lines.append(f"- {n}: MAE {r['mae']:.1f} points, relative {100 * r['mae_rel']:.1f} % [{100 * r['mae_rel_lo']:.1f}, {100 * r['mae_rel_hi']:.1f}], kappa {r['kappa']:.2f}, "
                     f"lowest AUC under any disturbance {r['worst_auc']:.2f}, one feature missing {r['dropout_mae']:.1f} points.")
    lines += [f"- Friedman over the relative deviation ({f}): chi2 {t.statistic:.1f}, p {t.p_value:.4f}, {t.blocks} recordings; mean ranks "
              + ", ".join(f"{a} {b:.2f}" for a, b in zip(t.names, t.mean_ranks)) + "." for f, t in tests.items()]
    lin = curves[(curves["system"] == "linear") & (curves["kind"] != "dropout")]
    lines += ["", "## Baseline rule by disturbance", ""]
    for kind, g in lin.groupby("kind", sort=False):
        lines.append(f"- {kind}: " + ", ".join(f"{a}: MAE {m:.1f}, kappa {k:.2f}, AUC {u:.2f}" for a, m, k, u in zip(g["amount"], g["mae"], g["kappa"], g["auc"])) + ".")
    lines += ["", "## Several criteria", "", f"- Pareto-optimal in separation, stability and robustness: {', '.join(pareto_names)}.",
              "- No approach is best in every criterion." if not (criteria.drop(columns='pareto').rank(ascending=False, method='min') == 1).all(axis=1).any()
              else "- One approach is best in every criterion.", ""]
    (out / "findings.md").write_text("\n".join(lines), encoding="utf-8")
