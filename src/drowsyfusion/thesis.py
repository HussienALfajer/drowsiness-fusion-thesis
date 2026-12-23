"""The code-made parts of the thesis: numbers, tables, listings and the PDF.

`python -m drowsyfusion thesis-assets` reads the result files under
`thesis/generated/` (it runs no experiment) and writes `thesis/generated/09/`:

- `numbers.tex`: every number the text may quote, used as `\\Z{Name}`;
- `*.tex`: the tables that no experiment writes itself;
- `protocol.tex`: the study protocol for the appendix.

`check_text` keeps typed results out of the text. A digit in prose is only
allowed inside `\\Z{...}` (a result or a setting), `\\lit{...}` (a number from
a cited source or a definition), `\\cite`-like commands and displayed
formulas.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

from blinkdetect.config import Settings

from drowsyfusion.analysis.plots import FEATURE_LABELS, SCENARIO_LABELS
from drowsyfusion.datasets import REPO_ROOT, Recording, iter_recordings
from drowsyfusion.evaluation.metrics import ALERT_SCENARIOS
from drowsyfusion.numbers import Numbers, camel
from drowsyfusion.truth import load_truth
from drowsyfusion.windows import CORE_FEATURES, WindowSpec

THESIS = REPO_ROOT / "thesis"
GENERATED = THESIS / "generated"
OUT = GENERATED / "09"

RESULT_FOLDERS = ("04/sensitivity", "04/subsets", "04/weights", "04/windows", "05/compare", "05/robustness", "05/checks")
RULE_LABELS = {"linear": "Gewichtetes Mittel", "power": "Potenzmittel", "decorrelated": "Redundanzbereinigt",
               "fuzzy": "Fuzzy (Mamdani)", "bayes": "Naiver Bayes", "evidential": "Dempster-Shafer"}
NORMALISER_LABELS = {"anchors": "Literaturanker", "zscore": "z-Wert", "percentile": "Perzentil"}
KIND_LABELS = {"noise": "Rauschen (Anteil des EAR-Abstands)", "drop": "Bildausfall (Anteil)", "fps": "Bildrate in 1/s",
               "face_loss": "Gesichtsverlust je min", "false_closure": "falsche Lidschlüsse je min"}
LETTERS = {"perclos": "P", "long_closure": "L", "blink_duration": "D", "yawn": "G", "head_drop": "K", "blink_rate": "R"}


# ------------------------------------------------------------------ formats
def tex(text: str) -> str:
    """Plain text with LaTeX's special characters escaped."""
    out = str(text).replace("\\", r"\textbackslash{}")
    for c in "&%$#_{}":
        if c in "{}" and "textbackslash" in out:
            continue
        out = out.replace(c, "\\" + c)
    return out.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")


def number(text: str) -> str:
    """`-0.12` -> `$-0{,}12$`: German decimal comma, a real minus sign."""
    return "$" + text.replace(".", "{,}") + "$"


def de(value: float, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "--"
    text = f"{float(value):.{digits}f}"
    return number(text[1:] if re.fullmatch(r"-0(\.0*)?", text) else text)


def table(path: Path, columns: str, head: Sequence[str], rows: Iterable[Sequence[str] | None], long: bool = False,
          caption: str = "", label: str = "") -> None:
    """A booktabs table; `None` in `rows` draws a rule. `long` tables break
    across pages and therefore carry their own caption."""
    body = [r"\midrule" if r is None else " & ".join(r) + r" \\" for r in rows]
    header = " & ".join(head) + r" \\"
    if long:
        lines = [rf"\begin{{longtable}}{{{columns}}}", rf"\caption[{caption.split('.')[0]}]{{{caption}}}\label{{{label}}}\\", r"\toprule", header,
                 r"\midrule", r"\endfirsthead", r"\toprule", header, r"\midrule", r"\endhead", r"\bottomrule",
                 r"\endfoot", *body, r"\end{longtable}"]
    else:
        lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", header, r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]
    path.write_text("% generated, do not edit\n" + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# ------------------------------------------------------------------ numbers
def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(GENERATED / name)


def _duration(recording: Recording) -> float:
    """Length of the clip in seconds, as its annotation file states it."""
    assert recording.truth is not None
    data = json.loads(recording.truth.read_text(encoding="utf-8"))
    return float(data["frame_count"]) / float(data["fps"])


def analysis_numbers() -> Numbers:
    """Numbers of the data set, the baseline settings and PLAN-02, which has
    no `numbers.json` of its own."""
    n = Numbers()
    recs = list(iter_recordings("baseline"))
    truths = {r.id: load_truth(r) for r in recs}
    durations = {r.id: _duration(r) for r in recs}
    n.add("DataRecordings", len(recs), 0)
    n.add("DataAlert", sum(r.scenario in ALERT_SCENARIOS for r in recs), 0)
    n.add("DataStaged", sum(r.scenario not in ALERT_SCENARIOS for r in recs), 0)
    n.add("DataMinutes", sum(durations.values()) / 60.0, 0)
    n.interval("DataDuration", min(durations.values()), max(durations.values()), 0)
    n.add("DataBlinks", sum(len(t.blinks) for t in truths.values() if t), 0)
    for kind in ("long_closure", "yawn", "head_drop"):
        events = [t.events(kind) for t in truths.values() if t is not None]
        n.add("DataEvents" + camel(kind), sum(len(e) for e in events if e), 0)

    n.add("DataIntervalFiles", sum(t is not None and t.version >= 2 for t in truths.values()), 0)

    f, windows = Settings.load().fatigue, WindowSpec.baseline()
    for name in CORE_FEATURES:
        percent = 100.0 if name == "perclos" else 1.0
        digits = 1 if name == "perclos" else 0
        n.add("Weight" + camel(name), getattr(f, f"{name}_weight"), 0)
        n.add("Normal" + camel(name), percent * getattr(f, f"{name}_normal"), digits)
        n.add("Severe" + camel(name), percent * getattr(f, f"{name}_severe"), 0)
        n.add("Span" + camel(name), windows.for_feature(name), 0)
    n.add("WeightEyes", f.perclos_weight + f.long_closure_weight + f.blink_duration_weight, 0)
    n.add("SetYellow", f.yellow_from, 0)
    n.add("SetRed", f.red_from, 0)
    n.add("SetHysteresis", f.level_hysteresis, 0)
    n.add("SetWarmup", f.warmup_s, 0)
    n.add("SetMinBlinks", f.min_blinks, 0)
    n.add("SetCoverage", 100 * f.min_feature_coverage, 0)
    n.add("SetWeightShare", 100 * f.min_weight_share, 0)

    a = _csv("02/availability.csv")
    a = a[a["scenario"] != "all"]
    for name in CORE_FEATURES:
        x = a[a["feature"] == name]
        n.add("Avail" + camel(name), 100 * float((x["n"] * x["available_share"]).sum() / x["n"].sum()), 0)
    n.add("DataSamples", a[a["feature"] == "perclos"]["n"].sum(), 0)
    n.add("AvailBlinkRateSlow", 100 * float(a[(a["scenario"] == "slow_blinks") & (a["feature"] == "blink_rate")]["available_share"].iloc[0]), 0)

    c = _csv("02/corr_spearman.csv")
    for i, x in enumerate(CORE_FEATURES):
        for y in CORE_FEATURES[i + 1:]:
            r = c[((c["a"] == x) & (c["b"] == y)) | ((c["a"] == y) & (c["b"] == x))].iloc[0]
            key = "Rho" + camel(x) + camel(y)
            n.add(key, r["r"])
            n.interval(key, r["ci_lo"], r["ci_hi"])
    e = _csv("02/effect_sizes.csv")
    for r in e[e["feature"].isin([*CORE_FEATURES, "blink_duration_median"])].itertuples():
        key = "Delta" + camel(r.scenario) + camel(r.feature)
        n.add(key, r.cliffs_delta)
        n.interval(key, r.cliffs_lo, r.cliffs_hi)
    for r in _csv("02/event_lag_summary.csv").itertuples():
        if (r.kind, r.feature) in (("long_closure", "perclos"), ("yawn", "yawn"), ("head_drop", "head_drop")):
            n.add("Lag" + camel(r.feature), r.lag_median_s, 1)
            n.add("Lag" + camel(r.feature) + "Crossed", r.crossed, 0)
            n.add("Lag" + camel(r.feature) + "Above", r.already_above, 0)
            n.add("Lag" + camel(r.feature) + "Events", r.events, 0)

    review = {r["id"]: r for r in json.loads((GENERATED / "02/review.json").read_text(encoding="utf-8"))}
    one, two, three, four, five, six = (review[f"R{i}"]["numbers"] for i in range(1, 7))
    n.add("RevRateSubScoreMax", one["sub_score_diff_max"], 3)
    n.interval("RevSegment", two["segment_duration_min_s"], two["segment_duration_max_s"], 0)
    n.add("RevYawnObserved", 100 * two["yawn_effective_fraction_mean"], 0)
    n.add("RevYawnObservedMax", 100 * two["yawn_effective_fraction_max"], 0)
    n.add("RevSharedClosed", 100 * three["closed_share_inside_long_closures"], 0)
    n.add("RevSharedRecordings", three["recordings_with_long_closures"], 0)
    for key, value in _flat("RevFour", four) + _flat("RevFive", five) + _flat("RevSix", six):
        if "Share" in key:  # shares are quoted in per cent
            n.add(key, 100 * value, 0)
        else:
            n.add(key, value, 2 if abs(value) < 10 and value != int(value) else 0)
    return n


def _flat(prefix: str, values: dict[str, Any]) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for k, v in values.items():
        if isinstance(v, dict):
            out += _flat(prefix + camel(k), v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append((prefix + camel(k), float(v)))
    return out


def design_numbers() -> Numbers:
    """Settings of the experiments, read from their configs."""
    n = Numbers()

    def config(name: str) -> dict[str, Any]:
        return json.loads((REPO_ROOT / "experiments" / f"{name}.json").read_text(encoding="utf-8"))

    c, r, s, w, v = (config(x) for x in ("05_compare_fusers", "05_robustness", "04_sensitivity", "04_weights", "04_windows"))
    n.add("CfgBootstrap", c["bootstrap"]["n"], 0)
    n.add("CfgBlock", c["bootstrap"]["block_s"], 0)
    n.add("CfgRise", c["response"]["rise"], 0)
    n.add("CfgHorizon", c["response"]["horizon_s"], 0)
    n.add("CfgSeeds", len(r["seeds"]), 0)
    n.add("CfgDirichlet", w["dirichlet"]["n"], 0)
    n.add("CfgWeightChange", 100 * w["one_at_a_time"], 0)
    n.add("CfgMorris", s["morris"]["trajectories"], 0)
    n.add("CfgSobol", s["sobol"]["n"], 0)
    n.interval("CfgEventWindow", min(v["event_s"]), max(v["event_s"]), 0)
    n.interval("CfgPerclosWindow", min(v["perclos_s"]), max(v["perclos_s"]), 0)
    n.interval("CfgBlinkWindow", min(v["blink_s"]), max(v["blink_s"]), 0)
    subsets = _csv("04/subsets/subsets.csv")
    n.add("CfgSubsetConfigs", len(subsets), 0)
    n.add("CfgSubsets", subsets["subset"].nunique(), 0)
    # Results in the CSV files that the experiments did not name themselves.
    lin = _csv("04/subsets/leave_one_out.csv").set_index("feature")
    n.add("LooPerclosTau", lin.loc["perclos", "ordering_tau"])
    path = _csv("04/subsets/add_one_in.csv")
    for i, row in enumerate(path.itertuples(), 1):
        n.add("Path" + ("One", "Two", "Three", "Four", "Five", "Six")[i - 1], row.separation_auc)
    for row in _linear_disturbances().itertuples():
        key = "Dist" + camel(row.kind) + camel(row.amount)
        n.add(key + "Mae", row.mae, 1)
        n.add(key + "Auc", row.auc)
        n.add(key + "Kappa", row.kappa)
    f = _csv("05/robustness/friedman.csv")
    q = _csv("05/compare/friedman.csv").set_index(["family", "measure"])
    n.add("CfgScoredRecordings", q["recordings"].iloc[0], 0)
    n.add("RobScoredRecordings", f["recordings"].iloc[0], 0)
    return n


def check_numbers() -> Numbers:
    """Counts behind the shares of the comparison, and test results the
    experiments did not name."""
    n = Numbers()
    for r in _csv("05/compare/comparison.csv").itertuples():
        n.add("Resp" + camel(r.system), r.response_share * r.events_scored, 0)
    w = _csv("05/compare/wilcoxon.csv")
    w = w[(w["family"] == "default") & (w["measure"] == "placement") & (w["a"] == "decorrelated") & (w["b"] == "bayes")]
    n.add("WilcoxonBayesDecorrelatedP", w["p_holm"].iloc[0], 3)
    fps = [json.loads(r.truth.read_text(encoding="utf-8"))["fps"] for r in iter_recordings("baseline") if r.truth]
    n.add("DataFps", sum(fps) / len(fps), 0)
    return n


def _linear_disturbances() -> pd.DataFrame:
    """The baseline rule under the signal disturbances (not the runs with a
    feature switched off, whose `amount` is a feature name)."""
    d = pd.read_csv(GENERATED / "05/robustness/robustness.csv", dtype={"amount": str})
    d = d[(d["system"] == "linear") & d["kind"].isin(list(KIND_LABELS))].copy()
    d["amount"] = [f"{float(a):g}" for a in d["amount"]]
    return d


def collect() -> dict[str, str]:
    """Every macro the text may use: name -> LaTeX text."""
    out: dict[str, str] = {}

    def take(values: dict[str, dict[str, Any]], origin: str) -> None:
        for name, v in values.items():
            if name in out:
                raise ValueError(f"number {name!r} is defined twice (again in {origin})")
            out[name] = tex(v["text"]) if v.get("is_text") else number(v["text"]) if v["value"] is not None else "--"

    for folder in RESULT_FOLDERS:
        path = GENERATED / folder / "numbers.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run the experiments first (python -m drowsyfusion reproduce)")
        take(json.loads(path.read_text(encoding="utf-8")), folder)
    take(analysis_numbers().values, "the feature analysis")
    take(design_numbers().values, "the experiment configs")
    take(check_numbers().values, "the comparison")
    return out


# ------------------------------------------------------------------- tables
def write_tables(out: Path) -> list[str]:
    f, windows = Settings.load().fatigue, WindowSpec.baseline()
    rows = []
    for name, unit in zip(CORE_FEATURES, (r"\%", "Anzahl", "ms", "Anzahl", "Anzahl", r"min$^{-1}$")):
        k, digits = (100.0, 1) if name == "perclos" else (1.0, 0)
        rows.append([FEATURE_LABELS[name], LETTERS[name], unit, de(windows.for_feature(name), 0),
                     de(k * getattr(f, f"{name}_normal"), digits), de(k * getattr(f, f"{name}_severe"), 0),
                     de(getattr(f, f"{name}_weight"), 0)])
    table(out / "features.tex", "llcrrrr", ["Merkmal", "Kürzel", "Einheit", "Fenster in s", "Anker 0", "Anker 1", "Gewicht"], rows)

    _parameters(out / "parameters.tex")

    scored = _csv("05/checks/recordings.csv").set_index("recording")["scored_s"]
    rows = []
    for r in iter_recordings("baseline"):
        t = load_truth(r)
        counts = ["--" if t is None or t.events(k) is None else de(len(t.events(k) or ()), 0)
                  for k in ("long_closure", "yawn", "head_drop")]
        rows.append([rf"\texttt{{{tex(r.id)}}}", SCENARIO_LABELS[r.scenario], de(_duration(r), 0),
                     de(scored[r.id], 0), de(len(t.blinks), 0) if t else "--", *counts])
    table(out / "recordings.tex", "llrrrrrr", ["Aufnahme", "Szenario", "Dauer", "Index", "Blinzeln", "Lidschlüsse", "Gähnen", "Nicken"],
          rows, long=True, label="tab:aufnahmen",
          caption=r"Aufnahmen und annotierte Ereignisse, Zeiten in Sekunden. \emph{Index}: Zeit, in der das Ausgangssystem einen Index hat. Ein Strich bedeutet: Die Annotation enthält diese Ereignisart nicht.")

    loo = _csv("04/subsets/leave_one_out.csv").set_index("feature")
    sh = _csv("04/subsets/shapley.csv").set_index("rule").loc["linear"]
    effect = _csv("04/weights/weight_effect.csv")
    effect = effect.set_index(effect.columns[0])
    column = "separation_auc" if "separation_auc" in effect.columns else effect.columns[0]
    table(out / "contribution.tex", "lrrrr",
          ["Merkmal", r"Shapley-Wert", r"$\Delta$AUC ohne", r"$\Delta\tau$ ohne", r"$\rho$(Gewicht, AUC)"],
          [[FEATURE_LABELS[x], de(sh[x], 3), de(loo.loc[x, "separation_auc"], 3), de(loo.loc[x, "ordering_tau"], 3),
            de(effect.loc[x, column])] for x in CORE_FEATURES])

    s = _csv("04/subsets/subsets.csv")
    s = s[(s["rule"] == "linear") & s["comparable"]].reset_index(drop=True)
    full = s[s["subset"] == "PLDGKR"]
    rows = [[de(r.Index + 1, 0), r.subset, de(r.separation_auc), de(r.ordering_tau), de(r.alert_index, 1), de(r.staged_index, 1),
             de(100 * r.alert_yellow_share, 0)] for r in pd.concat([s.head(15), full]).drop_duplicates("subset").itertuples()]
    if len(rows) > 15:
        rows.insert(15, None)
    table(out / "subsets.tex", "rlrrrrr", ["Rang", "Merkmale", "AUC", r"$\tau$", "wach", "müde", r"ab Gelb in \%"], rows)

    w = _csv("04/weights/weights.csv").set_index("run")
    names = {"literature": "Literatur (Ausgangssystem)", "equal": "gleich", "decorrelated_inverse": "redundanzbereinigt",
             "pca": "erste Hauptkomponente"}
    _runs(out / "weights.tex", "Gewichtung", w, names)

    v = _csv("04/windows/windows.csv").set_index("run")
    rows_: dict[str, str | None] = {"baseline": "Ausgangssystem"}
    for sec in (30, 60, 120, 180, 300):
        rows_[f"uniform/rate/{sec}"] = rf"alle Fenster {de(sec, 0)}\,s, Anker skaliert"
    rows_["-1"] = None
    for sec in (2, 5, 10, 20, 30):
        rows_[f"ema/{sec}"] = rf"EMA, $T = {sec}$\,s"
    for sec in (5, 15, 30):
        rows_[f"median/{sec}"] = rf"Median über {de(sec, 0)}\,s"
    rows_["-2"] = None
    for x in (0, 2, 8, 12):
        rows_[f"hysteresis/{x}"] = rf"Hysterese {de(x, 0)} Punkte"
    rows_["-3"] = None
    for kind in ("zscore", "percentile"):
        rows_[f"normaliser/{kind}"] = f"Normierung {NORMALISER_LABELS[kind]}"
    rows_["-4"] = None
    for sec in (10, 20):
        rows_[f"warmup/{sec}"] = rf"Aufwärmzeit {de(sec, 0)}\,s"
    _runs(out / "windows.tex", "Einstellung", v, rows_)

    q = _csv("05/compare/friedman.csv")
    measure = {"placement": "Trennung", "level_accuracy": "Stufengenauigkeit", "stability": "Stabilität"}
    rows = []
    for family, label in (("default", "Standard"), ("tuned", "gewählt")):
        for r in q[q["family"] == family].itertuples():
            rows.append([label, measure[r.measure], de(r.recordings, 0), de(r.statistic, 1), de(r.p, 3), de(r.critical_difference)])
        rows.append(None)
    table(out / "friedman.tex", "llrrrr", ["Parameter", "Maß", "Aufnahmen", r"$\chi^2$", "$p$", "KD"], rows[:-1])

    rows, last = [], None
    for r in _linear_disturbances().itertuples():
        if last not in (None, r.kind):
            rows.append(None)
        rows.append([KIND_LABELS[r.kind] if r.kind != last else "", number(r.amount), de(r.mae, 1), de(r.kappa), de(r.auc)])
        last = r.kind
    table(out / "disturbances.tex", "lrrrr", ["Störung", "Stärke", "MAE", r"$\kappa$", "AUC"], rows)

    p = _csv("05/compare/selection.csv")
    table(out / "selection.tex", "llr", ["Verfahren", "Konfiguration", "Aufnahmen"],
          [[RULE_LABELS[r.rule], _candidate(r.candidate), de(r.recordings, 0)] for r in p.itertuples()], long=True,
          label="tab:auswahl", caption=r"Gewählte Konfigurationen der geschachtelten Auswahl. Die Zahl gibt an, für wie viele "
          r"zurückgehaltene Aufnahmen eine Konfiguration gewählt wurde. Die Buchstaben nennen die Merkmale (\cref{tab:merkmale}).")

    b = _csv("04/sensitivity/sobol.csv")
    outputs = {"alert_index": "Index wach", "staged_index": "Index müde", "contrast": "Abstand", "separation_auc": "AUC"}
    from drowsyfusion.experiments.report import INPUT_LABELS

    rows = [[INPUT_LABELS[x], *(rf"{de(r.ST)} [{de(r.ST_lo)}; {de(r.ST_hi)}]"
                               for o in outputs for r in b[(b["output"] == o) & (b["input"] == x)].itertuples())]
            for x in b["input"].drop_duplicates()]
    table(out / "sobol.tex", "lcccc", ["Eingang", *outputs.values()], rows)
    return sorted(x.name for x in out.glob("*.tex"))


def _parameters(path: Path) -> None:
    """Every free parameter of the rules: default value and the other values
    the nested selection may choose."""
    from drowsyfusion.fusion.fuzzy import Mamdani
    from drowsyfusion.fusion.normalise import ZScoreNormaliser
    from drowsyfusion.fusion.rules import Decorrelated, Evidential, NaiveBayes, PowerMean

    config = json.loads((REPO_ROOT / "experiments/05_compare_fusers.json").read_text(encoding="utf-8"))
    grid = config["candidates"]["params"]

    def others(rule: str, key: str, default: float) -> str:
        values = [p[key] for p in grid[rule] if key in p and p[key] != default]
        return ", ".join(dict.fromkeys(r"$\infty$" if v == "inf" else number(f"{v:g}") for v in values)) or "--"

    p, d, f, b, e, z = PowerMean(), Decorrelated(), Mamdani(), NaiveBayes(), Evidential(), ZScoreNormaliser()
    g = lambda v: number(f"{v:g}")  # noqa: E731
    rows = [
        ["Potenzmittel", "Exponent", "$p$", g(p.p), others("power", "p", p.p)],
        ["Redundanzbereinigt", "Art der Korrektur", "--", r"$C_\lambda^{-1}w$", "Hauptkomponente"],
        ["", "Schrumpfung", r"$\lambda$", g(d.shrinkage), "--"],
        ["Fuzzy (Mamdani)", r"Teilwert, bis zu dem \emph{niedrig} voll gilt", "$l$", g(f.low_until), others("fuzzy", "low_until", f.low_until)],
        ["Naiver Bayes", "Streuung", r"$\sigma$", g(b.sd), others("bayes", "sd", b.sd)],
        ["", "Vorwissen", r"$\pi$", g(b.prior), "--"],
        ["", "Gewichte als Exponenten", "--", "nein", r"ja (mit $\sigma=0{,}75$)"],
        ["Dempster-Shafer", "größte Zuverlässigkeit", r"$r_{\max}$", g(e.max_reliability), others("evidential", "max_reliability", e.max_reliability)],
        ["", "größtes Unwissen", "--", g(e.max_ignorance), "--"],
        ["z-Wert", r"kleinstes $\sigma_i$ (Anteil Ankerabstand)", "--", g(z.sd_floor), "--"],
    ]
    assert {"sd": 0.75, "weighted": True} in grid["bayes"]
    table(path, "llccc", ["Verfahren", "Parameter", "Symbol", "Vorgabe", "weitere Kandidaten"], rows)


def _runs(path: Path, head: str, data: pd.DataFrame, names: dict[str, str | None]) -> None:
    rows: list[list[str] | None] = []
    for key, label in names.items():
        if label is None:
            rows.append(None)
            continue
        r = data.loc[key]
        rows.append([label, de(r["separation_auc"]), de(r["ordering_tau"]), de(r["alert_index"], 1), de(r["staged_index"], 1),
                     de(100 * r["alert_yellow_share"], 0), de(r["flips_per_min"], 1), de(r["variation_per_min"], 1)])
    table(path, "lrrrrrrr", [head, "AUC", r"$\tau$", "wach", "müde", r"ab Gelb in \%", "Wechsel", "Variation"], rows)


def _candidate(text: str) -> str:
    """`p=2, percentile, LDGKR` in the words and symbols of the text."""
    *params, kind, features = text.split(", ")
    symbols = {"p": "$p$", "sd": r"$\sigma$", "low_until": "$l$", "max_reliability": r"$r_{\max}$"}
    words = {"mode=inverse": r"$C^{-1}w$", "mode=pca": "Hauptkomponente", "weighted=True": "gewichtet"}
    shown = []
    for p in params:
        key, _, value = p.partition("=")
        shown.append(words.get(p) or f"{symbols.get(key, tex(key))} = " + (r"$\infty$" if value == "inf" else number(value)))
    return ", ".join([*shown, NORMALISER_LABELS[kind], features])


# ----------------------------------------------------------------- protocol
def _inline(text: str) -> str:
    parts = re.split(r"(`[^`]*`|\*\*[^*]+\*\*|\*[^*]+\*)", text)
    out = []
    for p in parts:
        if p.startswith("`"):
            out.append(r"\texttt{" + re.sub(r"([/_.])", lambda m: ("\\_" if m[1] == "_" else m[1]) + r"\allowbreak{}", p[1:-1]) + "}")
        elif p.startswith("**"):
            out.append(r"\textbf{" + tex(p[2:-2]) + "}")
        elif p.startswith("*") and len(p) > 2:
            out.append(r"\emph{" + tex(p[1:-1]) + "}")
        else:
            out.append(tex(p))
    joined = "".join(out).replace("☐", r"$\square$")
    joined = re.sub(r"(?:\\_){3,}", r"\\rule{3cm}{0.4pt}", joined)
    return joined.replace("„", r"\glqq{}").replace("“", r"\grqq{}")


def markdown_to_tex(source: str) -> str:
    """The small part of Markdown that `study/protocol.md` uses."""
    out: list[str] = []
    lines = source.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            title = line.lstrip("# ")
            if level > 1:
                out.append(rf"\subsection*{{{_inline(title)}}}")
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            k = len(rows[0])
            spec = "@{}" + r">{\raggedright\arraybackslash}p{0.29\linewidth}" * (k - 1) + r">{\raggedright\arraybackslash}X@{}"
            out += [r"\medskip\noindent", rf"\begin{{tabularx}}{{\linewidth}}{{{spec}}}", r"\toprule",
                    " & ".join(map(_inline, rows[0])) + r" \\", r"\midrule",
                    *(" & ".join(map(_inline, r)) + r" \\" for r in rows[2:]), r"\bottomrule", r"\end{tabularx}", r"\medskip", ""]
        elif re.match(r"(-|\d+\.) ", line):
            kind = "itemize" if line.startswith("-") else "enumerate"
            items: list[str] = []
            while i < len(lines) and lines[i].strip():
                m = re.match(r"(?:-|\d+\.) (.*)", lines[i])
                if m:
                    items.append(m.group(1))
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            boxed = [re.sub(r"^\[ \] ", "", x) for x in items]
            out += [rf"\begin{{{kind}}}",
                    *((r"  \item[$\square$] " if raw != x else r"  \item ") + _inline(x) for raw, x in zip(items, boxed)),
                    rf"\end{{{kind}}}"]
        elif line.startswith(">"):
            quote = []
            while i < len(lines) and lines[i].startswith(">"):
                quote.append(lines[i][1:].strip())
                i += 1
            out += [r"\begin{quote}", _inline("\n".join(quote)), r"\end{quote}"]
        elif line.startswith("☐") or (re.match(r"\*\*[^*]+:\*\* ", line) and (line.rstrip().endswith("]") or lines[i + 1:i + 2] and lines[i + 1].startswith("**"))):
            out.append(_inline(line) + r"\\")
            i += 1
        else:
            out.append(_inline(line))
            i += 1
    return "\n".join(out) + "\n"


# --------------------------------------------------------------- text check
_SAFE = re.compile(
    r"\\(?:Z|lit|cite|textcite|parencite|autocite|cref|Cref|ref|eqref|label|input|include|includegraphics|url|href|path|texttt|"
    r"lstinputlisting|bibliography|addbibresource|gls|acrshort|code|vspace|hspace|begin|end|Abb)\*?(?:\[[^\]]*\])*\{[^{}]*\}(?:\[[a-z]+=[^\]]*\])?")
_DISPLAY = re.compile(r"\\begin\{(equation|align|gather|lstlisting|tikzpicture)\*?\}.*?\\end\{\1\*?\}|\\\[.*?\\\]", re.S)
_NAMES = re.compile(r"\b(?:RQ[1-4]|P80|P1|F1|R[1-6]|468|v1|v2|2D|3D|3\.10)\b|\bP(?:80|1)\b")


def prose_digits(source: str) -> list[tuple[int, str]]:
    """(line, text) of every digit in running text that is not covered.
    Inline formulas may contain whole numbers (`$p = 2$`) and
    intervals such as `$[0,1]$`, but no decimals."""
    keep_lines = lambda m: "\n" * m.group(0).count("\n")  # noqa: E731
    s = re.sub(r"(?<!\\)%.*", "", source)
    s = _DISPLAY.sub(keep_lines, s)
    s = _SAFE.sub(keep_lines, s)
    s = re.sub(r"\$([^$]*)\$", lambda m: " " if not re.search(r"\d(?:\{,\}|,|\.)\d", re.sub(r"\[\d+,\d+\]", "", m.group(1))) else m.group(0), s)
    s = _NAMES.sub("", s)
    return [(i, line.strip()) for i, line in enumerate(s.splitlines(), 1) if re.search(r"\d", line)]


def check_text(root: Path = THESIS, known: dict[str, str] | None = None) -> list[str]:
    """Problems in the hand-written sources: unknown numbers, typed digits,
    citations without an entry, entries without a citation or a source."""
    known = collect() if known is None else known
    problems: list[str] = []
    cited: set[str] = set()
    for path in sorted(root.glob("chapters/*.tex")):
        source = path.read_text(encoding="utf-8")
        body = re.sub(r"(?<!\\)%.*", "", source)
        for name in re.findall(r"\\Z\{([^}]*)\}", body):
            if name not in known:
                problems.append(f"{path.name}: unknown number {name}")
            elif known[name] == "--":
                problems.append(f"{path.name}: number {name} has no value")
        for keys in re.findall(r"\\(?:text|paren|auto)?cite\*?(?:\[[^\]]*\])*\{([^}]*)\}", body):
            cited |= {k.strip() for k in keys.split(",")}
        problems += [f"{path.name}:{i}: typed digit: {line}" for i, line in prose_digits(source)]
    bib = root / "references.bib"
    entries = dict(re.findall(r"@\w+\{([^,\s]+),(.*?)\n\}", bib.read_text(encoding="utf-8"), re.S)) if bib.is_file() else {}
    problems += [f"references.bib: {k} is cited but missing" for k in sorted(cited - set(entries))]
    problems += [f"references.bib: {k} is never cited" for k in sorted(set(entries) - cited)]
    problems += [f"references.bib: {k} has neither DOI nor URL" for k, v in entries.items() if not re.search(r"^\s*(doi|url)\s*=", v, re.M)]
    return problems


# --------------------------------------------------------------------- main
def write_assets(out: Path = OUT) -> dict[str, str]:
    out.mkdir(parents=True, exist_ok=True)
    values = collect()
    lines = [r"\expandafter\def\csname Z@" + k + r"\endcsname{" + v + "}" for k, v in sorted(values.items())]
    (out / "numbers.tex").write_text("% generated, do not edit\n" + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    write_tables(out)
    protocol = (REPO_ROOT / "study" / "protocol.md").read_text(encoding="utf-8")
    (out / "protocol.tex").write_text("% generated from study/protocol.md, do not edit\n" + markdown_to_tex(protocol),
                                      encoding="utf-8", newline="\n")
    return values


def find_latexmk() -> str | None:
    """latexmk on the PATH or in a TinyTeX folder of this user."""
    places = [Path.home() / "tools/TinyTeX/bin/windows", Path(os.environ.get("APPDATA", "~")) / "TinyTeX/bin/windows"]
    return shutil.which("latexmk") or next((w for p in places if (w := shutil.which("latexmk", path=str(p)))), None)


def build_pdf() -> Path:
    """`thesis/main.pdf`; raises with the end of the log if LaTeX fails."""
    latexmk = find_latexmk()
    if latexmk is None:
        raise FileNotFoundError("no LaTeX found: install TinyTeX, MiKTeX or TeX Live with latexmk and biber")
    env = os.environ | {"PATH": str(Path(latexmk).parent) + os.pathsep + os.environ.get("PATH", "")}
    result = subprocess.run([latexmk, "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=THESIS, env=env,
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = (THESIS / "main.log").read_text(encoding="utf-8", errors="replace") if (THESIS / "main.log").is_file() else ""
    if result.returncode != 0:
        raise RuntimeError("LaTeX failed:\n" + (result.stdout + result.stderr)[-3000:])
    undefined = sorted(set(re.findall(r"(?:Citation|Reference) [`'][^']*' (?:on page \d+ )?undefined", log)))
    if undefined:
        raise RuntimeError("undefined references: " + "; ".join(undefined))
    return THESIS / "main.pdf"
