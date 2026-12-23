"""PLAN-09 follow-up: how far the separation of the recordings can be explained
by something other than the staged signs.

Four checks on the systems of the comparison and on every single feature:

- **Length.** Staged recordings are longer, and event counts grow with time.
  How well does the length alone separate, and what is left when only the
  first seconds with an index count?
- **Unannotated closures.** The baseline reports long closures where the
  annotation has none (review item R4). What is left when these events are
  not counted? Only files with annotated intervals can be corrected; PERCLOS
  still contains the closed frames.
- **Single features**, as the simplest alternative to any fusion.
- **Override.** The immediate switch to red is not part of the index levels;
  here it is counted in the alert recordings.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drowsyfusion.datasets import REPO_ROOT, Recording
from drowsyfusion.evaluation import systems as sy
from drowsyfusion.evaluation.metrics import ALERT_SCENARIOS, auc
from drowsyfusion.experiments.compare_fusers import booktabs, de, references, table_name
from drowsyfusion.experiments.design import subset_weights
from drowsyfusion.experiments.report import _start, write_csv
from drowsyfusion.fusion.base import batch_from_cache
from drowsyfusion.fusion.registry import Reference
from drowsyfusion.numbers import camel
from drowsyfusion.truth import load_truth, overlaps
from drowsyfusion.windows import CORE_FEATURES

FEATURE_NAMES = {"perclos": "PERCLOS", "long_closure": "Lange Lidschlüsse", "blink_duration": "Blinzeldauer", "yawn": "Gähnen",
                 "head_drop": "Kopfnicken", "blink_rate": "Blinzelrate"}


def without_unannotated_closures(cache: pd.DataFrame, recording: Recording) -> tuple[pd.DataFrame, int]:
    """The cache without long-closure events that no annotated long closure
    overlaps, and how many were removed. A file without annotated intervals
    is returned unchanged: absence of annotation is not absence of events."""
    truth = load_truth(recording)
    if truth is None or truth.long_closures is None:
        return cache, 0
    ends = np.flatnonzero(cache["long_closure_end"].to_numpy(bool))
    start, stop = cache["closure_start"].to_numpy(float), cache["closure_stop"].to_numpy(float)
    drop = [i for i in ends if not overlaps((start[i], stop[i]), truth.long_closures)]
    out = cache.copy()
    out.loc[out.index[drop], "long_closure_end"] = False
    return out, len(drop)


def median_index(index: np.ndarray, samples: int | None = None) -> float:
    """Median of the scored samples, or of the first `samples` of them."""
    x = index[np.isfinite(index)][:samples]
    return float(np.median(x)) if x.size else np.nan


def run_checks(config: dict[str, Any], out: Path, progress=print) -> dict[str, Any]:
    numbers = _start(out)
    source = REPO_ROOT / config["compare"]
    if not (source / "systems.json").is_file():
        raise FileNotFoundError(f"{source / 'systems.json'} is missing; run experiments/05_compare_fusers.json first")
    step = float(config["step_s"])
    head = int(round(config["equal_length_s"] / step))
    refs, _, by_id, caches = references(config["dataset"], step)

    corrected, removed = [], {}
    for r in refs:
        cache, removed[r.recording] = without_unannotated_closures(caches[r.recording], by_id[r.recording])
        corrected.append(Reference(r.recording, batch_from_cache(cache, step_s=step), r.alert, r.drowsy))

    systems = sy.load_systems(source / "systems.json")
    singles = [sy.System(f"only_{f}", "linear", False,
                         {r.recording: {"type": "linear", "name": "linear", "weights": subset_weights((f,))} for r in refs}) for f in CORE_FEATURES]
    rows = []
    for s in [*systems, *singles]:
        for r, c in zip(refs, corrected):
            x = s.fuser(r.recording, refs).run(r.batch).index
            y = s.fuser(r.recording, corrected).run(c.batch).index
            rows.append({"system": s.name, "recording": r.recording, "median": median_index(x), "median_head": median_index(x, head),
                         "median_corrected": median_index(y)})
        progress(s.name)
    data = pd.DataFrame(rows)
    alert = {i: r.scenario in ALERT_SCENARIOS for i, r in by_id.items()}
    data["alert"] = data["recording"].map(alert)
    write_csv(data, out / "medians.csv")

    def separation(d: pd.DataFrame, column: str) -> float:
        v = d[column].to_numpy(float)
        a = d["alert"].to_numpy(bool)
        return auc(v[~a], v[a])

    result = pd.DataFrame([{"system": n, "recordings": int(d["median"].notna().sum()), "auc": separation(d, "median"),
                            "auc_head": separation(d, "median_head"), "auc_corrected": separation(d, "median_corrected")}
                           for n, d in data.groupby("system", sort=False)])
    write_csv(result, out / "checks.csv")

    base = pd.read_csv(source / "recordings.csv")
    base = base[base["system"] == "linear"].copy()
    base["alert"] = base["recording"].map(alert)
    base["unannotated_closures"] = base["recording"].map(removed)
    base["annotated_intervals"] = [(t := load_truth(by_id[r])) is not None and t.long_closures is not None for r in base["recording"]]
    write_csv(base[["recording", "scenario", "alert", "segment_s", "scored_s", "override_episodes", "override_share", "annotated_intervals",
                    "unannotated_closures"]], out / "recordings.csv")

    def row(name: str) -> list[str]:
        r = result.set_index("system").loc[name]
        text = FEATURE_NAMES[name[5:]] + " allein" if name.startswith("only_") else table_name(name)
        return [text, de(r["recordings"], 0), de(r["auc"]), de(r["auc_head"]), de(r["auc_corrected"])]

    default, tuned = [s.name for s in systems if not s.tuned], [s.name for s in systems if s.tuned]
    lines = [*map(row, default), [], *map(row, tuned), [], *(row(s.name) for s in singles)]
    (out / "checks.tex").write_text(booktabs(lines, ["Verfahren", "Aufnahmen", "gesamt", "gleiche Dauer", "ohne falsche Lidschlüsse"], "lrrrr"),
                                    encoding="utf-8")

    numbers.add("ChkHead", config["equal_length_s"], 0)
    a = base["alert"].to_numpy(bool)
    scored = (base["scored_s"] > 0).to_numpy()
    numbers.add("ChkAucSegment", auc(base["segment_s"].to_numpy(float)[~a], base["segment_s"].to_numpy(float)[a]))
    numbers.add("ChkAucScored", auc(base["scored_s"].to_numpy(float)[~a & scored], base["scored_s"].to_numpy(float)[a & scored]))
    numbers.add("ChkScoredAlert", base[a & scored]["scored_s"].median(), 0)
    numbers.add("ChkScoredStaged", base[~a & scored]["scored_s"].median(), 0)
    numbers.add("ChkScoredMin", base[scored]["scored_s"].min(), 0)
    for r in result.itertuples():
        c = "Chk" + camel(r.system)
        numbers.add(c + "Auc", r.auc)
        numbers.add(c + "Head", r.auc_head)
        numbers.add(c + "Corrected", r.auc_corrected)
    wake = base[a]
    numbers.add("ChkOverrideEpisodes", wake["override_episodes"].sum(), 0)
    numbers.add("ChkOverrideRecordings", (wake["override_episodes"] > 0).sum(), 0)
    numbers.add("ChkOverrideShare", 100 * float((wake["override_share"] * wake["segment_s"]).sum() / wake["segment_s"].sum()), 0)
    known = wake[wake["annotated_intervals"]]
    numbers.add("ChkOverrideKnownEpisodes", known["override_episodes"].sum(), 0)
    numbers.add("ChkRemovedAlert", base[a]["unannotated_closures"].sum(), 0)
    unseen = [r.id for r in by_id.values() if not alert[r.id] and removed[r.id] and not load_truth(r).long_closures]
    numbers.add("ChkStagedOnlyFalse", len(unseen), 0)
    numbers.add("ChkRemovedStaged", base[~a]["unannotated_closures"].sum(), 0)
    numbers.write(out)

    r = result.set_index("system")
    findings = [
        f"Recording length alone separates staged from alert recordings with an AUC of {numbers.values['ChkAucSegment']['text']}.",
        f"With the first {config['equal_length_s']} scored seconds of every recording the baseline AUC is {r.loc['linear', 'auc_head']:.2f} "
        f"instead of {r.loc['linear', 'auc']:.2f}.",
        f"Without unannotated long closures it is {r.loc['linear', 'auc_corrected']:.2f}; long closures alone fall from "
        f"{r.loc['only_long_closure', 'auc']:.2f} to {r.loc['only_long_closure', 'auc_corrected']:.2f}.",
        f"The immediate switch to red fires {numbers.values['ChkOverrideEpisodes']['text']} times in "
        f"{numbers.values['ChkOverrideRecordings']['text']} of {int(a.sum())} alert recordings.",
    ]
    (out / "findings.md").write_text("# Checks of the separation\n\n" + "\n".join(f"- {x}" for x in findings) + "\n", encoding="utf-8")
    return {"systems": len(result), "removed_closures": int(sum(removed.values()))}
