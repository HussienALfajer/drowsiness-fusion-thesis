"""Evaluation against real drowsiness labels (RQ4 once such data exist).

Works on any dataset whose labels are not staged: UTA-RLDD, DROZY, the own
KSS study. The unit is an *episode*: a whole video with one label, or the
minutes a KSS report refers to. Each episode counts once with the median of
its index.

Nothing is ever fitted on the subject that is scored: the supervised models
and every other data-driven part are estimated on the remaining subjects.
Episodes of the middle classes take part in the rank correlation, not in the
AUC and not in the training.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from drowsyfusion.datasets import Recording, get_dataset
from drowsyfusion.evaluation.metrics import auc
from drowsyfusion.external import DatasetError, kss_class
from drowsyfusion.extract import cache_path, load_cache
from drowsyfusion.fusion.base import FeatureBatch, FusionSeries
from drowsyfusion.fusion.registry import SUPERVISED, UNSUPERVISED, Reference, build_fuser, fit_fuser, needs_fit
from drowsyfusion.fusion.supervised import SupervisedFuser
from drowsyfusion.numbers import Numbers, camel
from drowsyfusion.sessions import kss_reports

RANK = {"alert": 0, "unassigned": 1, "low_vigilant": 2, "drowsy": 3}


class MissingData(RuntimeError):
    """The experiment needs labelled data that is not there."""


@dataclass(frozen=True)
class Episode:
    recording: str
    subject: str
    label: str
    kss: int | None
    start: float
    end: float

    def mask(self, t: np.ndarray) -> np.ndarray:
        return (t > self.start) & (t <= self.end)


def episodes(recording: Recording, window_s: float) -> list[Episode]:
    """The labelled stretches of a recording. A KSS report covers the
    `window_s` before it, but never reaches back beyond the previous one."""
    if recording.scenario in RANK:
        return [Episode(recording.id, recording.subject, recording.scenario, recording.kss, -np.inf, np.inf)]
    out, previous = [], -np.inf
    for report in sorted(kss_reports(recording), key=lambda k: k["t"]):
        t, value = float(report["t"]), int(report["value"])
        out.append(Episode(recording.id, recording.subject, kss_class(value), value, max(previous, t - window_s), t))
        previous = t
    return out


def load(dataset: str, step_s: float, window_s: float) -> tuple[dict[str, FeatureBatch], list[Episode]]:
    try:
        recordings = get_dataset(dataset).recordings()
    except DatasetError as e:
        raise MissingData(str(e)) from None
    if any(r.label_kind == "staged" for r in recordings):
        raise ValueError(f"{dataset!r} has staged labels; this experiment is for real ones")
    cached = [r for r in recordings if cache_path(r).is_file()]
    if not cached:
        raise MissingData(f"{dataset!r}: {len(recordings)} recordings, none extracted. "
                          f"Run `python -m drowsyfusion datasets`, then `extract --dataset {dataset}`.")
    batches = {r.id: batch_of(r, step_s) for r in cached}
    found = [e for r in cached for e in episodes(r, window_s)]
    for label in ("alert", "drowsy"):
        subjects = {e.subject for e in found if e.label == label}
        if len(subjects) < 2:
            raise MissingData(f"{dataset!r}: only {len(subjects)} subject(s) with label {label!r}; "
                              "leave-one-subject-out needs at least two")
    return batches, found


def batch_of(recording: Recording, step_s: float) -> FeatureBatch:
    from drowsyfusion.fusion.base import batch_from_cache
    return batch_from_cache(load_cache(recording), step_s=step_s)


def _training(batches: Mapping[str, FeatureBatch], train: list[Episode], fuser: SupervisedFuser
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x, used, y, who = [], [], [], []
    for e in train:
        if e.label not in ("alert", "drowsy"):
            continue
        b = batches[e.recording]
        values, available = fuser.sub_scores(b)
        keep = b.in_segment & e.mask(b.t) & available.any(axis=1)
        x.append(values[keep])
        used.append(available[keep])
        y.append(np.full(int(keep.sum()), e.label == "drowsy"))
        who.append(np.full(int(keep.sum()), e.subject))
    return np.vstack(x), np.vstack(used), np.concatenate(y), np.concatenate(who)


def score(kind: str, batches: Mapping[str, FeatureBatch], found: list[Episode], label_kind: str
          ) -> dict[str, FusionSeries]:
    """The index of every recording from a fuser that never saw its subject."""
    out: dict[str, FusionSeries] = {}
    owner = {e.recording: e.subject for e in found}
    base = build_fuser({"type": kind})
    references = [Reference(r, batches[r], alert=all(e.label == "alert" for e in found if e.recording == r))
                  for r in owner]
    for subject in sorted(set(owner.values())):
        own = [r for r, s in owner.items() if s == subject]
        if isinstance(base, SupervisedFuser):
            train = [e for e in found if e.subject != subject]
            fuser: Any = base.fit(*_training(batches, train, base), label_kind=label_kind).for_subject(subject)
        else:
            fuser = fit_fuser(base, references, exclude=own) if needs_fit(base) else base
        for r in own:
            fuser.reset()
            out[r] = fuser.run(batches[r])
    return out


def episode_table(kind: str, series: Mapping[str, FusionSeries], batches: Mapping[str, FeatureBatch],
                  found: list[Episode]) -> pd.DataFrame:
    rows = []
    for e in found:
        s, b = series[e.recording], batches[e.recording]
        x = s.index[b.in_segment & e.mask(b.t)]
        x = x[np.isfinite(x)]
        rows.append({"system": kind, "recording": e.recording, "subject": e.subject, "label": e.label, "kss": e.kss,
                     "end_s": e.end if np.isfinite(e.end) else np.nan, "scored_s": x.size,
                     "index": float(np.median(x)) if x.size else np.nan})
    return pd.DataFrame(rows)


def pooled_auc(table: pd.DataFrame) -> float:
    return auc(table.loc[table["label"] == "drowsy", "index"].to_numpy(),
               table.loc[table["label"] == "alert", "index"].to_numpy())


def per_subject(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (system, subject), g in table.groupby(["system", "subject"], sort=False):
        rows.append({"system": system, "subject": subject, "episodes": len(g), "auc": pooled_auc(g),
                     "index_alert": g.loc[g["label"] == "alert", "index"].mean(),
                     "index_drowsy": g.loc[g["label"] == "drowsy", "index"].mean()})
    return pd.DataFrame(rows)


def bootstrap_auc(tables: Mapping[str, pd.DataFrame], n: int, seed: int) -> dict[str, np.ndarray]:
    """Pooled AUC with whole subjects drawn with replacement; the same draws
    for every system, so differences are paired."""
    rng = np.random.default_rng(seed)
    parts = {k: {s: g for s, g in t.groupby("subject")} for k, t in tables.items()}
    subjects = sorted(next(iter(parts.values())))
    out: dict[str, list[float]] = {k: [] for k in tables}
    for _ in range(n):
        drawn = rng.choice(subjects, len(subjects))
        for k, groups in parts.items():
            out[k].append(pooled_auc(pd.concat([groups[s] for s in drawn])))
    return {k: np.asarray(v) for k, v in out.items()}


def _interval(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if x.size else (np.nan, np.nan)


def run_labelled(config: dict[str, Any], out: Path) -> dict[str, Any]:
    batches, found = load(config["dataset"], config["step_s"], config["kss_window_s"])
    label_kind = get_dataset(config["dataset"]).recordings()[0].label_kind
    tables = {k: episode_table(k, score(k, batches, found, label_kind), batches, found)
              for k in (*UNSUPERVISED, *SUPERVISED)}
    replicates = bootstrap_auc(tables, config["bootstrap"]["n"], config["bootstrap"]["seed"])
    subjects = pd.concat([per_subject(t) for t in tables.values()], ignore_index=True)
    numbers, rows, prefix = Numbers(), [], camel(config["dataset"])
    for k, t in tables.items():
        lo, hi = _interval(replicates[k])
        d_lo, d_hi = _interval(replicates[k] - replicates["linear"])
        known = t[np.isfinite(t["index"])]
        varied = known["label"].nunique() > 1 and known["index"].nunique() > 1
        rho = stats.spearmanr(known["label"].map(RANK), known["index"]).statistic if varied else np.nan
        value = pooled_auc(t)
        rows.append({"system": k, "auc": value, "auc_lo": lo, "auc_hi": hi, "auc_minus_linear_lo": d_lo,
                     "auc_minus_linear_hi": d_hi, "auc_mean_subject": subjects.loc[subjects["system"] == k, "auc"].mean(),
                     "spearman_label": rho, "episodes": len(t), "episodes_scored": len(known)})
        numbers.add(f"{prefix}{camel(k)}Auc", value)
        numbers.interval(f"{prefix}{camel(k)}Auc", lo, hi)
    n_subjects = len({e.subject for e in found})
    numbers.add(f"{prefix}Subjects", n_subjects, 0)
    numbers.add(f"{prefix}Episodes", len(found), 0)
    systems = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("systems", systems), ("subjects", subjects),
                        ("episodes", pd.concat(tables.values(), ignore_index=True))):
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.4f", lineterminator="\n")
    numbers.write(out)
    lines = [f"# {config['name']}: findings", "",
             f"**Truth used:** {config['truth']}. Every data-driven part was fitted without the scored subject.", "",
             f"{n_subjects} subjects, {len(found)} episodes.", ""]
    for r in systems.sort_values("auc", ascending=False).itertuples():
        lines.append(f"- {r.system}: AUC {r.auc:.2f} [{r.auc_lo:.2f}, {r.auc_hi:.2f}], mean of the subjects "
                     f"{r.auc_mean_subject:.2f}, Spearman with the label {r.spearman_label:.2f}")
    (out / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"subjects": n_subjects, "episodes": len(found), "best": systems.sort_values("auc")["system"].iloc[-1]}
