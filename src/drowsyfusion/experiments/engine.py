"""Runs many fusion configurations over a dataset, in parallel and resumable.

A *run* is one configuration on all recordings:

    {"fuser": {...}, "windows": {"perclos_s": 60, ...}, "anchor_scaling": "fixed"}

Its result is one row of metrics per recording. `run_id` is a hash of the
configuration, the feature caches and the scoring code, so a finished run is
never computed twice and never reused after any of the three has changed.
Results are kept in `data/results/<experiment>/`: one Parquet shard per
finished group of runs, and `manifest.json` with what produced them.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import pandas as pd

from drowsyfusion.datasets import DATA_ROOT, Recording, iter_recordings
from drowsyfusion.evaluation.metrics import ALERT_SCENARIOS, agreement, recording_metrics
from drowsyfusion.extract import cache_path, load_cache, read_meta
from drowsyfusion.fusion.base import FusionSeries, FeatureBatch, batch_from_cache, literature_anchors
from drowsyfusion.fusion.registry import Reference, build_fuser, fit_fuser, needs_fit
from drowsyfusion.windows import WindowSpec

RESULTS_ROOT = DATA_ROOT / "results"
SHARD_RUNS = 64
STEP_S = 1.0
_CODE = ("windows.py", "fusion/base.py", "fusion/normalise.py", "fusion/rules.py", "fusion/fuzzy.py",
         "fusion/registry.py", "evaluation/metrics.py", "experiments/engine.py")
_COUNTS = {"long_closure": "long_closure_s", "yawn": "yawn_s", "head_drop": "head_drop_s"}

Run = dict[str, Any]


# ------------------------------------------------------------- configuration
def make_run(fuser: Mapping[str, Any], windows: Mapping[str, float] | None = None,
             anchor_scaling: str = "fixed") -> Run:
    """A validated run configuration.

    `anchor_scaling` decides what a shorter event window means for the count
    features: `fixed` keeps the anchor counts (three yawns, whatever the
    window), `rate` scales them with the window (three yawns per 300 s).
    """
    names = {f.name for f in fields(WindowSpec)}
    unknown = set(windows or {}) - names
    if unknown:
        raise ValueError(f"unknown windows: {sorted(unknown)}")
    if anchor_scaling not in ("fixed", "rate"):
        raise ValueError(f"unknown anchor_scaling {anchor_scaling!r}")
    spec = WindowSpec(**{**vars(WindowSpec.baseline()), **{k: float(v) for k, v in (windows or {}).items()}})
    run = {"fuser": dict(fuser), "windows": vars(spec).copy(), "anchor_scaling": anchor_scaling}
    build_fuser(effective_fuser(run))
    return run


def effective_fuser(run: Mapping[str, Any]) -> dict[str, Any]:
    """The fuser config with the anchors scaled to the run's windows."""
    fuser = dict(run["fuser"])
    if run["anchor_scaling"] == "rate":
        normaliser = dict(fuser.get("normaliser") or {"kind": "anchors"})
        if normaliser.get("kind", "anchors") == "anchors":
            anchors = literature_anchors() | dict(normaliser.get("anchors", {}))
            base = vars(WindowSpec.baseline())
            for name, window in _COUNTS.items():
                factor = run["windows"][window] / base[window]
                anchors[name] = (anchors[name][0] * factor, anchors[name][1] * factor)
            fuser["normaliser"] = {"kind": "anchors", "anchors": {k: list(v) for k, v in anchors.items()}}
    return fuser


def _digest(value: Any, length: int = 16) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:length]


def code_hash() -> str:
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for name in _CODE:
        h.update((root / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def data_hash(recordings: Sequence[Recording]) -> str:
    """Identity of the feature caches: what they were extracted from."""
    keys = []
    for r in recordings:
        meta = read_meta(cache_path(r)) or {}
        keys.append([r.key, r.scenario, meta.get("cache_version"), meta.get("settings_hash"),
                     (meta.get("source") or {}).get("size")])
    return _digest(keys)


def run_id(run: Mapping[str, Any], context: str) -> str:
    return _digest([run, context])


# ----------------------------------------------------------------- the worker
class Evaluator:
    """Holds the caches of a dataset and scores runs on them."""

    def __init__(self, dataset: str, step_s: float = STEP_S) -> None:
        self.recordings = [r for r in iter_recordings(dataset) if cache_path(r).is_file()]
        if not self.recordings:
            raise FileNotFoundError(f"no caches for {dataset!r}; run `python -m drowsyfusion extract --dataset {dataset}`")
        self.caches = {r.id: load_cache(r) for r in self.recordings}
        self.step_s = step_s
        self._batches: dict[str, dict[str, FeatureBatch]] = {}
        self._reference: dict[str, FusionSeries] | None = None

    def batches(self, windows: Mapping[str, float]) -> dict[str, FeatureBatch]:
        key = _digest(dict(windows))
        if key not in self._batches:
            if len(self._batches) >= 4:  # sweeps visit window settings in order
                self._batches.pop(next(iter(self._batches)))
            spec = WindowSpec(**windows)
            self._batches[key] = {i: batch_from_cache(c, spec, self.step_s) for i, c in self.caches.items()}
        return self._batches[key]

    def series(self, run: Mapping[str, Any]) -> dict[str, FusionSeries]:
        """The index of every recording; fitted parts never see the scored
        recording."""
        batches = self.batches(run["windows"])
        fuser = build_fuser(effective_fuser(run))
        if not needs_fit(fuser):
            return {i: fuser.run(b) for i, b in batches.items()}
        refs = [Reference(r.id, batches[r.id], r.scenario in ALERT_SCENARIOS, r.scenario not in ALERT_SCENARIOS)
                for r in self.recordings]
        return {i: fit_fuser(fuser, refs, exclude=i).run(b) for i, b in batches.items()}

    @property
    def reference(self) -> dict[str, FusionSeries]:
        if self._reference is None:
            self._reference = self.series(make_run({"type": "linear"}))
        return self._reference

    def evaluate(self, run: Mapping[str, Any]) -> pd.DataFrame:
        batches = self.batches(run["windows"])
        series_by_id = self.series(run)
        rows = []
        for r in self.recordings:
            series = series_by_id[r.id]
            rows.append({"recording": r.id, "scenario": r.scenario, "subject": r.subject}
                        | recording_metrics(series, batches[r.id].in_segment)
                        | agreement(series, self.reference[r.id]))
        return pd.DataFrame(rows)


_worker: Evaluator | None = None


def _init_worker(dataset: str, step_s: float) -> None:
    global _worker
    _worker = Evaluator(dataset, step_s)


def _score_group(group: list[tuple[str, Run]]) -> pd.DataFrame:
    assert _worker is not None
    parts = []
    for rid, run in group:
        rows = _worker.evaluate(run)
        rows.insert(0, "run_id", rid)
        parts.append(rows)
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------- store
class ResultStore:
    def __init__(self, experiment: str, root: Path | None = None) -> None:
        self.path = (root or RESULTS_ROOT) / experiment

    def load(self) -> pd.DataFrame:
        shards = sorted(self.path.glob("shard-*.parquet"))
        if not shards:
            return pd.DataFrame({"run_id": pd.Series(dtype=str)})
        return pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True)

    def add(self, rows: pd.DataFrame) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        name = f"shard-{_digest(sorted(set(rows['run_id'])))}"
        tmp = self.path / f"{name}.tmp"
        rows.to_parquet(tmp, index=False)
        tmp.replace(self.path / f"{name}.parquet")

    def compact(self, rows: pd.DataFrame) -> None:
        """Replace all shards by one that holds only `rows`, which drops
        results of configurations no longer asked for."""
        self.add(rows)
        keep = f"shard-{_digest(sorted(set(rows['run_id'])))}.parquet"
        for shard in self.path.glob("shard-*.parquet"):
            if shard.name != keep:
                shard.unlink()

    def write_manifest(self, manifest: Mapping[str, Any]) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")

    def manifest(self) -> dict[str, Any] | None:
        path = self.path / "manifest.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _groups(items: list[tuple[str, Run]]) -> Iterable[list[tuple[str, Run]]]:
    """Neighbouring runs share windows, so groups keep the given order."""
    for i in range(0, len(items), SHARD_RUNS):
        yield items[i:i + SHARD_RUNS]


def execute(experiment: str, runs: Mapping[str, Run], dataset: str = "baseline", jobs: int = 0,
            step_s: float = STEP_S, seed: int | None = None, root: Path | None = None,
            progress: Callable[[str], None] = print) -> pd.DataFrame:
    """Score all named runs; returns the per-recording rows with a `run`
    column. Finished runs are taken from the store."""
    recordings = [r for r in iter_recordings(dataset) if cache_path(r).is_file()]
    context = _digest([code_hash(), data_hash(recordings), step_s])
    ids = {name: run_id(run, context) for name, run in runs.items()}
    store = ResultStore(experiment, root)
    done = store.load()
    have = set(done["run_id"])
    todo = {ids[n]: runs[n] for n in runs if ids[n] not in have}
    progress(f"{experiment}: {len(runs)} runs, {len(todo)} to compute")
    started = time.perf_counter()
    if todo:
        groups = list(_groups(list(todo.items())))
        jobs = jobs if jobs > 0 else max(1, (os.cpu_count() or 2) // 2)
        jobs = min(jobs, len(groups))
        if jobs == 1:
            _init_worker(dataset, step_s)
            for k, group in enumerate(groups, 1):
                store.add(_score_group(group))
                progress(f"{experiment}: {k}/{len(groups)} groups")
        else:
            with ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(dataset, step_s)) as pool:
                futures = [pool.submit(_score_group, g) for g in groups]
                for k, future in enumerate(as_completed(futures), 1):
                    store.add(future.result())
                    if k == len(groups) or k % max(1, len(groups) // 10) == 0:
                        progress(f"{experiment}: {k}/{len(groups)} groups, {time.perf_counter() - started:.0f} s")
        done = store.load()
    wanted = done[done["run_id"].isin(set(ids.values()))].drop_duplicates(["run_id", "recording"])
    if todo or len(wanted) != len(done):
        store.compact(wanted)
    if todo or store.manifest() is None:
        from drowsyfusion.runner import _git_commit
        store.write_manifest({
            "experiment": experiment, "dataset": dataset, "repository_commit": _git_commit(), "code_hash": code_hash(),
            "data_hash": data_hash(recordings), "seed": seed, "step_s": step_s,
            "computed_runs": len(todo), "seconds": round(time.perf_counter() - started, 1),
            "runs": {name: {"run_id": ids[name], "config": runs[name]} for name in runs}})
    names = pd.DataFrame({"run": list(ids), "run_id": list(ids.values())})
    out = names.merge(wanted, on="run_id", how="left", sort=False)
    if out["recording"].isna().any():
        raise RuntimeError("some runs have no result")
    return out


__all__ = ["Evaluator", "ResultStore", "Run", "code_hash", "data_hash", "effective_fuser", "execute",
           "make_run", "run_id"]
