"""`python -m drowsyfusion run <config.json>`: run one experiment config.

Every number in the thesis comes from a config in `experiments/`. A config
names its `kind`; the runner dispatches to that kind, writes the outputs to
the config's `output` directory and records provenance in `run.json`
(config and its hash, repository and baseline commits, library versions —
no wall-clock time, so re-running an unchanged config reproduces it).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable

from drowsyfusion.datasets import BASELINE_ROOT, REPO_ROOT, MissingData, get_dataset

Runner = Callable[[dict[str, Any], Path], dict[str, Any]]


def _kinds() -> dict[str, Runner]:
    from drowsyfusion.analysis.report import run_feature_analysis
    from drowsyfusion.experiments.checks import run_checks
    from drowsyfusion.experiments.compare_fusers import run_compare_fusers
    from drowsyfusion.experiments.labelled import run_labelled
    from drowsyfusion.experiments.report import run_sensitivity, run_subsets, run_weights, run_windows
    from drowsyfusion.experiments.robustness import run_robustness
    return {"feature_analysis": run_feature_analysis, "subsets": run_subsets, "weights": run_weights,
            "windows": run_windows, "sensitivity": run_sensitivity,
            "compare_fusers": run_compare_fusers, "robustness": run_robustness, "checks": run_checks,
            "labelled": run_labelled}


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    for key in ("name", "kind", "output"):
        if key not in config:
            raise ValueError(f"{path}: missing required key {key!r}")
    return config


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _source_clean() -> bool | None:
    """True if `src/` and `experiments/` have no uncommitted changes, i.e.
    `repository_commit` alone reproduces the outputs."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", "src", "experiments"], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.strip() == ""


def check_recordings(dataset: str) -> None:
    """Refuse to compute from nothing or from a part: the outputs in the
    repository would be replaced by numbers of other recordings."""
    from drowsyfusion.extract import cache_path

    recordings = get_dataset(dataset).recordings()
    if dataset == "baseline":
        expected = {p.name.removesuffix(".truth.json") for p in (BASELINE_ROOT / "recordings").glob("*.truth.json")}
        missing = expected - {r.id for r in recordings}
        if missing:
            raise MissingData(f"{len(missing)} of {len(expected)} videos are missing in {BASELINE_ROOT / 'recordings'}. "
                              "They show a person and are not part of the repository; without them the results can be read, "
                              "not recomputed.")
    if not recordings:
        raise MissingData(f"no recordings in dataset {dataset!r}; `python -m drowsyfusion datasets` shows what is present")
    if not all(cache_path(r).is_file() for r in recordings):
        raise MissingData(f"features are not extracted yet; run `python -m drowsyfusion extract --dataset {dataset}` first")


def run(path: Path) -> dict[str, Any]:
    config = load_config(path)
    kinds = _kinds()
    if config["kind"] not in kinds:
        raise ValueError(f"unknown experiment kind {config['kind']!r}; known: {sorted(kinds)}")
    out = (REPO_ROOT / config["output"]).resolve()
    if REPO_ROOT.resolve() not in out.parents:
        raise ValueError(f"output {config['output']!r} is outside the repository")
    if config["kind"] != "labelled":  # checks its data itself
        check_recordings(config["dataset"])
    summary = kinds[config["kind"]](config, out)
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False)
    provenance = {
        "config_path": path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        if REPO_ROOT.resolve() in path.resolve().parents else str(path),
        "config_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "config": config,
        "repository_commit": _git_commit(),
        "source_clean": _source_clean(),
        "baseline_commit": "a6aeaa8",
        "versions": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")},
        "summary": summary,
    }
    (out / "run.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
