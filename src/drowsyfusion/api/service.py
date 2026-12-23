"""What the routes do, without any HTTP: look things up, call
`drowsyfusion`, shape the answer. Errors are `ApiError`s with a code and a
sentence in both languages."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import pandas as pd

from blinkdetect.i18n import Translator

from drowsyfusion import sessions
from drowsyfusion.api import models as m
from drowsyfusion.datasets import DATA_ROOT, REPO_ROOT, Recording, dataset_names, get_dataset, iter_recordings
from drowsyfusion.evaluation.metrics import ALERT_SCENARIOS
from drowsyfusion.experiments.engine import effective_fuser, make_run
from drowsyfusion.external import DatasetError
from drowsyfusion.extract import cache_path, load_cache, read_meta
from drowsyfusion.fusion.base import LEVELS, YELLOW, RED, FusionSeries, LevelMap, batch_from_cache, literature_anchors, literature_weights
from drowsyfusion.fusion.normalise import NORMALISERS, PercentileNormaliser, ZScoreNormaliser
from drowsyfusion.fusion.registry import CATALOGUE, Reference, build_fuser, fit_fuser, needs_fit
from drowsyfusion.truth import load_truth
from drowsyfusion.windows import CORE_FEATURES, WindowSpec

EXPERIMENTS = REPO_ROOT / "experiments"
PREVIEWS = DATA_ROOT / "preview"
MAX_ROWS = 2000
"""Tables longer than this are not sent to the browser."""

MESSAGES: dict[str, tuple[str, str]] = {
    "dataset.config": ("Der Ordner in „config/datasets.json“ passt nicht: {detail}", "The folder in “config/datasets.json” does not fit: {detail}"),
    "dataset.unknown": ("Den Datensatz „{name}“ gibt es nicht.", "There is no dataset “{name}”."),
    "recording.unknown": ("Die Aufnahme „{name}“ gibt es nicht.", "There is no recording “{name}”."),
    "recording.no_cache": ("Für „{name}“ fehlen die Merkmale. Bitte „python -m drowsyfusion extract --dataset {dataset}“ ausführen.",
                           "The features of “{name}” are missing. Please run “python -m drowsyfusion extract --dataset {dataset}”."),
    "recording.no_video": ("Zu „{name}“ gibt es kein Video.", "There is no video for “{name}”."),
    "field.unknown": ("Unbekanntes Feld: {name}.", "Unknown field: {name}."),
    "video.failed": ("Das Video lässt sich nicht für den Browser umwandeln.", "The video cannot be converted for the browser."),
    "fuser.invalid": ("Diese Einstellung ist nicht gültig: {detail}", "This setting is not valid: {detail}"),
    "fuser.needs_labels": ("Überwachte Verfahren brauchen Müdigkeitslabels, die noch nicht vorliegen.",
                           "Supervised approaches need drowsiness labels, which do not exist yet."),
    "fuser.no_references": ("Dieses Verfahren braucht die Referenzaufnahmen des Datensatzes „baseline“. Sie fehlen auf diesem Computer.",
                            "This approach needs the reference recordings of the dataset “baseline”. They are missing on this computer."),
    "fuser.other_person": ("Eine persönliche Normierung braucht wache Aufnahmen derselben Person. Im Labor gibt es sie nur für den Datensatz „baseline“.",
                           "A personal normalisation needs alert recordings of the same person. The lab only has them for the dataset “baseline”."),
    "experiment.unknown": ("Das Experiment „{name}“ gibt es nicht.", "There is no experiment “{name}”."),
    "experiment.no_results": ("„{name}“ wurde noch nicht ausgeführt.", "“{name}” has not been run yet."),
    "experiment.no_figure": ("Diese Abbildung gibt es nicht.", "There is no such figure."),
    "job.unknown": ("Diesen Lauf gibt es nicht.", "There is no such run."),
    "job.busy": ("Es läuft schon ein Experiment. Bitte warten Sie, bis es fertig ist.", "An experiment is already running. Please wait until it is done."),
    "live.failed": ("Die Messung wurde wegen eines Fehlers beendet: {detail}", "The measurement stopped because of an error: {detail}"),
    "live.source": ("Bitte eine Kamera oder eine Aufnahme wählen.", "Please choose a camera or a recording."),
    "live.not_running": ("Es läuft keine Messung.", "No measurement is running."),
    "live.not_recording": ("Es läuft keine Aufzeichnung.", "No recording is running."),
    "live.recording": ("Es läuft schon eine Aufzeichnung.", "A recording is already running."),
    "live.consent": ("Ohne bestätigte Einwilligung wird nichts aufgezeichnet.", "Nothing is recorded without confirmed consent."),
    "live.participant": ("Das Kürzel darf 1 bis 16 Buchstaben, Ziffern, „-“ oder „_“ haben.", "The pseudonym may have 1 to 16 letters, digits, “-” or “_”."),
    "live.command": ("Der Befehl ist nicht gültig: {detail}", "The command is not valid: {detail}"),
    "camera.lost": ("Die Kamera {index} liefert keine Bilder mehr.", "Camera {index} stopped delivering images."),
    "session.unknown": ("Diese Sitzung gibt es nicht.", "There is no such session."),
    "session.busy": ("Eine Datei der Sitzung ist noch geöffnet. Bitte das Video schließen und noch einmal löschen.",
                     "A file of the session is still open. Please close the video and delete again."),
    "session.not_saved": ("Die Aufzeichnung konnte nicht gespeichert werden (Speicherplatz prüfen). Bereits geschriebene Teile werden beim nächsten "
                          "Start wiederhergestellt. {detail}",
                          "The recording could not be saved (check the free disk space). Parts already written are restored at the next start. {detail}"),
    "session.active": ("Diese Sitzung wird gerade aufgezeichnet.", "This session is being recorded."),
}


class ApiError(Exception):
    def __init__(self, status: int, code: str, **params: Any) -> None:
        super().__init__(code)
        self.status, self.detail = status, message(code, params)


def message(code: str, params: Mapping[str, Any] | None = None) -> m.ErrorDetail:
    """A code of ours or of the baseline's catalogue, in both languages."""
    params = dict(params or {})
    if code in MESSAGES:
        de, en = (text.format_map(_Default(params)) for text in MESSAGES[code])
    else:
        de, en = Translator("de")(code, **params), Translator("en")(code, **params)
    return m.ErrorDetail(code=code, message_de=de, message_en=en)


class _Default(dict):
    def __missing__(self, key: str) -> str:
        return ""


def nullable(x: np.ndarray, digits: int = 4) -> list[float | None]:
    return [None if not math.isfinite(v) else round(float(v), digits) for v in np.asarray(x, float)]


# --------------------------------------------------------------- recordings
def find(dataset: str, recording: str) -> Recording:
    """Ids are only ever compared with known ones, never used as a path."""
    if dataset not in dataset_names():
        raise ApiError(404, "dataset.unknown", name=dataset)
    for r in iter_recordings(dataset, [recording]):
        return r
    raise ApiError(404, "recording.unknown", name=recording)


@lru_cache(maxsize=48)
def _cached(path: str, mtime_ns: int, recording: Recording) -> pd.DataFrame:
    return load_cache(recording)


def cache_of(recording: Recording) -> pd.DataFrame:
    path = cache_path(recording)
    if not path.is_file():
        raise ApiError(409, "recording.no_cache", name=recording.id, dataset=recording.dataset)
    return _cached(str(path), path.stat().st_mtime_ns, recording)


def datasets() -> list[m.DatasetInfo]:
    out = []
    for name in dataset_names():
        try:
            recs = get_dataset(name).recordings()
        except DatasetError:
            recs = []  # one wrong folder must not hide the others; `recordings` names the reason
        out.append(m.DatasetInfo(name=name, recordings=len(recs), cached=sum(cache_path(r).is_file() for r in recs),
                                 label_kind=recs[0].label_kind if recs else None))
    return out


@lru_cache(maxsize=4096)
def _extent(path: str, mtime_ns: int) -> tuple[float, int]:
    t = pd.read_parquet(path, columns=["t"])["t"]
    return float(t.iloc[-1] - t.iloc[0]), len(t)


def recordings(dataset: str) -> list[m.RecordingInfo]:
    if dataset not in dataset_names():
        raise ApiError(404, "dataset.unknown", name=dataset)
    out = []
    for r in get_dataset(dataset).recordings():
        path = cache_path(r)
        cached = path.is_file()
        duration, frames = _extent(str(path), path.stat().st_mtime_ns) if cached else (None, None)
        out.append(m.RecordingInfo(id=r.id, dataset=r.dataset, subject=r.subject, scenario=r.scenario, label_kind=r.label_kind, duration_s=duration,
                                   frames=frames, has_video=r.video.is_file(), has_truth=r.truth is not None, cached=cached))
    return out


SERIES_FIELDS = ("ear_mean", "ear_left", "ear_right", "openness", "mar", "dpitch", "dyaw", "perclos_pct", "blinks_per_minute", "baseline_index")


def series(dataset: str, recording: str, fields: Sequence[str], step_s: float) -> m.SeriesResponse:
    """Down-sampled per-frame signals plus the six features (`f_<name>`).

    Signals are reduced to the mean of each step, except the openness signals,
    which keep the minimum: a blink must not disappear by averaging."""
    r = find(dataset, recording)
    cache = cache_of(r)
    features = [f"f_{n}" for n in CORE_FEATURES]
    unknown = [f for f in fields if f not in SERIES_FIELDS and f not in features]
    if unknown:
        raise ApiError(422, "field.unknown", name=", ".join(unknown))
    t = cache["t"].to_numpy(float)
    bins = np.floor((t - t[0]) / step_s + 1e-9).astype(int)
    grouped = cache.groupby(bins, sort=True)
    values: dict[str, list[float | None]] = {}
    for f in fields:
        if f in SERIES_FIELDS:
            g = grouped[f]
            values[f] = nullable((g.min() if f in ("ear_mean", "ear_left", "ear_right", "openness") else g.mean()).to_numpy())
    if any(f in features for f in fields):
        batch = batch_from_cache(cache, step_s=step_s)
        k = np.floor((batch.t - t[0]) / step_s + 1e-9).astype(int)
        _, first = np.unique(k, return_index=True)
        for j, n in enumerate(CORE_FEATURES):
            if f"f_{n}" in fields:
                values[f"f_{n}"] = nullable(np.where(batch.in_segment, batch.values[:, j], np.nan)[first])
    return m.SeriesResponse(recording=r.id, step_s=step_s, t=[round(float(v), 3) for v in grouped["t"].min()], fields=values,
                            in_segment=(~grouped["calibrating"].any()).tolist())


def truth(dataset: str, recording: str) -> m.TruthResponse:
    r = find(dataset, recording)
    known = load_truth(r)
    intervals, annotated = [], []
    if known is not None:
        annotated.append("blink")
        for kind in ("long_closure", "yawn", "head_drop"):
            events = known.events(kind)
            if events is not None:
                annotated.append(kind)
                intervals += [m.Interval(kind=kind, start=a, end=b) for a, b in events]
    detected = []
    if cache_path(r).is_file():
        cache = cache_of(r)
        for kind, flag, start in (("blink", "blink_end", "closure_start"), ("long_closure", "long_closure_end", "closure_start"),
                                  ("yawn", "yawn_end", "yawn_start"), ("head_drop", "head_drop_end", "head_drop_start")):
            rows = cache.loc[cache[flag].to_numpy(bool), ["t", start]].to_numpy(float)
            detected += [m.Interval(kind=kind, start=float(a), end=float(e)) for e, a in rows]
    return m.TruthResponse(recording=r.id, annotated=annotated, blinks=list(known.blinks) if known else [], intervals=intervals,
                           detected=detected, kss=[m.KssReport(**k) for k in sessions.kss_reports(r)])


# -------------------------------------------------------------------- video
_video_lock = threading.Lock()
_BROWSER_CODECS = {"h264", "avc1", "H264", "AVC1"}


def _codec(path: Path) -> str:
    capture = cv2.VideoCapture(str(path))
    try:
        return int(capture.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("latin-1")
    finally:
        capture.release()


def browser_video(dataset: str, recording: str) -> Path:
    """A file the browser can play. The baseline clips are MPEG-4 Part 2,
    which no browser decodes; they are converted once into `data/preview/`."""
    r = find(dataset, recording)
    if not r.video.is_file():
        raise ApiError(404, "recording.no_video", name=r.id)
    if _codec(r.video) in _BROWSER_CODECS:
        return r.video
    stat = r.video.stat()
    tag = hashlib.sha256(f"{r.key}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:12]
    target = PREVIEWS / r.dataset / f"{r.id}-{tag}.mp4"
    with _video_lock:
        if not target.is_file():
            _transcode(r.video, target)
    return target


def delete_session(session: str) -> None:
    """The session and every converted copy of its video."""
    for copy in (PREVIEWS / "own").glob(f"{session}-*.mp4") if sessions.SESSION_ID.fullmatch(session) else ():
        copy.unlink()
    sessions.delete_session(session)


def _transcode(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.stem + ".tmp.mp4")
    capture = cv2.VideoCapture(str(source))
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(tmp), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1"), capture.get(cv2.CAP_PROP_FPS) or 30.0, size)
    try:
        if not capture.isOpened() or not writer.isOpened():
            raise ApiError(500, "video.failed")
        while True:
            ok, image = capture.read()
            if not ok:
                break
            writer.write(image)
    finally:
        capture.release()
        writer.release()
    tmp.replace(target)


# ------------------------------------------------------------------- fusion
def fusers() -> m.FusersResponse:
    weights, anchors, levels = literature_weights(), literature_anchors(), LevelMap()
    spec = vars(WindowSpec.baseline())
    return m.FusersResponse(
        fusers=[m.FuserInfoModel(type=i.type, label_de=i.label_de, label_en=i.label_en, summary_de=i.summary_de, summary_en=i.summary_en,
                                 params=[m.ParamInfo(**p) for p in i.params], needs_reference=i.needs_reference, available=not i.needs_labels)
                for i in CATALOGUE],
        features=[m.FeatureInfo(name=n, weight=weights[n], normal=anchors[n][0], severe=anchors[n][1]) for n in CORE_FEATURES],
        windows=[m.WindowInfo(name=k, default=v, min=10, max=600) for k, v in spec.items()], normalisers=list(NORMALISERS),
        yellow_from=levels.yellow_from, red_from=levels.red_from, hysteresis=levels.hysteresis)


_reference_lock = threading.Lock()


@lru_cache(maxsize=8)
def _references(windows: tuple[tuple[str, float], ...], step_s: float) -> tuple[Reference, ...]:
    return tuple(Reference(r.id, batch_from_cache(cache_of(r), WindowSpec(**dict(windows)), step_s), r.scenario in ALERT_SCENARIOS,
                           r.scenario not in ALERT_SCENARIOS) for r in iter_recordings("baseline") if cache_path(r).is_file())


def references(windows: Mapping[str, float] | None = None) -> list[Reference]:
    """The baseline recordings, for fitted normalisers and correlations."""
    spec = dict(windows) if windows else vars(WindowSpec.baseline())
    with _reference_lock:
        return list(_references(tuple(sorted(spec.items())), 1.0))


def check_fuser(config: Mapping[str, Any]) -> None:
    if any(i.type == config["type"] and i.needs_labels for i in CATALOGUE):
        raise ApiError(409, "fuser.needs_labels")
    try:
        build_fuser(config)
    except ValueError as e:
        raise ApiError(422, "fuser.invalid", detail=str(e)) from None


def _series_model(name: str, s: FusionSeries) -> m.FusedSeries:
    return m.FusedSeries(name=name, index=nullable(s.index, 3), confidence=[round(float(v), 4) for v in s.confidence],
                         level=[LEVELS[int(v)] for v in s.level], override=s.override.tolist(),
                         contributions={n: nullable(s.contributions[:, j], 3) for j, n in enumerate(s.features)})


def _summary(s: FusionSeries, base: FusionSeries, inside: np.ndarray) -> m.FuseSummary:
    known = np.isfinite(s.index) & inside
    x, level = s.index[known], s.index_level[known]
    both = known & np.isfinite(base.index)

    def f(v: float) -> float | None:
        return round(float(v), 4) if x.size else None
    return m.FuseSummary(
        scored_share=round(float(known.sum() / max(1, inside.sum())), 4), median=f(np.median(x)) if x.size else None,
        p90=f(np.percentile(x, 90)) if x.size else None, share_yellow=f((level >= YELLOW).mean()) if x.size else None,
        share_red=f((level == RED).mean()) if x.size else None,
        mean_abs_difference=round(float(np.abs(s.index[both] - base.index[both]).mean()), 4) if both.any() else None)


def fuse(request: m.FuseRequest) -> m.FuseResponse:
    started = time.perf_counter()
    r = find(request.dataset, request.recording)
    cache = cache_of(r)
    config = request.fuser.config()
    check_fuser(config)
    try:
        run = make_run(config, request.windows)
        fuser = build_fuser(effective_fuser(run))
    except ValueError as e:
        raise ApiError(422, "fuser.invalid", detail=str(e)) from None
    fitted_on = 0
    if needs_fit(fuser):
        if request.dataset != "baseline" and isinstance(fuser.normaliser, (ZScoreNormaliser, PercentileNormaliser)):
            raise ApiError(409, "fuser.other_person")
        refs = [x for x in references(run["windows"]) if request.dataset != "baseline" or x.recording != r.id]
        if not refs:
            raise ApiError(409, "fuser.no_references")
        fuser, fitted_on = fit_fuser(fuser, refs), len(refs)
    batch = batch_from_cache(cache, WindowSpec(**run["windows"]), request.step_s)
    standard = batch if run["windows"] == vars(WindowSpec.baseline()) else batch_from_cache(cache, step_s=request.step_s)
    result, base = fuser.run(batch), build_fuser({"type": "linear"}).run(standard)
    return m.FuseResponse(
        recording=r.id, t=[round(float(v), 3) for v in batch.t], result=_series_model(config["name"], result), baseline=_series_model("baseline", base),
        summary=_summary(result, base, batch.in_segment), baseline_summary=_summary(base, base, batch.in_segment), monotone=fuser.monotone,
        fitted_on=fitted_on, elapsed_ms=round(1000 * (time.perf_counter() - started), 1))


# -------------------------------------------------------------- experiments
def _config(experiment: str) -> tuple[Path, dict[str, Any]]:
    for path in sorted(EXPERIMENTS.glob("*.json")):
        if path.stem == experiment:
            return path, json.loads(path.read_text(encoding="utf-8"))
    raise ApiError(404, "experiment.unknown", name=experiment)


def _info(path: Path, config: dict[str, Any]) -> m.ExperimentInfo:
    out = REPO_ROOT / config["output"]
    status = "missing"
    if (out / "run.json").is_file():
        stored = json.loads((out / "run.json").read_text(encoding="utf-8"))
        canonical = json.dumps(config, sort_keys=True, ensure_ascii=False)
        status = "done" if stored["config_sha256"] == hashlib.sha256(canonical.encode("utf-8")).hexdigest() else "outdated"
    return m.ExperimentInfo(id=path.stem, kind=config["kind"], description=config.get("description", ""), truth=config.get("truth", ""), status=status,
                            tables=sorted(p.stem for p in out.glob("*.csv")), figures=sorted(p.stem for p in out.glob("*.png")))


def experiments() -> list[m.ExperimentInfo]:
    return [_info(p, json.loads(p.read_text(encoding="utf-8"))) for p in sorted(EXPERIMENTS.glob("*.json"))]


def _cell(text: str) -> float | str | bool | None:
    if text == "":
        return None
    if text in ("True", "False"):
        return text == "True"
    try:
        value = float(text)
    except ValueError:
        return text
    return value if math.isfinite(value) else None


def table(path: Path, limit: int = MAX_ROWS) -> m.Table:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        columns = next(reader)
        rows = [[_cell(c) for c in row] for _, row in zip(range(limit), reader)]
    return m.Table(name=path.stem, columns=columns, rows=rows)


def results(experiment: str) -> m.ExperimentResults:
    path, config = _config(experiment)
    info = _info(path, config)
    out = REPO_ROOT / config["output"]
    if info.status == "missing":
        raise ApiError(409, "experiment.no_results", name=experiment)
    text = (out / "findings.md").read_text(encoding="utf-8") if (out / "findings.md").is_file() else ""
    return m.ExperimentResults(info=info, config=config, summary=json.loads((out / "run.json").read_text(encoding="utf-8"))["summary"],
                               findings=[line[2:] for line in text.splitlines() if line.startswith("- ")], tables=[table(out / f"{t}.csv") for t in info.tables])


def figure(experiment: str, name: str, suffix: str) -> Path:
    _, config = _config(experiment)
    for path in (REPO_ROOT / config["output"]).glob(f"*.{suffix}"):
        if path.stem == name:
            return path
    raise ApiError(404, "experiment.no_figure")


def evaluation_summary() -> m.EvaluationSummary:
    compare, robust = (REPO_ROOT / "thesis" / "generated" / "05" / d for d in ("compare", "robustness"))
    if not (compare / "comparison.csv").is_file():
        return m.EvaluationSummary(available=False)

    def get(path: Path) -> m.Table | None:
        return table(path) if path.is_file() else None
    return m.EvaluationSummary(
        available=True, systems=get(compare / "comparison.csv"), friedman=get(compare / "friedman.csv"), wilcoxon=get(compare / "wilcoxon.csv"),
        response=get(compare / "response.csv"), monotonicity=get(compare / "monotonicity.csv"), robustness=get(robust / "robustness.csv"),
        robustness_friedman=get(robust / "friedman.csv"), robustness_summary=get(robust / "summary.csv"), criteria=get(robust / "criteria.csv"))


class Jobs:
    """Experiment runs as child processes, one at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def start(self, experiment: str) -> m.JobInfo:
        path, _ = _config(experiment)
        with self._lock:
            if any(j["state"] == "running" for j in self._jobs.values()):
                raise ApiError(409, "job.busy")
            job_id = uuid.uuid4().hex[:12]
            process = subprocess.Popen(self.command(path), cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                       encoding="utf-8", errors="replace")
            job = self._jobs[job_id] = {"id": job_id, "experiment": experiment, "state": "running", "lines": [], "process": process}
        threading.Thread(target=self._follow, args=(job,), daemon=True).start()
        return self.get(job_id)

    def command(self, path: Path) -> list[str]:
        return [sys.executable, "-u", "-m", "drowsyfusion", "run", str(path)]

    def _follow(self, job: dict[str, Any]) -> None:
        for line in job["process"].stdout:
            text = re.sub(r"\s+$", "", line)
            if text:
                job["lines"].append(text)
        code = job["process"].wait()
        if job["state"] == "running":
            job["state"] = "done" if code == 0 else "failed"

    def get(self, job_id: str) -> m.JobInfo:
        job = self._jobs.get(job_id)
        if job is None:
            raise ApiError(404, "job.unknown")
        return m.JobInfo(**{k: job[k] for k in ("id", "experiment", "state")}, lines=list(job["lines"]))

    def current(self) -> m.JobInfo | None:
        for job in reversed(list(self._jobs.values())):
            return self.get(job["id"])
        return None

    def shutdown(self) -> None:
        for job in self._jobs.values():
            if job["state"] == "running":
                job["state"] = "cancelled"
                job["process"].terminate()
