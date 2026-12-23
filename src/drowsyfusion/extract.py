"""Run each recording through the frozen baseline once and cache it per frame.

The run is the one `baseline/scripts/step13_evaluation.py` performs —
`Settings.load()`, guided calibration armed before the first frame, media-time
clock — so every cached number is a number the baseline itself produces.

Two things are recorded beyond `Metrics`, because later stages need to
recompute features over *other* windows than the baseline's and `Metrics`
does not say which frames were fed where:

- `perclos_fed` / `perclos_closed`: exactly what the pipeline handed to its
  `PerclosCalculator` (`closed=None` for an invalid frame is stored as NaN).
- `blink_fed`: whether the blink state machine saw this frame. Its first fed
  frame starts the blink-rate clock.

Both are captured by wrapping the pipeline's own calculator instances; the
baseline code is not modified.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import blinkdetect
from blinkdetect.camera import VideoFileSource, frame_clock, stamp
from blinkdetect.config import Settings
from blinkdetect.fatigue import FEATURES
from blinkdetect.pipeline import BlinkPipeline, Metrics

from drowsyfusion import BASELINE_COMMIT
from drowsyfusion.datasets import DATA_ROOT, Recording

CACHE_VERSION = 1
"""Bump when the column set or its meaning changes; every cache goes stale."""

META_KEY = b"drowsyfusion"
CACHE_ROOT = DATA_ROOT / "cache"


def settings_hash(settings: Settings) -> str:
    text = json.dumps(settings.to_dict(), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


AUTOMATIC_CALIBRATION_S = 60.0


def settings_for(recording: Recording, settings: Settings) -> Settings:
    """The baseline's settings, adapted to how the recording was calibrated.

    Without prompts the eyes calibrate over the first minute, long enough for
    several spontaneous blinks. The mouth phases of the guided calibration
    still elapse, but whatever the mouth does then was not asked for, so its
    result is refused and the baseline's fixed yawn threshold stays in force.
    """
    if recording.calibration == "guided":
        return settings
    return replace(settings,
                   signal=replace(settings.signal, calibration_seconds=AUTOMATIC_CALIBRATION_S),
                   calibration=replace(settings.calibration, min_mouth_separation=1e6))


def cache_path(recording: Recording, root: Path = CACHE_ROOT) -> Path:
    return recording.cache or root / recording.dataset / f"{recording.id}.parquet"


def source_signature(video: Path) -> dict[str, int]:
    stat = video.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def expected_key(recording: Recording, settings: Settings) -> dict[str, Any]:
    return {
        "cache_version": CACHE_VERSION,
        "baseline_commit": BASELINE_COMMIT,
        "blinkdetect_version": blinkdetect.__version__,
        "settings_hash": settings_hash(settings),
        "source": source_signature(recording.video),
    }


def read_meta(path: Path) -> dict[str, Any] | None:
    try:
        raw = pq.read_schema(path).metadata or {}
    except (OSError, pa.ArrowInvalid):
        return None
    payload = raw.get(META_KEY)
    return None if payload is None else json.loads(payload)


def is_fresh(recording: Recording, settings: Settings, root: Path = CACHE_ROOT) -> bool:
    meta = read_meta(cache_path(recording, root))
    if meta is None:
        return False
    if meta.get("live"):  # measured live; there is nothing to extract again
        return True
    expected = expected_key(recording, settings_for(recording, settings))
    return {k: meta.get(k) for k in expected} == expected


class _Tap:
    """Records what the pipeline feeds its PERCLOS calculator and blink FSM."""

    def __init__(self, pipeline: BlinkPipeline) -> None:
        self.perclos: tuple[bool, float] = (False, math.nan)
        self.blink_fed = False
        perclos, blinks = pipeline._perclos, pipeline._blinks
        perclos_update, blink_update = perclos.update, blinks.update

        def tap_perclos(timestamp: float, closed: bool | None) -> None:
            self.perclos = (True, math.nan if closed is None else float(bool(closed)))
            perclos_update(timestamp, closed)

        def tap_blinks(ear: float, timestamp: float) -> Any:
            self.blink_fed = True
            return blink_update(ear, timestamp)

        perclos.update = tap_perclos  # type: ignore[method-assign]
        blinks.update = tap_blinks  # type: ignore[method-assign]

    def take(self) -> tuple[bool, float, bool]:
        fed, closed = self.perclos
        blink_fed = self.blink_fed
        self.perclos, self.blink_fed = (False, math.nan), False
        return fed, closed, blink_fed


def _opt(value: float | None) -> float:
    return math.nan if value is None else float(value)


def metrics_row(m: Metrics, tap: tuple[bool, float, bool]) -> dict[str, Any]:
    perclos_fed, perclos_closed, blink_fed = tap
    blink = m.blink_event
    is_blink = blink is not None and blink.is_blink
    is_long = blink is not None and not blink.is_blink
    row: dict[str, Any] = {
        "t": m.timestamp,
        "frame": m.frame_index,
        "face_detected": m.face_detected,
        "face_count": m.face_count,
        "bridged": m.bridged,
        "frame_valid": m.frame_valid,
        "pose_valid": m.pose_valid,
        "mouth_ok": (m.face_detected or m.bridged) and m.mar is not None,
        "pose_ok": (m.face_detected or m.bridged) and m.pose is not None,
        "ear_left": _opt(m.ear_left),
        "ear_right": _opt(m.ear_right),
        "ear_mean": _opt(m.ear_mean),
        "openness": _opt(m.openness),
        "eye_state": m.eye_state.name,
        "is_closed": m.is_closed,
        "closure_ms": m.closure_ms,
        "yaw": _opt(m.pose.yaw if m.pose else None),
        "pitch": _opt(m.pose.pitch if m.pose else None),
        "roll": _opt(m.pose.roll if m.pose else None),
        "dpitch": _opt(m.dpitch),
        "dyaw": _opt(m.dyaw),
        "posture": m.posture.name,
        "mar": _opt(m.mar),
        "mouth_state": m.mouth_state.name,
        "blink_end": is_blink,
        "long_closure_end": is_long,
        "closure_start": _opt(blink.start if blink else None),
        "closure_stop": _opt(blink.end if blink else None),
        "closure_duration_ms": _opt(blink.duration_ms if blink else None),
        "closure_min_ear": _opt(blink.min_ear if blink else None),
        "long_closure_warning": m.long_closure_warning,
        "yawn_end": m.yawn_event is not None,
        "yawn_start": _opt(m.yawn_event.start if m.yawn_event else None),
        "yawn_duration_ms": _opt(m.yawn_event.duration_ms if m.yawn_event else None),
        "yawn_max_mar": _opt(m.yawn_event.max_mar if m.yawn_event else None),
        "head_drop_end": m.head_drop_event is not None,
        "head_drop_start": _opt(m.head_drop_event.start if m.head_drop_event else None),
        "head_drop_duration_ms": _opt(m.head_drop_event.duration_ms if m.head_drop_event else None),
        "head_drop_max_pitch": _opt(m.head_drop_event.max_pitch_deg if m.head_drop_event else None),
        "blinks_per_minute": m.blinks_per_minute,
        "perclos_pct": _opt(m.perclos.percent),
        "perclos_validity": m.perclos.validity,
        "perclos_fed": perclos_fed,
        "perclos_closed": perclos_closed,
        "blink_fed": blink_fed,
        "calibrated": m.calibrated,
        "calibrating": m.calibrating,
        "calibration_phase": None if m.calibration_phase is None else m.calibration_phase.name,
        "baseline_index": _opt(m.fatigue.index),
        "baseline_level": m.fatigue.level.value,
        "baseline_override": m.fatigue.override is not None,
    }
    components = {c.name: c for c in m.fatigue.components}
    for name in FEATURES:
        c = components.get(name)
        row[f"bl_raw_{name}"] = _opt(c.raw_value if c else None)
        row[f"bl_sub_{name}"] = _opt(c.sub_score if c else None)
        row[f"bl_avail_{name}"] = bool(c.available) if c else False
    return row


@dataclass(frozen=True)
class ExtractResult:
    recording: str
    path: Path
    frames: int
    seconds: float
    skipped: bool


def extract(recording: Recording, settings: Settings | None = None, root: Path = CACHE_ROOT,
            force: bool = False) -> ExtractResult:
    """Extract one recording into its Parquet cache (no-op when fresh)."""
    cfg = settings if settings is not None else Settings.load()
    path = cache_path(recording, root)
    # A live measurement is the original; a video of it could only make it worse.
    if (read_meta(path) or {}).get("live") or (not force and is_fresh(recording, cfg, root)):
        frames = pq.read_metadata(path).num_rows
        return ExtractResult(recording.key, path, frames, 0.0, True)
    cfg = settings_for(recording, cfg)
    started = time.perf_counter()
    rows = []
    with VideoFileSource.open(recording.video) as source, BlinkPipeline(cfg) as pipeline:
        tap = _Tap(pipeline)
        pipeline.start_calibration()
        clock = frame_clock(source)
        fps, frame_count = source.container_fps, source.frame_count
        while (raw := source.read()) is not None:
            m = pipeline.process(stamp(raw, clock))
            rows.append(metrics_row(m, tap.take()))
        thresholds = pipeline.thresholds
        calibration = {"ear_open": thresholds.ear_open, "ear_closed": thresholds.ear_closed,
                       "calibrated": thresholds.calibrated, "kind": recording.calibration,
                       "eyes_fallback": pipeline.personal.eyes_fallback,
                       "pose_fallback": pipeline.personal.neutral.fallback}
    frame = pd.DataFrame(rows)
    meta = expected_key(recording, cfg) | {
        "recording": recording.id, "dataset": recording.dataset, "subject": recording.subject,
        "scenario": recording.scenario, "label_kind": recording.label_kind,
        "video": recording.video.name, "fps": fps, "frame_count": frame_count,
        "calibration": calibration, "settings": cfg.to_dict(),
        "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), META_KEY: json.dumps(meta)})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)
    return ExtractResult(recording.key, path, len(frame), time.perf_counter() - started, False)


def load_cache(recording: Recording, root: Path = CACHE_ROOT) -> pd.DataFrame:
    path = cache_path(recording, root)
    if not path.is_file():
        raise FileNotFoundError(f"no cache for {recording.key}; run `python -m drowsyfusion extract`")
    frame = pd.read_parquet(path)
    frame.attrs["meta"] = read_meta(path)
    return frame


def _extract_job(recording: Recording, root: Path, force: bool) -> ExtractResult:
    return extract(recording, root=root, force=force)


def extract_all(recordings: list[Recording], jobs: int = 1, root: Path = CACHE_ROOT, force: bool = False,
                progress: Callable[[ExtractResult], None] | None = None) -> list[ExtractResult]:
    """Extract many recordings, in parallel processes when `jobs > 1`.

    Freshness is checked here first, so a run with nothing to do starts no
    worker process (each would load MediaPipe for nothing).
    """
    results = []
    if not force:
        settings = Settings.load()
        stale = []
        for recording in recordings:
            if is_fresh(recording, settings, root):
                result = ExtractResult(recording.key, cache_path(recording, root),
                                       pq.read_metadata(cache_path(recording, root)).num_rows, 0.0, True)
                results.append(result)
                if progress:
                    progress(result)
            else:
                stale.append(recording)
        recordings = stale
    jobs = min(jobs, max(1, len(recordings)))
    if jobs <= 1:
        for recording in recordings:
            result = extract(recording, root=root, force=force)
            results.append(result)
            if progress:
                progress(result)
        return sorted(results, key=lambda r: r.recording)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_extract_job, r, root, force) for r in recordings]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            if progress:
                progress(result)
    return sorted(results, key=lambda r: r.recording)


def event_times(frame: pd.DataFrame, column: str) -> np.ndarray:
    """Emission times of the events flagged in `column`."""
    return frame.loc[frame[column].to_numpy(bool), "t"].to_numpy(float)
