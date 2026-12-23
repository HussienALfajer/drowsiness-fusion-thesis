"""Live measurement: camera or recorded file -> baseline pipeline -> all fusers.

One background thread reads frames, runs the frozen `BlinkPipeline` and, twice
a second, evaluates every enabled fuser on the same moment. The features come
from `windows.core_features` on a rolling buffer of the very columns the
offline cache holds, so the live index and the offline index of the same
recording are the same numbers (tested on a recorded clip).

The thread never waits for a viewer. It overwrites one `LiveUpdate`
(latest frame wins); events carry ids, so a viewer that skips frames still
sees every event.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
import pandas as pd

from blinkdetect.camera import CameraSource, VideoFileSource, frame_clock, stamp
from blinkdetect.config import Settings
from blinkdetect.errors import LocalizedError
from blinkdetect.overlay import render_frame
from blinkdetect.pipeline import BlinkPipeline, Metrics

from drowsyfusion.extract import _Tap, metrics_row
from drowsyfusion.fusion.base import FeatureBatch, Fuser, FusionOutput, batch_from_cache
from drowsyfusion.fusion.registry import build_fuser, default_configs, fit_fuser, needs_fit
from drowsyfusion.sessions import SessionWriter
from drowsyfusion.windows import CORE_FEATURES, WindowSpec

log = logging.getLogger(__name__)

FUSE_EVERY_S = 0.5
HISTORY_S = 900.0
"""Rolling buffer. Three times the longest baseline window, so cutting older
frames off cannot change a feature."""
JPEG_QUALITY = 80
MAX_EVENTS = 100
MAX_HISTORY = 1200
OVERLAYS = ("none", "eyes", "mesh")
_COLUMNS = ("t", "frame", "calibrating", "frame_valid", "mouth_ok", "pose_ok", "perclos_fed", "perclos_closed", "blink_fed",
            "blink_end", "long_closure_end", "yawn_end", "head_drop_end", "closure_duration_ms", "closure_stop",
            "long_closure_warning")


class NoReferences(ValueError):
    """A fuser is fitted on recordings that are not on this computer."""


# ------------------------------------------------------------------ features
class OnlineFeatures:
    """The rolling part of the cache that the core features need."""

    def __init__(self, spec: WindowSpec | None = None) -> None:
        self.spec = spec
        self._rows: deque[tuple] = deque()
        self._warned = False

    def add(self, row: Mapping[str, Any]) -> None:
        self._rows.append(tuple(row[c] for c in _COLUMNS))
        self._warned |= bool(row["long_closure_warning"])
        while self._rows and row["t"] - self._rows[0][0] > HISTORY_S:
            self._rows.popleft()

    def current(self) -> FeatureBatch:
        """The feature vector of the newest frame, as a batch of one row."""
        frame = pd.DataFrame(list(self._rows), columns=list(_COLUMNS))
        full = batch_from_cache(frame, self.spec, step_s=1e9)
        last = slice(len(full) - 1, len(full))
        warning, self._warned = self._warned, False
        return FeatureBatch(full.t[last], full.values[last], full.coverage[last], np.array([warning]), full.valid_time[last],
                            full.in_segment[last], full.features)


# -------------------------------------------------------------------- output
@dataclass(frozen=True)
class LiveEvent:
    id: int
    t: float
    kind: str
    """blink, long_closure, yawn, head_drop, kss"""
    duration_ms: float | None = None
    value: int | None = None


@dataclass(frozen=True)
class Tick:
    """One evaluation of all fusers."""

    number: int
    t: float
    values: dict[str, float | None]
    coverage: dict[str, float]
    outputs: dict[str, FusionOutput]
    baseline_index: float | None
    baseline_level: str


@dataclass(frozen=True)
class LiveUpdate:
    seq: int
    state: str
    """idle, starting, running, ended, error"""
    source: str | None = None
    metrics: Metrics | None = None
    tick: Tick | None = None
    events: tuple[LiveEvent, ...] = ()
    jpeg: bytes | None = None
    size: tuple[int, int] | None = None
    fps: float = 0.0
    error: str | None = None
    """Key of the message catalogue, e.g. `camera.open_failed`."""
    error_params: Mapping[str, Any] = field(default_factory=dict)
    recording: Mapping[str, Any] | None = None
    unavailable: tuple[str, ...] = ()
    """Fusers left out because their reference recordings are missing."""


@dataclass(frozen=True)
class LiveSource:
    """`camera` with an index, or `file` with a path the server resolved."""

    kind: str
    index: int = 0
    path: Path | None = None
    label: str = ""
    speed: float = 1.0
    """Playback speed of a file; 0 = as fast as possible."""


# -------------------------------------------------------------------- engine
class LiveEngine:
    """Owns the capture thread. All public methods are safe from any thread."""

    def __init__(self, settings: Settings | None = None, references: Callable[[], Sequence[Any]] | None = None) -> None:
        self.settings = settings or Settings.load()
        self._references = references
        self._lock = threading.RLock()
        self._control = threading.RLock()
        """Held for the whole of a start or stop, never by the capture thread."""
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._listeners: set[Callable[[], None]] = set()
        self._latest = LiveUpdate(0, "idle")
        self._seq = 0
        self._overlay = "eyes"
        self._calibrate = False
        self._configs: list[dict[str, Any]] = default_configs()
        self._new_configs = False
        self._history: deque[Tick] = deque(maxlen=MAX_HISTORY)
        self._session: SessionWriter | None = None
        self._pending_events: list[tuple[str, int]] = []
        self._now = 0.0

    # ---------------------------------------------------------------- state
    @property
    def latest(self) -> LiveUpdate:
        return self._latest

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def recording(self) -> Mapping[str, Any] | None:
        """State of the running recording, never older than this call."""
        with self._lock:
            return self._session.status() if self._session else None

    @property
    def history(self) -> list[Tick]:
        with self._lock:
            return list(self._history)

    @property
    def configs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(c) for c in self._configs]

    @property
    def overlay(self) -> str:
        return self._overlay

    def subscribe(self, callback: Callable[[], None]) -> Callable[[], None]:
        """`callback` runs on the capture thread after every update; returns
        the function that unsubscribes."""
        with self._lock:
            self._listeners.add(callback)
        return lambda: self._listeners.discard(callback)

    def _publish(self, **values: Any) -> None:
        with self._lock:
            self._seq += 1
            session = self._session
            self._latest = replace(self._latest, seq=self._seq, recording=session.status() if session else None, **values)
            listeners = list(self._listeners)
        for callback in listeners:
            try:
                callback()
            except Exception:  # noqa: BLE001 - a broken viewer must not stop the measurement
                log.exception("live listener failed")

    # ------------------------------------------------------------- controls
    def start(self, source: LiveSource) -> None:
        with self._control:
            self.stop()
            with self._lock:
                self._stop = threading.Event()
                self._history.clear()
                self._calibrate = False
                self._pending_events.clear()
                self._latest = LiveUpdate(self._seq, "starting", source=source.label)
                self._thread = threading.Thread(target=self._run, args=(source, self._stop), name="live", daemon=True)
                self._publish()
                self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        with self._control:
            thread = self._thread
            if thread is not None and thread.is_alive():
                self._stop.set()
                # The worker takes `_lock` to publish, so it must be free here.
                thread.join(timeout)
                if thread.is_alive():
                    raise RuntimeError("the capture thread did not stop")
            self._thread = None
            self.stop_recording()
            if self._latest.state in ("starting", "running"):
                self._publish(state="idle", jpeg=None, metrics=None)

    def calibrate(self) -> None:
        self._calibrate = True

    def set_overlay(self, overlay: str) -> None:
        if overlay not in OVERLAYS:
            raise ValueError(f"unknown overlay {overlay!r}; known: {list(OVERLAYS)}")
        self._overlay = overlay

    def set_fusers(self, configs: Sequence[Mapping[str, Any]]) -> None:
        """Replace the parallel fusers; their temporal state starts anew."""
        names = [str(c.get("name", c.get("type"))) for c in configs]
        if not configs or len(set(names)) != len(names):
            raise ValueError("fusers need at least one config and unique names")
        for c in configs:
            self._fuser(c)
        with self._lock:
            self._configs = [dict(c) for c in configs]
            self._new_configs = True

    def _fuser(self, config: Mapping[str, Any]) -> Fuser:
        fuser = build_fuser(config)
        if needs_fit(fuser):
            if self._references is None:
                raise ValueError(f"{fuser.name} needs reference recordings")
            references = self._references()
            if not references:
                raise NoReferences(f"{fuser.name} needs the baseline recordings, which are missing or not extracted")
            fuser = fit_fuser(fuser, references)
        return fuser

    def _fusers(self, configs: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Fuser], tuple[str, ...]]:
        """The fusers by name and the names of those that cannot run here."""
        found, missing = {}, []
        for c in configs:
            name = str(c.get("name", c["type"]))
            try:
                found[name] = self._fuser(c)
            except NoReferences as e:
                log.warning("%s", e)
                missing.append(name)
        return found, tuple(missing)

    # ------------------------------------------------------------ recording
    def start_recording(self, session: SessionWriter) -> None:
        with self._lock:
            if not self.running:
                raise RuntimeError("start the measurement first")
            if self._session is not None:
                raise RuntimeError("a recording is already running")
            self._session = session

    def stop_recording(self) -> str | None:
        with self._lock:
            session, self._session = self._session, None
        if session is None:
            return None
        try:
            session.finish()
        finally:
            self._publish()
        return session.id

    def add_kss(self, value: int) -> float:
        """Store a self-report in the running recording; returns its time."""
        with self._lock:
            if self._session is None:
                raise RuntimeError("no recording is running")
            t = self._now
            self._session.add_kss(t, value)
            self._pending_events.append(("kss", value))
            return t

    # --------------------------------------------------------------- thread
    def _run(self, source: LiveSource, stop: threading.Event) -> None:
        try:
            self._measure(source, stop)
        except LocalizedError as e:
            self._publish(state="error", error=e.key, error_params=dict(e.params), jpeg=None)
        except Exception as e:  # noqa: BLE001 - shown to the user instead of a silent dead thread
            log.exception("live measurement failed")
            self._publish(state="error", error="live.failed", error_params={"detail": str(e)}, jpeg=None)
        finally:
            session = None
            with self._lock:
                if self._thread is threading.current_thread() or stop.is_set():
                    session, self._session = self._session, None
            if session is not None:
                try:
                    session.finish()
                    self._publish()
                except OSError as e:
                    log.exception("the recording could not be completed")
                    self._publish(state="error", error="session.not_saved", error_params={"detail": str(e)}, jpeg=None)

    def _measure(self, spec: LiveSource, stop: threading.Event) -> None:
        if spec.kind == "camera":
            opened: Any = CameraSource.open(replace(self.settings.camera, index=spec.index))
        else:
            opened = VideoFileSource.open(spec.path)
        with opened as source, BlinkPipeline(self.settings) as pipeline:
            tap = _Tap(pipeline)
            pipeline.start_calibration()
            features = OnlineFeatures()
            fusers: dict[str, Fuser] = {}
            with self._lock:
                self._new_configs = True
            clock = frame_clock(source)
            started, first_t, next_tick, number, event_id = time.perf_counter(), None, 0.0, 0, 0
            events: deque[LiveEvent] = deque(maxlen=MAX_EVENTS)
            tick: Tick | None = None
            unavailable: tuple[str, ...] = ()
            while not stop.is_set():
                raw = source.read()
                if raw is None:
                    if spec.kind == "camera":
                        raise LocalizedError("camera.lost", index=spec.index)
                    self._publish(state="ended")
                    return
                if self._calibrate:
                    self._calibrate = False
                    pipeline.start_calibration()
                    for fuser in fusers.values():
                        fuser.reset()
                frame = stamp(raw, clock)
                if first_t is None:
                    first_t = frame.timestamp
                if spec.kind == "file" and spec.speed > 0:
                    ahead = (frame.timestamp - first_t) / spec.speed - (time.perf_counter() - started)
                    if ahead > 0 and stop.wait(ahead):
                        break
                m = pipeline.process(frame)
                t = m.timestamp - first_t
                row = metrics_row(m, tap.take()) | {"t": t}
                row |= {c: row[c] - first_t for c in ("closure_start", "closure_stop", "yawn_start", "head_drop_start")}
                self._now = t
                features.add(row)
                with self._lock:
                    session, pending = self._session, list(self._pending_events)
                    self._pending_events.clear()
                    configs = self._configs if self._new_configs else None
                    self._new_configs = False
                if configs is not None:
                    fusers, unavailable = self._fusers(configs)
                    next_tick = t
                if session is not None:
                    session.write(row, frame.image)
                for kind, event in (("yawn", m.yawn_event), ("head_drop", m.head_drop_event),
                                    ("blink" if m.blink_event is not None and m.blink_event.is_blink else "long_closure", m.blink_event)):
                    if event is not None:
                        event_id += 1
                        events.append(LiveEvent(event_id, t, kind, float(event.duration_ms)))
                for kind, value in pending:
                    event_id += 1
                    events.append(LiveEvent(event_id, t, kind, value=value))
                if t >= next_tick:
                    number += 1
                    batch = features.current()
                    vector = batch.row(0)
                    outputs = {n: _advance(f, batch) for n, f in fusers.items()}
                    tick = Tick(number, t, dict(vector.values), dict(vector.coverage), outputs, m.fatigue.index, m.fatigue.level.value)
                    with self._lock:
                        self._history.append(tick)
                    next_tick = max(next_tick + FUSE_EVERY_S, t)
                self._publish(state="running", metrics=m, tick=tick, events=tuple(events), jpeg=self._encode(frame.image, pipeline),
                              size=(frame.width, frame.height), fps=float(m.fps), error=None, error_params={}, unavailable=unavailable)

    def _encode(self, image: np.ndarray, pipeline: BlinkPipeline) -> bytes:
        result = pipeline.last_result if self._overlay != "none" else None
        shown = render_frame(image, result, mirror=True, show_all_points=self._overlay == "mesh")
        if shown.shape[1] > 960:
            shown = cv2.resize(shown, (960, int(round(shown.shape[0] * 960 / shown.shape[1]))), interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", shown, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return data.tobytes()


def _advance(fuser: Fuser, batch: FeatureBatch) -> FusionOutput:
    """`Fuser.update` for a row that may lie outside a segment."""
    return fuser._advance(batch, fuser._state).output(0)


__all__ = ["CORE_FEATURES", "LiveEngine", "LiveEvent", "LiveSource", "LiveUpdate", "NoReferences", "OnlineFeatures", "Tick"]
