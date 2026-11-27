"""Capture and measurement on a thread of their own, so the window never freezes.

The GUI has exactly one hard requirement and it is not a feature: the window
must stay responsive at every moment, including the ~3.5 seconds `CAP_MSMF`
needs to hand over its first frame on this machine (`CLAUDE.md`, *Measured facts*). A
frame loop on the interface thread cannot do that — a single blocking
`VideoCapture` open is enough to make the window stop redrawing, stop moving
and get greyed out by Windows as "not responding", which is exactly the moment
a supervisor decides the prototype is broken.

So everything that can block lives here:

    worker = CaptureWorker(settings, source_spec="0")
    worker.start()                 # returns immediately
    ...
    update = worker.latest()       # non-blocking, newest item or None
    worker.stop()

Four decisions carry the module, and each one answers a failure that was either
measured on this machine or is a classic of this exact program shape.

**The camera is opened inside the thread, not in `start()`.** `start()` spawns
the thread and returns; the very first `WorkerUpdate` carries `opening=True`,
which is what lets the interface put "Kamera wird geöffnet …" on screen and
keep processing events while MSMF takes its 3.5 s. Opening in `start()` would
move the block to the caller and defeat the whole module.

**The queue has depth 1 and the old item is discarded.** A queue that grows
turns a slow consumer into an ever-increasing delay between the eyelid and the
screen; by the time it is visible, seconds of stale video are queued in front
of the current frame. Dropping a frame is invisible, lag is not.

**Nothing escapes the thread.** Every exception is converted into a
`WorkerUpdate` carrying an i18n key. A thread that dies with a traceback
nobody catches leaves a window that looks alive and never updates again —
the worst failure mode available here, because it looks like a hang rather
than an error.

**The pipeline is created, used and closed by this thread alone.** The control
methods therefore do not reach into it from outside. They record the request
under a lock and the thread applies it at the top of its next iteration, which
removes a whole class of race — `start_calibration()` clears the PERCLOS window
while `process()` may be halfway through reading it — without the interface
thread ever having to wait for an inference to finish.

**The CSV is written here too, and that is not an optimisation.** The queue is
depth 1 and drops what the interface did not collect in time — on the reference
clip about a fifth of the frames — so a recorder fed from the drawing side
would silently miss frames and, worse, miss the frame a blink completed on. The
recording therefore sits where every frame passes exactly once. The recorder is
created by a factory the caller supplies (`set_recorder_factory()`), used only
by this thread and closed in the same `finally` as the source.

Like every module under `src/blinkdetect/`, this one knows nothing about the
interface toolkit and formats no text: it returns message keys and lets the
presentation layer choose the language.
"""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Final

import numpy as np

from blinkdetect.calibration import PersonalCalibration, Thresholds
from blinkdetect.camera import FrameSource, frame_clock, open_source, stamp
from blinkdetect.config import FatigueSettings, Settings
from blinkdetect.errors import LocalizedError
from blinkdetect.overlay import render_frame
from blinkdetect.pipeline import BlinkPipeline, Metrics
from blinkdetect.recorder import SessionRecorder
from blinkdetect.thresholds import ThresholdName, ThresholdSet

RecorderFactory = Callable[[], SessionRecorder]
"""Builds the session's three output files. Called once, inside the thread.

A factory rather than a finished recorder, because the files are opened by the
thread that writes them: `SessionRecorder.__init__` creates directories and
writes two headers, and doing that on the interface thread would put a disk
write in front of the window appearing."""

_JOIN_TIMEOUT: Final[float] = 3.0
"""Default seconds `stop()` waits for the thread to notice the stop event.

Generous on purpose: the thread may be inside a `VideoCapture.read()` that a
disconnecting USB camera has left hanging, and a shorter wait would report a
clean shutdown while the device is still held."""


@dataclass(frozen=True, eq=False)
class WorkerUpdate:
    """One message from the capture thread to whoever is drawing.

    Exactly one of the three interesting cases at a time: `opening=True` while
    the source is still being acquired, `error_key` set when the thread has
    given up, and otherwise a frame plus the `Metrics` measured from it.

    `frame` is display-ready — overlaid and, if asked for, mirrored. That work
    is done here rather than on the interface thread because it costs real
    milliseconds per frame and because `overlay.render_frame()` is the only
    place in the project allowed to mirror anything.

    Equality is disabled for the same reason as on `Frame` and `FaceResult`:
    comparing two updates would compare two NumPy arrays, and that yields an
    array rather than a truth value.
    """

    frame: np.ndarray | None
    metrics: Metrics | None
    error_key: str | None
    error_params: dict[str, object] = field(default_factory=dict)
    opening: bool = False


class CaptureWorker:
    """Reads a source, runs the pipeline over it and publishes the result.

    Owns the `FrameSource` and the `BlinkPipeline` outright: both are created
    inside the thread, used only by it and released by it. The object itself is
    single-use — a thread that has stopped cannot be restarted, so "Start"
    after "Stopp" builds a new worker. That is deliberate; restarting a thread
    object in place is where half-released camera handles come from.
    """

    def __init__(
        self,
        settings: Settings,
        source_spec: str | int = 0,
        recorder_factory: RecorderFactory | None = None,
    ) -> None:
        self._settings = settings
        self._source_spec = source_spec
        self._recorder_factory = recorder_factory

        self._queue: queue.Queue[WorkerUpdate] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # Guards everything below it. Held only for the few assignments it
        # protects — never across a frame, never across an inference.
        self._lock = threading.Lock()
        self._calibrate_requested = False
        self._reset_requested = False
        self._flush_requested = False
        self._window_request: float | None = None
        self._fatigue_request: FatigueSettings | None = None
        self._mirror = True
        self._eye_labels: tuple[str, str] | None = None
        self._flush_done = threading.Event()
        self._override_requests: list[tuple[ThresholdName, float | None]] = []
        """Typed-in thresholds in the order they were typed; `None` clears.
        A list rather than a latest-value slot: "set T_CLOSE, then clear it"
        inside one frame interval has to end cleared, not set."""
        self._override_error: tuple[str, dict[str, object]] | None = None

        # Written by the thread, read by anyone. All three are immutable
        # values, so a reader either sees the old one or the new one and never
        # a half of either.
        self._thresholds: Thresholds | None = None
        self._blink_thresholds: Thresholds | None = None
        self._threshold_set: ThresholdSet | None = None
        self._personal: PersonalCalibration | None = None
        self._resolution: tuple[int, int] | None = None
        self._recorded_rows = 0
        self._recording_paths: tuple[Path, Path, Path] | None = None

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        """Spawns the capture thread and returns at once.

        Returning before the source exists is the entire point: on this machine
        `CAP_MSMF` needs about 3.5 s to produce a first frame, and those 3.5 s
        belong to the thread rather than to the window.
        """
        if self.running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="blinkdetect-capture", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = _JOIN_TIMEOUT) -> None:
        """Asks the thread to finish, waits for it, and lets it clean up.

        Idempotent, and safe before `start()` has ever been called — closing a
        window that was never started must not raise. The source and the
        pipeline are released by the thread itself in its `finally`, so there
        is exactly one release path whether the run ended on a stop, on the end
        of a file or on an error.
        """
        self._stop_event.set()
        thread = self._thread
        if thread is None:
            return
        if thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout)
        if not thread.is_alive():
            self._thread = None

    @property
    def running(self) -> bool:
        """Whether the capture thread is alive right now."""
        thread = self._thread
        return thread is not None and thread.is_alive()

    # -- output --------------------------------------------------------------

    def latest(self) -> WorkerUpdate | None:
        """The newest published update, or `None`. Never blocks.

        Drains rather than peeks: with a depth-1 queue there is at most one
        item, but draining in a loop keeps that an implementation detail
        instead of an assumption the caller depends on.
        """
        item: WorkerUpdate | None = None
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return item

    @property
    def thresholds(self) -> Thresholds | None:
        """The decision boundaries in force, or `None` before the first frame.

        Handed out because the interface draws them: the EAR graph shows
        `t_close` and `t_open` as lines and the band between them as the
        hysteresis, and `Metrics` deliberately carries measurements rather than
        the configuration they were judged against. `Thresholds` is frozen, so
        reading the reference from another thread is safe — a reader sees the
        set before a recalibration or the set after it, never a mixture.
        """
        return self._thresholds

    @property
    def blink_thresholds(self) -> Thresholds | None:
        """What the blink machine decides against, or `None` before the first
        frame — `thresholds` with the open mode moved to the tracked baseline
        once there is one (`BlinkPipeline.blink_thresholds`).

        This is the pair the EAR graph has to draw: a line the counter no
        longer uses would show a crossing that counts nothing.
        """
        return self._blink_thresholds

    @property
    def threshold_set(self) -> ThresholdSet | None:
        """Every editable threshold as the pipeline holds it, or `None` before
        the first frame. Frozen, so safe to read from the interface thread —
        which draws the threshold panel from it."""
        return self._threshold_set

    @property
    def personal(self) -> PersonalCalibration | None:
        """The last guided calibration's result, or `None` before a frame."""
        return self._personal

    @property
    def resolution(self) -> tuple[int, int] | None:
        """`(width, height)` of the opened source, or `None` before it opens."""
        return self._resolution

    @property
    def recorded_rows(self) -> int:
        """Rows the session recorder has written so far. `0` without one.

        Read by the interface once per tick to show "Aufzeichnung läuft — n
        Zeilen". An `int` assignment is atomic under the GIL, so this needs no
        lock and must not take one: the point of the recording living on this
        thread is that the interface never waits for it.
        """
        return self._recorded_rows

    @property
    def recording_paths(self) -> tuple[Path, Path, Path] | None:
        """The session's three files, or `None` when nothing is recorded."""
        return self._recording_paths

    # -- controls ------------------------------------------------------------

    def set_recorder_factory(self, factory: RecorderFactory | None) -> None:
        """Sets what to record into. Has to be called before `start()`.

        Deliberately not a constructor argument: `ui.app.WorkerFactory` is a
        two-argument callable that `tests/test_app_smoke.py` substitutes, and a
        third positional parameter would break every such stand-in for a value
        that is optional anyway.
        """
        self._recorder_factory = factory

    def flush_recording(self, timeout: float = 1.0) -> bool:
        """Asks the thread to push the recording to disk, and waits for it.

        Needed because an export may happen while the measurement is still
        running: the three files are copied by the interface thread, and a copy
        taken mid-buffer would be missing its last rows and its sidecar
        entirely. Returns whether the flush completed within `timeout` — a
        thread stuck in a `VideoCapture.read()` may not answer at once, and the
        export then proceeds with whatever is already on disk rather than
        blocking the window.
        """
        if self._recorder_factory is None or not self.running:
            return True
        self._flush_done.clear()
        with self._lock:
            self._flush_requested = True
        return self._flush_done.wait(timeout)

    def start_calibration(self) -> None:
        """Requests a calibration; the thread arms it on its next frame."""
        with self._lock:
            self._calibrate_requested = True

    def reset_measurement(self) -> None:
        """Requests a counter reset. The calibration is kept."""
        with self._lock:
            self._reset_requested = True

    def set_perclos_window(self, seconds: float) -> None:
        """Requests a different PERCLOS window, 30 s or 60 s in the interface."""
        with self._lock:
            self._window_request = float(seconds)

    def set_fatigue_settings(self, settings: "FatigueSettings") -> None:
        """Defer a weight change to the processing thread."""
        with self._lock:
            self._fatigue_request = settings

    def set_mirror(self, mirror: bool) -> None:
        """Mirrors the *display* frame, never the frame that is measured."""
        with self._lock:
            self._mirror = bool(mirror)

    def set_override(self, name: ThresholdName, value: float) -> None:
        """Requests a manual value for one threshold, applied before the next
        frame by the thread that owns the pipeline.

        The interface validates against `threshold_set` before calling this,
        so a refusal here is only the race in which the automatic value moved
        in between; it is kept for `take_override_error()`.
        """
        with self._lock:
            self._override_requests.append((name, float(value)))

    def clear_override(self, name: ThresholdName) -> None:
        """Requests that one threshold go back to its automatic value."""
        with self._lock:
            self._override_requests.append((name, None))

    def take_override_error(self) -> tuple[str, dict[str, object]] | None:
        """The last refused override as `(key, params)`, once, or `None`."""
        with self._lock:
            error, self._override_error = self._override_error, None
        return error

    def set_eye_labels(self, labels: tuple[str, str] | None) -> None:
        """`(right, left)` in anatomical order, already translated.

        The worker owns no `Translator` — the core never decides a language —
        so the interface hands the two words in and hands them in again when
        the user switches language. `None` draws no labels.
        """
        with self._lock:
            self._eye_labels = labels

    # -- the thread ----------------------------------------------------------

    def _run(self) -> None:
        """The capture loop. Every exit path goes through the `finally`."""
        source: FrameSource | None = None
        pipeline: BlinkPipeline | None = None
        recorder: SessionRecorder | None = None
        try:
            self._publish(WorkerUpdate(
                frame=None, metrics=None, error_key=None, opening=True))

            source = open_source(self._source_spec, self._settings.camera)
            self._resolution = (int(source.width), int(source.height))
            clock = frame_clock(source)
            pipeline = BlinkPipeline(self._settings)
            self._publish_state(pipeline)

            if self._recorder_factory is not None:
                recorder = self._recorder_factory()
                recorder.describe_source(
                    source=getattr(source, "name", None),
                    backend=getattr(source, "backend_used", None),
                    resolution=self._resolution)
                self._recording_paths = recorder.paths

            while not self._stop_event.is_set():
                self._apply_requests(pipeline, recorder)

                raw = source.read()
                if raw is None:
                    break  # end of file, or a camera that stopped delivering

                metrics = pipeline.process(stamp(raw, clock))
                self._publish_state(pipeline)
                if recorder is not None:
                    recorder.set_thresholds(pipeline.thresholds)
                    recorder.set_threshold_set(pipeline.threshold_set)
                    recorder.set_personal(pipeline.personal)
                    recorder.write(metrics)
                    self._recorded_rows = recorder.row_count
                with self._lock:
                    mirror, eye_labels = self._mirror, self._eye_labels
                display = render_frame(
                    raw.image, pipeline.last_result,
                    mirror=mirror, eye_labels=eye_labels)
                self._publish(WorkerUpdate(
                    frame=display, metrics=metrics, error_key=None))
        except LocalizedError as exc:
            self._publish(WorkerUpdate(
                frame=None, metrics=None,
                error_key=exc.key, error_params=dict(exc.params)))
        except BaseException as exc:  # noqa: BLE001 - nothing may escape
            # Deliberately broad. An unhandled exception in this thread would
            # otherwise disappear into `threading.excepthook` and leave a
            # window that keeps redrawing the last frame for ever, which reads
            # as a hang rather than as a fault.
            self._publish(WorkerUpdate(
                frame=None, metrics=None,
                error_key="worker.failed", error_params={"error": str(exc)}))
        finally:
            if recorder is not None:
                # Before the pipeline and the source, and inside the same
                # `finally` as both: whatever ended the run — a stop, the end
                # of a file, a camera unplugged mid-frame — the sidecar is
                # written and the two CSV files are closed exactly once.
                recorder.close()
                self._recorded_rows = recorder.row_count
                self._flush_done.set()
            if pipeline is not None:
                pipeline.close()
            if source is not None:
                source.release()

    def _apply_requests(
        self, pipeline: BlinkPipeline, recorder: SessionRecorder | None = None
    ) -> None:
        """Applies whatever the interface asked for since the last frame.

        Taking the requests under the lock and acting on them outside it keeps
        the interface thread from ever waiting on an inference, and keeps the
        pipeline touched by this thread only.
        """
        with self._lock:
            calibrate, self._calibrate_requested = self._calibrate_requested, False
            reset, self._reset_requested = self._reset_requested, False
            flush, self._flush_requested = self._flush_requested, False
            window, self._window_request = self._window_request, None
            fatigue, self._fatigue_request = self._fatigue_request, None
            overrides, self._override_requests = self._override_requests, []

        if window is not None:
            pipeline.set_perclos_window(window)
        if fatigue is not None:
            pipeline.set_fatigue_settings(fatigue)
            self._settings = pipeline.settings
            if recorder is not None:
                recorder.set_settings(pipeline.settings)
        for name, value in overrides:
            try:
                if value is None:
                    pipeline.clear_override(name)
                else:
                    pipeline.set_override(name, value)
            except LocalizedError as exc:
                with self._lock:
                    self._override_error = (exc.key, dict(exc.params))
        if overrides:
            self._publish_state(pipeline)
        if reset:
            pipeline.reset_measurement()
        if calibrate:
            # Last, so that a reset requested in the same interval cannot clear
            # the window a calibration has just armed.
            pipeline.start_calibration()
        if flush:
            if recorder is not None:
                recorder.flush()
            self._flush_done.set()

    def _publish_state(self, pipeline: BlinkPipeline) -> None:
        """Hands the pipeline's immutable state objects to the readers."""
        self._thresholds = pipeline.thresholds
        self._blink_thresholds = pipeline.blink_thresholds
        self._threshold_set = pipeline.threshold_set
        self._personal = pipeline.personal

    def _publish(self, update: WorkerUpdate) -> None:
        """Puts `update` in the queue, discarding whatever is already there.

        Never blocks and never raises: a consumer that stopped polling must
        slow the capture down by nothing at all.
        """
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(update)
        except queue.Full:  # pragma: no cover - only with a second producer
            pass
