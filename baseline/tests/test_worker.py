"""The capture thread: what it publishes, and how it dies.

Two failure modes decide whether the window is usable, and neither of them is
about a number. The first is lag — a queue that grows turns a slow consumer
into seconds of stale video in front of the current frame. The second is a
thread that dies with a traceback nobody catches, which leaves a window still
redrawing its last frame for ever; that reads as a hang rather than as a fault,
and it is the worst thing this program can do.

Most of the file therefore runs against a stub source and a stub pipeline. That
is not a shortcut: it makes the timing deterministic and lets a test assert
things a real camera cannot be asked for — that a specific exception type ends
the thread cleanly, that the queue never holds two items, that a released
source really was released. Two tests at the end drive the real chain over
`recordings/reference_normal.mp4`, which is the only place a face appears.

No test opens a camera. A test that needs a webcam is a broken test.
"""
from __future__ import annotations

import csv
import threading
import time
from dataclasses import FrozenInstanceError, replace
from typing import Any, Callable

import numpy as np
import pytest

from blinkdetect.calibration import Thresholds
from blinkdetect.camera import Frame
from blinkdetect.config import REPO_ROOT, Settings
from blinkdetect.errors import CameraError
from blinkdetect.i18n import MESSAGES, Translator
from blinkdetect.pipeline import Metrics, initial_metrics
from blinkdetect.recorder import (
    EXCEL_DE,
    SessionMeta,
    SessionRecorder,
    blink_path,
    meta_path,
)
from blinkdetect.worker import CaptureWorker, WorkerUpdate

RECORDING = REPO_ROOT / "recordings" / "reference_normal.mp4"

WIDTH, HEIGHT = 64, 48
TIMEOUT_S = 10.0
"""Generous: the first frame of the real clip costs a MediaPipe graph build."""


# ---------------------------------------------------------------------------
# stubs
# ---------------------------------------------------------------------------

def asymmetric_image() -> np.ndarray:
    """A frame that is obviously not its own mirror image."""
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    image[:, : WIDTH // 4] = 255
    return image


class FakeSource:
    """A frame source with no camera and no file behind it."""

    def __init__(self, frames: int = 1000, delay: float = 0.0) -> None:
        self.name = "fake"
        self.width, self.height = WIDTH, HEIGHT
        self._remaining = frames
        self._delay = delay
        self._index = 0
        self.released = False
        self.handed_out: list[np.ndarray] = []

    def read(self) -> Frame | None:
        if self._remaining <= 0:
            return None
        self._remaining -= 1
        if self._delay:
            time.sleep(self._delay)
        frame = Frame(image=asymmetric_image(),
                      timestamp=self._index / 30.0, index=self._index)
        self._index += 1
        self.handed_out.append(frame.image)
        return frame

    def release(self) -> None:
        self.released = True


class FakePipeline:
    """Records the controls it was given and returns an empty measurement."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings
        self.thresholds = Thresholds.fallback(Settings().signal)
        self.blink_thresholds = self.thresholds
        self.threshold_set = None
        self.personal = None
        self.last_result = None
        self.closed = False
        self.calibrations = 0
        self.resets = 0
        self.windows: list[float] = []
        self.processed = 0
        self.overrides: list[tuple[object, float | None]] = []

    def process(self, frame: Frame) -> Metrics:
        self.processed += 1
        return replace(
            initial_metrics(),
            timestamp=float(frame.timestamp),
            frame_index=int(frame.index),
        )

    def start_calibration(self) -> None:
        self.calibrations += 1

    def reset_measurement(self) -> None:
        self.resets += 1

    def set_perclos_window(self, seconds: float) -> None:
        self.windows.append(float(seconds))

    def set_override(self, name: object, value: float) -> None:
        self.overrides.append((name, float(value)))

    def clear_override(self, name: object) -> None:
        self.overrides.append((name, None))

    def close(self) -> None:
        self.closed = True


@pytest.fixture()
def stubbed(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    """Replaces the source and the pipeline the worker builds inside its thread.

    Returns a factory that hands back the stub instances, so a test can assert
    on what the thread did to them after it has finished.
    """
    created: dict[str, Any] = {}

    def install(source: Any = None, pipeline: Any = None) -> dict[str, Any]:
        created["source"] = source if source is not None else FakeSource()
        created["pipeline"] = pipeline if pipeline is not None else FakePipeline()
        monkeypatch.setattr(
            "blinkdetect.worker.open_source",
            lambda *_args, **_kwargs: created["source"])
        monkeypatch.setattr(
            "blinkdetect.worker.BlinkPipeline",
            lambda *_args, **_kwargs: created["pipeline"])
        return created

    return install


def wait_for(
    worker: CaptureWorker,
    predicate: Callable[[WorkerUpdate], bool],
    timeout: float = TIMEOUT_S,
) -> WorkerUpdate:
    """Polls `latest()` until an update satisfies `predicate`.

    Polling rather than blocking on the queue on purpose: `latest()` must never
    block, and a test that used `Queue.get()` would prove nothing about it.
    """
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        update = worker.latest()
        if update is not None and predicate(update):
            return update
        time.sleep(0.002)
    raise AssertionError("no matching update within the timeout")


# ---------------------------------------------------------------------------
# WorkerUpdate
# ---------------------------------------------------------------------------

def test_worker_update_is_immutable() -> None:
    update = WorkerUpdate(frame=None, metrics=None, error_key=None)
    with pytest.raises(FrozenInstanceError):
        update.opening = True  # type: ignore[misc]


def test_worker_update_defaults() -> None:
    update = WorkerUpdate(frame=None, metrics=None, error_key=None)
    assert update.error_params == {}
    assert update.opening is False


def test_worker_update_carries_an_array_without_comparing_it() -> None:
    """Equality is disabled, as on `Frame` and `FaceResult`: comparing two
    updates would compare two NumPy arrays and yield an array, not a bool."""
    image = asymmetric_image()
    first = WorkerUpdate(frame=image, metrics=None, error_key=None)
    second = WorkerUpdate(frame=image, metrics=None, error_key=None)
    assert first != second
    assert first == first


# ---------------------------------------------------------------------------
# lifecycle
# ---------------------------------------------------------------------------

def test_stop_before_start_is_harmless() -> None:
    """Closing a window that was never started must not raise."""
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.stop()
    worker.stop()
    assert worker.running is False
    assert worker.latest() is None


def test_start_returns_before_the_source_is_open(
    stubbed: Callable[..., Any]
) -> None:
    """The reason the module exists: `CAP_MSMF` takes ~3.5 s to hand over a
    first frame, and `start()` must not spend them on the caller's thread."""
    stubs = stubbed(source=SlowSource(open_delay=0.5))
    worker = CaptureWorker(Settings(), source_spec="0")

    began = time.perf_counter()
    worker.start()
    elapsed = time.perf_counter() - began
    try:
        assert elapsed < 0.2, f"start() blocked for {elapsed:.2f} s"
        first = wait_for(worker, lambda update: update.opening)
        assert first.frame is None and first.metrics is None
        assert first.error_key is None
    finally:
        worker.stop()
    assert stubs["source"].released is True


class SlowSource(FakeSource):
    """A source whose *construction* is slow, like MSMF opening a camera."""

    def __init__(self, open_delay: float, frames: int = 1000) -> None:
        super().__init__(frames=frames)
        self._open_delay = open_delay
        self._opened = False

    def read(self) -> Frame | None:
        if not self._opened:
            time.sleep(self._open_delay)
            self._opened = True
        return super().read()


def test_the_first_update_announces_the_opening(
    stubbed: Callable[..., Any]
) -> None:
    """`opening=True` is what puts "Kamera wird geöffnet …" in the status bar.

    Driven through a source that takes its time, because that is the only case
    in which the flag is observable at all: with an instant source the next
    frame replaces it in the depth-1 queue before anyone can poll — which is
    the queue doing exactly what it is for.
    """
    stubbed(source=SlowSource(open_delay=0.5))
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.start()
    try:
        first = wait_for(worker, lambda update: update.opening)
        assert first.opening is True
        assert first.frame is None and first.metrics is None
        following = wait_for(worker, lambda update: update.metrics is not None)
        assert following.opening is False
    finally:
        worker.stop()


def test_stop_leaves_no_live_thread(stubbed: Callable[..., Any]) -> None:
    """Closing the window must not leave a live camera or a live thread."""
    stubs = stubbed()
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.start()
    wait_for(worker, lambda update: update.metrics is not None)
    worker.stop()

    assert worker.running is False
    names = [thread.name for thread in threading.enumerate()]
    assert "blinkdetect-capture" not in names
    assert stubs["source"].released is True
    assert stubs["pipeline"].closed is True


def test_stop_is_idempotent(stubbed: Callable[..., Any]) -> None:
    stubbed()
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.start()
    wait_for(worker, lambda update: update.metrics is not None)
    worker.stop()
    worker.stop()
    worker.stop()
    assert worker.running is False


def test_the_thread_ends_when_the_source_runs_out(
    stubbed: Callable[..., Any]
) -> None:
    """A file ends. The thread finishes and releases everything without being
    told to, which is what lets the window flip its button back to Start."""
    stubs = stubbed(source=FakeSource(frames=5))
    worker = CaptureWorker(Settings(), source_spec="clip.mp4")
    worker.start()
    deadline = time.perf_counter() + TIMEOUT_S
    while worker.running and time.perf_counter() < deadline:
        time.sleep(0.002)
    assert worker.running is False
    assert stubs["source"].released is True
    assert stubs["pipeline"].closed is True


# ---------------------------------------------------------------------------
# the queue
# ---------------------------------------------------------------------------

def test_latest_returns_the_newest_item_and_never_blocks() -> None:
    worker = CaptureWorker(Settings(), source_spec="0")
    assert worker.latest() is None  # would hang on a blocking get()
    for index in range(5):
        worker._publish(WorkerUpdate(  # noqa: SLF001 - the producer side
            frame=None, metrics=None, error_key=str(index)))
    update = worker.latest()
    assert update is not None and update.error_key == "4"
    assert worker.latest() is None


def test_a_fast_producer_never_deepens_the_queue() -> None:
    """Depth 1, and the *old* item is the one that goes.

    A queue that grows converts a slow consumer into an ever-increasing delay
    between the eyelid and the screen. Dropping a frame is invisible; lag is
    not.
    """
    worker = CaptureWorker(Settings(), source_spec="0")
    for index in range(500):
        worker._publish(WorkerUpdate(  # noqa: SLF001
            frame=None, metrics=None, error_key=str(index)))
        assert worker._queue.qsize() <= 1  # noqa: SLF001
    update = worker.latest()
    assert update is not None and update.error_key == "499"


def test_a_running_producer_never_deepens_the_queue(
    stubbed: Callable[..., Any]
) -> None:
    """The same property with a real thread on the other end of it."""
    stubbed()
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.start()
    try:
        deadline = time.perf_counter() + 1.0
        while time.perf_counter() < deadline:
            assert worker._queue.qsize() <= 1  # noqa: SLF001
    finally:
        worker.stop()


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------

def test_a_missing_file_becomes_an_update_not_an_exception() -> None:
    """The real `open_source`, on a path that is not there."""
    escaped: list[object] = []
    original_hook = threading.excepthook
    threading.excepthook = lambda args: escaped.append(args)
    try:
        worker = CaptureWorker(Settings(), source_spec="recordings/nope.mp4")
        worker.start()
        update = wait_for(worker, lambda item: item.error_key is not None)
        assert update.error_key == "camera.file_missing"
        assert "nope.mp4" in str(update.error_params.get("path", ""))
        assert update.frame is None and update.metrics is None
        worker.stop()
    finally:
        threading.excepthook = original_hook

    assert worker.running is False
    assert escaped == [], "an exception escaped the capture thread"
    assert "blinkdetect-capture" not in [t.name for t in threading.enumerate()]


def test_an_unexpected_exception_is_reported_rather_than_lost(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """Anything the thread cannot name precisely still reaches the status bar.

    A `ZeroDivisionError` from a driver, a NumPy error from a malformed frame:
    without this the thread would vanish into `threading.excepthook` and the
    window would keep redrawing the last frame it had.
    """
    def explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("the driver fell over")

    monkeypatch.setattr("blinkdetect.worker.open_source", explode)
    escaped: list[object] = []
    original_hook = threading.excepthook
    threading.excepthook = lambda args: escaped.append(args)
    try:
        worker = CaptureWorker(Settings(), source_spec="0")
        worker.start()
        update = wait_for(worker, lambda item: item.error_key is not None)
        assert update.error_key == "worker.failed"
        assert "driver fell over" in str(update.error_params["error"])
        worker.stop()
    finally:
        threading.excepthook = original_hook
    assert escaped == []


def test_the_error_key_exists_in_the_catalogue() -> None:
    """The status bar translates whatever the thread sends it."""
    assert "worker.failed" in MESSAGES
    for key in ("camera.file_missing", "camera.open_failed", "camera.no_frame",
                "camera.file_unreadable", "model.missing"):
        assert key in MESSAGES, key


def test_a_localized_error_mid_stream_ends_the_thread_cleanly(
    stubbed: Callable[..., Any]
) -> None:
    class FailingPipeline(FakePipeline):
        def process(self, frame: Frame) -> Metrics:
            raise CameraError("camera.no_frame", index=0)

    stubs = stubbed(pipeline=FailingPipeline())
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.start()
    update = wait_for(worker, lambda item: item.error_key is not None)
    worker.stop()
    assert update.error_key == "camera.no_frame"
    assert update.error_params == {"index": 0}
    assert stubs["source"].released is True
    assert stubs["pipeline"].closed is True


# ---------------------------------------------------------------------------
# controls
# ---------------------------------------------------------------------------

def test_controls_before_start_do_not_raise() -> None:
    """The buttons exist before the thread does."""
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.start_calibration()
    worker.reset_measurement()
    worker.set_perclos_window(30.0)
    worker.set_mirror(False)
    worker.set_eye_labels(("rechts", "links"))
    assert worker.thresholds is None
    assert worker.resolution is None


def test_controls_reach_the_pipeline(stubbed: Callable[..., Any]) -> None:
    stubs = stubbed()
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.set_perclos_window(30.0)
    worker.start()
    try:
        wait_for(worker, lambda update: update.metrics is not None)
        worker.start_calibration()
        worker.reset_measurement()
        worker.set_perclos_window(60.0)
        deadline = time.perf_counter() + TIMEOUT_S
        pipeline = stubs["pipeline"]
        while time.perf_counter() < deadline:
            if pipeline.calibrations and pipeline.resets and len(
                    pipeline.windows) >= 2:
                break
            time.sleep(0.002)
    finally:
        worker.stop()

    assert pipeline.calibrations == 1
    assert pipeline.resets == 1
    assert pipeline.windows[:2] == [30.0, 60.0]


def test_a_reset_in_the_same_interval_cannot_undo_an_armed_calibration(
    stubbed: Callable[..., Any]
) -> None:
    """Order inside one batch of requests is fixed, not incidental.

    `start_calibration()` clears the PERCLOS window because every sample in it
    was judged by thresholds that are about to be replaced. A reset applied
    afterwards would clear it a second time, which is harmless — a reset
    applied *before* is what the ordering guarantees.
    """
    stubs = stubbed()
    worker = CaptureWorker(Settings(), source_spec="0")
    calls: list[str] = []
    pipeline = stubs["pipeline"]
    pipeline.start_calibration = lambda: calls.append("calibrate")  # type: ignore[method-assign]
    pipeline.reset_measurement = lambda: calls.append("reset")  # type: ignore[method-assign]

    worker.start_calibration()
    worker.reset_measurement()
    worker.start()
    try:
        deadline = time.perf_counter() + TIMEOUT_S
        while len(calls) < 2 and time.perf_counter() < deadline:
            time.sleep(0.002)
    finally:
        worker.stop()
    assert calls == ["reset", "calibrate"]


def test_hammering_the_controls_does_not_stall_the_thread(
    stubbed: Callable[..., Any]
) -> None:
    """The interface thread must never wait on an inference.

    Controls are recorded under a lock that is held for a few assignments and
    released before anything expensive runs, so a second thread pressing
    buttons for a second cannot deadlock the capture or starve it.
    """
    stubbed()
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.start()
    stop = threading.Event()

    def press() -> None:
        while not stop.is_set():
            worker.set_mirror(True)
            worker.set_perclos_window(30.0)
            worker.reset_measurement()
            worker.set_eye_labels(("r", "l"))
            worker.set_mirror(False)
            worker.set_perclos_window(60.0)

    presser = threading.Thread(target=press, name="presser", daemon=True)
    presser.start()
    try:
        first = wait_for(worker, lambda update: update.metrics is not None)
        time.sleep(1.0)
        later = wait_for(worker, lambda update: update.metrics is not None)
        assert later.metrics is not None and first.metrics is not None
        assert later.metrics.frame_index > first.metrics.frame_index, (
            "the capture stopped making progress while controls were pressed")
    finally:
        stop.set()
        presser.join(TIMEOUT_S)
        worker.stop()
    assert presser.is_alive() is False


def test_mirroring_flips_the_published_frame_only(
    stubbed: Callable[..., Any]
) -> None:
    """Mirroring is a display decision and happens after the measurement.

    The stub source hands out a frame with a white bar down its left edge. With
    the mirror on, the bar has to arrive on the right — and the *source* frame
    has to be untouched, because detecting on a mirrored image is what swaps
    the anatomical eye labels.
    """
    stubs = stubbed()
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.set_mirror(False)
    worker.start()
    try:
        plain = wait_for(worker, lambda update: update.frame is not None).frame
        assert plain is not None
        assert plain[:, 0].max() == 255 and plain[:, -1].max() == 0

        worker.set_mirror(True)
        mirrored = wait_for(
            worker,
            lambda update: (update.frame is not None
                            and update.frame[:, -1].max() == 255)).frame
        assert mirrored is not None
        assert mirrored[:, 0].max() == 0
        assert np.array_equal(mirrored, plain[:, ::-1])
    finally:
        worker.stop()

    handed_out = stubs["source"].handed_out
    assert handed_out, "the stub source delivered nothing"
    for image in handed_out:
        assert image[:, 0].max() == 255 and image[:, -1].max() == 0, (
            "the frame the pipeline measured was mirrored in place")


def test_thresholds_and_resolution_are_published(
    stubbed: Callable[..., Any]
) -> None:
    """The EAR graph draws the thresholds, and `Metrics` deliberately carries
    measurements rather than the configuration they were judged against."""
    stubbed()
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.start()
    try:
        wait_for(worker, lambda update: update.metrics is not None)
        thresholds = worker.thresholds
        assert thresholds is not None
        assert thresholds.t_close < thresholds.t_open
        # The pair the graph draws: the counter's, which may follow the
        # tracked baseline — the stub pipeline reports it separately.
        assert worker.blink_thresholds is not None
        assert worker.blink_thresholds.t_close < worker.blink_thresholds.t_open
        assert worker.resolution == (WIDTH, HEIGHT)
    finally:
        worker.stop()


# ---------------------------------------------------------------------------
# recording (PLAN-07)
# ---------------------------------------------------------------------------

def test_a_worker_without_a_recorder_factory_records_nothing(
    stubbed: Callable[..., Any]
) -> None:
    """Recording is optional. Every test above this line runs without one, and
    a worker that insisted on a file would break all of them."""
    stubbed()
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.start()
    try:
        wait_for(worker, lambda update: update.metrics is not None)
        assert worker.recorded_rows == 0
        assert worker.recording_paths is None
    finally:
        worker.stop()


def test_the_recording_is_written_by_the_capture_thread(
    stubbed: Callable[..., Any], tmp_path: Any
) -> None:
    """The recorder lives here and not on the drawing side, and that is the
    whole point of this test.

    The queue is depth 1 and discards what the interface did not collect in
    time — about a fifth of the frames on the reference clip. A recorder fed
    from `ui/app.py` would therefore miss frames, and would sooner or later
    miss the one frame a blink completed on. Here every frame passes exactly
    once, which is what the row count below proves.
    """
    stubbed(source=FakeSource(frames=25))
    base = tmp_path / "session.csv"
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.set_recorder_factory(lambda: SessionRecorder(base, Translator("de")))
    worker.start()
    try:
        deadline = time.perf_counter() + TIMEOUT_S
        while worker.running and time.perf_counter() < deadline:
            worker.latest()
            time.sleep(0.002)
    finally:
        worker.stop()

    assert worker.recording_paths == (
        base, blink_path(base), meta_path(base))
    assert worker.recorded_rows == 25
    with base.open("r", newline="", encoding=EXCEL_DE.encoding) as handle:
        rows = list(csv.reader(handle, delimiter=EXCEL_DE.delimiter))
    assert len(rows) == 26  # header plus every frame the source produced


def test_the_sidecar_is_written_however_the_run_ends(
    stubbed: Callable[..., Any], tmp_path: Any
) -> None:
    """`recorder.close()` sits in the same `finally` as the source release, so
    a stop, the end of a file and a camera unplugged mid-frame all leave a
    complete session behind."""
    stubbed(source=FakeSource(frames=10_000, delay=0.001))
    base = tmp_path / "session.csv"
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.set_recorder_factory(lambda: SessionRecorder(base, Translator("de")))
    worker.start()
    try:
        wait_for(worker, lambda update: update.metrics is not None)
    finally:
        worker.stop()  # a stop in the middle, not at the end of the source

    stored = SessionMeta.read(meta_path(base))
    assert stored["rows_written"] == worker.recorded_rows > 0
    assert stored["total_frames"] == stored["rows_written"]


def test_a_flush_puts_the_running_session_on_disk(
    stubbed: Callable[..., Any], tmp_path: Any
) -> None:
    """What the export button calls before copying.

    The recorder buffers ten rows at a time and writes its sidecar on close, so
    a copy taken mid-session without this would be short of rows and missing
    its metadata entirely.
    """
    stubbed(source=FakeSource(frames=10_000, delay=0.001))
    base = tmp_path / "session.csv"
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.set_recorder_factory(lambda: SessionRecorder(base, Translator("de")))
    worker.start()
    try:
        wait_for(worker, lambda update: update.metrics is not None)
        assert worker.flush_recording(timeout=TIMEOUT_S) is True
        assert meta_path(base).exists()
        assert SessionMeta.read(meta_path(base))["rows_written"] > 0
    finally:
        worker.stop()


def test_a_flush_without_a_recording_answers_immediately() -> None:
    """A session that records nothing still has an export button in front of
    it, and the interface must not wait a second for an answer it will not
    get."""
    worker = CaptureWorker(Settings(), source_spec="0")
    assert worker.flush_recording(timeout=0.0) is True


# ---------------------------------------------------------------------------
# the real chain, on the recorded clip
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.skipif(
    not RECORDING.exists(),
    reason="needs recordings/reference_normal.mp4 and the model file")
def test_the_worker_measures_the_reference_clip() -> None:
    """End to end with the real source, the real model and the real pipeline.

    A file is measured in **media time**, which the worker gets from
    `camera.frame_clock()`: this machine decodes the clip at about 85 FPS
    against the 29.6 it was recorded at, so on the wall clock every blink
    shrinks below `min_closed_ms` and 3 of 55 survive. The assertion below is
    what that fix looks like from the outside — blinks are found at all.
    """
    from blinkdetect.landmarks import DEFAULT_MODEL_PATH

    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("model file missing")

    worker = CaptureWorker(Settings(), source_spec=str(RECORDING))
    worker.set_eye_labels(("rechts", "links"))
    worker.start()
    last: Metrics | None = None
    try:
        first = wait_for(worker, lambda update: update.metrics is not None,
                         timeout=60.0)
        assert first.frame is not None
        assert first.frame.shape == (480, 640, 3)
        assert worker.resolution == (640, 480)

        # Stopped as soon as the clip has proved the point rather than at its
        # end: the evidence is complete after ~500 frames and the remaining 850
        # would only add seconds to every run of the suite.
        deadline = time.perf_counter() + 120.0
        while worker.running and time.perf_counter() < deadline:
            update = worker.latest()
            if update is not None and update.metrics is not None:
                last = update.metrics
                if last.frame_index > 500 and last.blink_count > 10:
                    break
            time.sleep(0.001)
    finally:
        worker.stop()

    assert last is not None
    assert last.frame_index > 500
    assert last.blink_count > 10, (
        f"{last.blink_count} blinks — media time is not being used")
    assert last.perclos.percent is not None
    assert 0.0 < last.perclos.percent < 40.0
    assert "blinkdetect-capture" not in [t.name for t in threading.enumerate()]


@pytest.mark.slow
@pytest.mark.skipif(
    not RECORDING.exists(),
    reason="needs recordings/reference_normal.mp4 and the model file")
def test_a_calibration_requested_through_the_worker_takes_effect() -> None:
    """The button, all the way down to the thresholds it replaces."""
    from blinkdetect.landmarks import DEFAULT_MODEL_PATH

    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("model file missing")

    worker = CaptureWorker(Settings(), source_spec=str(RECORDING))
    worker.start()
    try:
        wait_for(worker, lambda update: update.metrics is not None, timeout=60.0)
        before = worker.thresholds
        assert before is not None and before.calibrated is False
        worker.start_calibration()

        deadline = time.perf_counter() + 120.0
        calibrated = False
        while worker.running and time.perf_counter() < deadline:
            update = worker.latest()
            if (update is not None and update.metrics is not None
                    and update.metrics.calibrated):
                calibrated = True
                break
            time.sleep(0.001)
    finally:
        worker.stop()

    assert calibrated, "the calibration never completed"
    after = worker.thresholds
    assert after is not None and after.calibrated is True
    assert after.ear_open != before.ear_open
    assert after.ear_closed < after.perclos_closed < after.t_close < after.t_open


# ---------------------------------------------------------------------------
# PLAN-10: threshold overrides as deferred requests
# ---------------------------------------------------------------------------

from blinkdetect.pipeline import BlinkPipeline  # noqa: E402
from blinkdetect.thresholds import ThresholdName  # noqa: E402


def test_overrides_are_applied_by_the_thread_in_the_order_they_were_made(
    stubbed: Callable[..., Any]
) -> None:
    """"Set, then clear" inside one frame interval has to end cleared — a
    latest-value slot would lose the first request and keep the value."""
    stubs = stubbed()
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.set_override(ThresholdName.T_CLOSE, 0.15)
    worker.clear_override(ThresholdName.T_CLOSE)
    worker.set_override(ThresholdName.YAWN_MAR, 0.4)
    worker.start()
    try:
        deadline = time.perf_counter() + TIMEOUT_S
        while len(stubs["pipeline"].overrides) < 3 and time.perf_counter() < deadline:
            time.sleep(0.002)
    finally:
        worker.stop()
    assert stubs["pipeline"].overrides == [
        (ThresholdName.T_CLOSE, 0.15), (ThresholdName.T_CLOSE, None),
        (ThresholdName.YAWN_MAR, 0.4)]


def test_a_refused_override_is_reported_once_and_does_not_stop_the_thread(
    stubbed: Callable[..., Any]
) -> None:
    from blinkdetect.thresholds import ThresholdError

    stubs = stubbed()
    pipeline = stubs["pipeline"]

    def refuse(name: object, value: float) -> None:
        raise ThresholdError("threshold.hysteresis", t_close="0.2", t_open="0.1")

    pipeline.set_override = refuse  # type: ignore[method-assign]
    worker = CaptureWorker(Settings(), source_spec="0")
    worker.set_override(ThresholdName.T_OPEN, 0.1)
    worker.start()
    try:
        deadline = time.perf_counter() + TIMEOUT_S
        error = None
        while error is None and time.perf_counter() < deadline:
            error = worker.take_override_error()
            time.sleep(0.002)
        assert worker.running
    finally:
        worker.stop()
    assert error == ("threshold.hysteresis", {"t_close": "0.2", "t_open": "0.1"})
    assert worker.take_override_error() is None


def test_the_threshold_set_is_published_by_the_real_pipeline() -> None:
    """Against the real `BlinkPipeline`'s state objects, not a stub: the
    worker hands out exactly what the pipeline holds."""
    pipeline = BlinkPipeline(Settings(), detector=object())  # type: ignore[arg-type]
    worker = CaptureWorker(Settings(), source_spec="0")
    worker._publish_state(pipeline)  # noqa: SLF001
    assert worker.threshold_set is pipeline.threshold_set
    assert worker.personal is pipeline.personal
    worker._override_requests.append((ThresholdName.YAWN_MAR, 0.4))  # noqa: SLF001
    worker._apply_requests(pipeline)  # noqa: SLF001
    assert worker.threshold_set is pipeline.threshold_set
    assert worker.threshold_set.value(ThresholdName.YAWN_MAR) == 0.4
