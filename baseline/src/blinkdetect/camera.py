"""Frame sources: a live camera, and a recorded file that behaves like one.

Two things this module exists for, beyond opening a device:

* **Backend order.** On the target machine `CAP_MSMF` delivers 29.7 FPS and
  `CAP_DSHOW` only 19.9 FPS, which is the opposite of the usual advice for
  Windows. MSMF is therefore tried first and DSHOW is the automatic fallback;
  the numbers behind that decision are in `tools/camera_probe.py`'s output
  and in `CLAUDE.md`, *Measured facts*.
* **A file is a first-class source.** `VideoFileSource` exposes exactly the
  same interface as `CameraSource`, including `perf_counter()`-based
  timestamps, so nothing downstream can tell the two apart. That is what lets
  every later stage be tested and demonstrated without a webcam.

Neither class prints or formats a message. They raise `CameraError` carrying an
i18n key, and the caller — a script or the GUI — decides the language.

    with open_source("0") as source:          # or open_source("clip.mp4")
        while (frame := source.read()) is not None:
            ...
"""
from __future__ import annotations

import os
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from types import TracebackType
from typing import Callable, Final, Iterator, Protocol, Sequence, runtime_checkable

import cv2
import numpy as np

from blinkdetect.config import CameraSettings
from blinkdetect.errors import CameraError

BACKENDS: Final[dict[str, int]] = {
    "MSMF": cv2.CAP_MSMF,
    "DSHOW": cv2.CAP_DSHOW,
}

_READ_RETRIES: Final[int] = 3
"""Consecutive failed reads tolerated before a live camera counts as ended.
USB cameras drop the occasional frame; that must not look like a disconnect."""

_MIN_TICK: Final[float] = 1e-6
"""Timestamps are forced strictly increasing by at least this much. Reading
from a file can be faster than the clock resolution, and MediaPipe's
`detect_for_video` rejects a timestamp that is not strictly increasing."""


@dataclass(frozen=True, eq=False)
class Frame:
    """One captured image plus when it arrived.

    `image` is the **original**, never mirrored: mirroring before detection
    swaps the anatomical left and right eye. Display code mirrors its own copy
    with `x_display = width - x`.

    Equality is disabled because comparing two frames would compare two NumPy
    arrays, whose result is an array and not a truth value.
    """

    image: np.ndarray
    timestamp: float
    index: int

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


@dataclass(frozen=True)
class CameraInfo:
    """A device that was proven to deliver at least one frame."""

    index: int
    width: int
    height: int
    backend: str


@runtime_checkable
class FrameSource(Protocol):
    """What every stage downstream is allowed to assume about its input."""

    name: str
    width: int
    height: int

    def read(self) -> Frame | None:
        """Next frame, or `None` once the stream has ended."""

    def release(self) -> None:
        """Frees the device or file handle. Safe to call more than once."""


class _BaseSource:
    """Shared bookkeeping: frame numbering, monotonic timestamps, context
    manager behaviour. Not part of the public interface."""

    name: str = ""
    width: int = 0
    height: int = 0

    def __init__(self) -> None:
        self._count = 0
        self._last_timestamp = 0.0

    @property
    def frames_read(self) -> int:
        return self._count

    def _stamp(self) -> float:
        now = perf_counter()
        if now <= self._last_timestamp:
            now = self._last_timestamp + _MIN_TICK
        self._last_timestamp = now
        return now

    def _wrap(self, image: np.ndarray) -> Frame:
        frame = Frame(image=image, timestamp=self._stamp(), index=self._count)
        self._count += 1
        return frame

    def release(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def __enter__(self):  # noqa: ANN204 - returns the concrete subclass
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()


class CameraSource(_BaseSource):
    """A live camera, opened through the first backend that actually works."""

    def __init__(
        self,
        capture: cv2.VideoCapture,
        index: int,
        backend_used: str,
        fallback_used: bool,
        width: int,
        height: int,
    ) -> None:
        super().__init__()
        self._capture = capture
        self.index = index
        self.backend_used = backend_used
        self.fallback_used = fallback_used
        self.width = width
        self.height = height
        self.name = f"camera:{index}"

    @classmethod
    def open(cls, settings: CameraSettings | None = None) -> "CameraSource":
        """Tries every configured backend in order and returns the first that
        both opens *and* delivers a frame.

        Proving the device with a real read matters: a camera held by Teams or
        Zoom frequently opens without error and then returns nothing, and
        without the probe that failure would only surface later as an empty
        window. The probe frame is consumed as a warm-up frame and is not
        handed out, so the first `read()` is a fresh image.
        """
        config = settings or CameraSettings()
        opened_any = False

        for position, name in enumerate(config.backends):
            api = BACKENDS.get(name)
            if api is None:
                continue  # unknown backend name in the settings file
            capture = cv2.VideoCapture(config.index, api)
            if not capture.isOpened():
                capture.release()
                continue

            opened_any = True
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)

            read_ok, probe = capture.read()
            if not read_ok or probe is None:
                capture.release()
                continue

            height, width = probe.shape[:2]
            return cls(
                capture=capture,
                index=config.index,
                backend_used=name,
                fallback_used=position > 0,
                width=int(width),
                height=int(height),
            )

        if opened_any:
            raise CameraError("camera.no_frame", index=config.index)
        raise CameraError("camera.open_failed", index=config.index)

    @property
    def info(self) -> CameraInfo:
        return CameraInfo(
            index=self.index,
            width=self.width,
            height=self.height,
            backend=self.backend_used,
        )

    def read(self) -> Frame | None:
        for _ in range(_READ_RETRIES):
            read_ok, image = self._capture.read()
            if read_ok and image is not None:
                return self._wrap(image)
        return None

    def release(self) -> None:
        self._capture.release()


class VideoFileSource(_BaseSource):
    """A recorded clip, presented as if it were a camera.

    Timestamps come from `perf_counter()` rather than from the container, so
    the clip is replayed at whatever speed the machine manages — the same
    contract a camera offers. Reproducibility comes from the pixels being
    identical every run, not from the playback being real-time.
    """

    def __init__(
        self,
        capture: cv2.VideoCapture,
        path: Path,
        loop: bool,
        first: np.ndarray,
        width: int,
        height: int,
    ) -> None:
        super().__init__()
        self._capture = capture
        self._pending: np.ndarray | None = first
        self.path = path
        self.loop = loop
        self.width = width
        self.height = height
        self.name = path.name

    @classmethod
    def open(cls, path: Path | str, loop: bool = False) -> "VideoFileSource":
        """Opens `path`, reading the first frame to prove it is really a video.

        OpenCV happily constructs a `VideoCapture` for some files it cannot
        decode, so `isOpened()` alone is not proof. The probe frame is kept and
        handed out by the first `read()` — unlike a camera, a file must not
        lose its first frame.
        """
        target = Path(path)
        if not target.exists():
            raise CameraError("camera.file_missing", path=str(target))

        capture = cv2.VideoCapture(str(target))
        if not capture.isOpened():
            capture.release()
            raise CameraError("camera.file_unreadable", path=str(target))

        read_ok, first = capture.read()
        if not read_ok or first is None:
            capture.release()
            raise CameraError("camera.file_unreadable", path=str(target))

        height, width = first.shape[:2]
        return cls(
            capture=capture,
            path=target,
            loop=loop,
            first=first,
            width=int(width),
            height=int(height),
        )

    @property
    def frame_count(self) -> int:
        """Frames the container claims to hold; `0` when it does not say."""
        return max(0, int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT)))

    @property
    def container_fps(self) -> float:
        """The frame rate stored in the file. Informational only — the
        prototype always measures its own rate with `FpsMeter`."""
        return max(0.0, float(self._capture.get(cv2.CAP_PROP_FPS)))

    def read(self) -> Frame | None:
        if self._pending is not None:
            image, self._pending = self._pending, None
            return self._wrap(image)

        read_ok, image = self._capture.read()
        if read_ok and image is not None:
            return self._wrap(image)

        if not self.loop:
            return None

        # Rewind and try once more. A file that cannot be rewound (or that
        # holds a single frame) ends here instead of spinning forever.
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        read_ok, image = self._capture.read()
        if not read_ok or image is None:
            return None
        return self._wrap(image)

    def release(self) -> None:
        self._capture.release()
        self._pending = None


_STDERR_REDIRECT_LOCK: Final[threading.Lock] = threading.Lock()
"""Serialises `_quiet_opencv()` across threads.

The swap below is a real, process-wide file descriptor — not a thread-local
stream — so two callers active at once would race on whose `dup`/`dup2`/
`close` runs when, and one could restore or close a descriptor the other still
had redirected. Harmless as long as every caller was the main thread, which
held until `ui/camera_picker.py` started probing cameras from a background
scan thread of its own."""


@contextmanager
def _quiet_opencv() -> Iterator[None]:
    """Silences OpenCV's own log output for the duration of the block.

    Probing indices that hold no device is normal here, but OpenCV writes a
    `VIDEOIO(MSMF)` warning for every one of them. In a list the user is meant
    to read, three warnings around a single result look like a fault rather
    than diagnostics.

    The warning comes from native code, so `contextlib.redirect_stderr` cannot
    catch it and this build exposes no `cv2.utils.logging`. `OPENCV_LOG_LEVEL`
    is read once when OpenCV loads, which is always before this runs. What is
    left is the file descriptor, redirected for the probing loop only and
    restored afterwards — a real open failure elsewhere keeps its trace. If
    stderr is not a real descriptor (pytest capture, a GUI without a console),
    the block simply does nothing.
    """
    with _STDERR_REDIRECT_LOCK:
        try:
            stderr_fd = sys.stderr.fileno()
            saved = os.dup(stderr_fd)
        except (AttributeError, OSError, ValueError):
            yield
            return

        sink = os.open(os.devnull, os.O_WRONLY)
        try:
            sys.stderr.flush()
            os.dup2(sink, stderr_fd)
            yield
        finally:
            sys.stderr.flush()
            os.dup2(saved, stderr_fd)
            os.close(saved)
            os.close(sink)


def enumerate_cameras(
    max_index: int = 4,
    backends: tuple[str, ...] = ("MSMF",),
) -> list[CameraInfo]:
    """Lists devices that actually produced a frame, one entry per index.

    Every candidate is opened, read and released again. Anything less would
    list a device that is present but locked by another application, which is
    the single most common cause of "the camera does not work" on this machine.
    """
    found: list[CameraInfo] = []
    with _quiet_opencv():
        for index in range(max_index):
            for name in backends:
                api = BACKENDS.get(name)
                if api is None:
                    continue
                capture = cv2.VideoCapture(index, api)
                image = None
                if capture.isOpened():
                    read_ok, image = capture.read()
                    if not read_ok:
                        image = None
                capture.release()
                if image is not None:
                    height, width = image.shape[:2]
                    found.append(CameraInfo(index, int(width), int(height), name))
                    break  # one entry per index, from the first working backend
    return found


FRONT_WORD: Final[str] = "front"
INFRARED_WORD: Final[str] = "ir"
"""Words a device name is matched on, after it has been split into lowercase
words. "Surface Camera Front" is a front camera; "Surface IR Camera Front" is
the Windows Hello sensor, which delivers infrared frames no eye measurement
can use and is therefore never chosen automatically."""


def list_camera_names() -> list[str]:
    """Friendly device names in DirectShow order, or `[]` when unavailable.

    Uses `pygrabber` (DirectShow via COM), which is Windows-only and optional:
    on any other platform, or when the COM query fails, the answer is an empty
    list and every caller falls back to numbered cameras. Nothing is opened —
    this asks the system device enumerator, it does not touch a camera — so it
    takes milliseconds rather than the seconds a probe costs.

    **Call it from the main thread.** `comtypes` initialises COM for the thread
    that imports it; a background thread would need its own initialisation.

    **The names are DirectShow's, the indices OpenCV's.** Both enumerate the
    video-capture devices of the system in the same order on the machines this
    was built on, which is what lets a name be shown next to an index. It is
    not a documented guarantee — the camera picker therefore shows a live
    thumbnail beside every name, and the picture, not the name, is what the
    operator confirms.
    """
    try:
        from pygrabber.dshow_graph import FilterGraph
    except Exception:  # noqa: BLE001 - absent, or not Windows: no names
        return []
    try:
        names = FilterGraph().get_input_devices()
    except Exception:  # noqa: BLE001 - a COM failure must not stop the app
        return []
    return [str(name) for name in names]


def _words(name: str) -> list[str]:
    """`"Surface Camera Front (1)"` → `["surface", "camera", "front", "1"]`."""
    cleaned = "".join(char.lower() if char.isalnum() else " " for char in name)
    return cleaned.split()


def front_camera_index(names: Sequence[str]) -> int | None:
    """Index of the first device whose name marks it as a front camera.

    `None` when no name says "front", or when the only ones that do are
    infrared sensors — a guess is not made from anything weaker than the word
    itself.
    """
    for index, name in enumerate(names):
        words = _words(name)
        if FRONT_WORD in words and INFRARED_WORD not in words:
            return index
    return None


def preferred_camera_index(
    settings: CameraSettings, names: Sequence[str]
) -> int:
    """The camera a start without `--source` should open.

    `settings.index` unless `settings.prefer_front` is set and a device name
    identifies a front camera. `prefer_front` is cleared as soon as the
    operator picks a camera in the window, so an explicit choice always wins
    over a name.
    """
    if settings.prefer_front:
        front = front_camera_index(names)
        if front is not None:
            return front
    return int(settings.index)


def capture_preview_frame(index: int, backend: str) -> Frame | None:
    """One frame from an index/backend pair `enumerate_cameras()` already
    proved works, for showing the operator a live picture while they pick.

    Which physical camera a driver hands out as index 0 is a Windows/driver
    decision, not one this program makes, and on a machine with more than one
    camera it is not necessarily the one the operator wants — a live picture
    settles that where a number cannot. Opens, reads once and releases again,
    the same guarantee `enumerate_cameras()` gives; the device must be free
    again the moment this returns.
    """
    api = BACKENDS.get(backend)
    if api is None:
        return None
    with _quiet_opencv():
        capture = cv2.VideoCapture(index, api)
        image = None
        if capture.isOpened():
            read_ok, image = capture.read()
            if not read_ok:
                image = None
        capture.release()
    if image is None:
        return None
    return Frame(image=image, timestamp=perf_counter(), index=0)


def frame_clock(source: FrameSource) -> Callable[[Frame], float]:
    """Picks the clock a run against `source` should be measured against.

    A camera has one sensible clock and `Frame.timestamp` is it. A file has
    two, and the choice decides whether the numbers mean anything.

    `VideoFileSource` stamps frames with `perf_counter()` deliberately, so a
    clip offers exactly the contract a camera offers. But this machine decodes
    and infers `recordings/reference_normal.mp4` at about 85 FPS against the
    29.6 FPS it was recorded at, so wall time runs through it nearly three
    times too fast: every blink shrinks below `min_closed_ms` and is discarded
    — measured in PLAN-04 as **3 blinks found instead of 55**. A duration in
    milliseconds is only meaningful against the clock the eyelid actually moved
    on, so for a file that is the media timeline, `index / container_fps`.

    PERCLOS is a ratio and would survive a uniform time compression; the blink
    detector inside the same pipeline would not, and both read the same
    timestamp.

    The frame **index** is used rather than `CAP_PROP_POS_MSEC` because the
    index is exact and the position property is not: OpenCV reports it from the
    container's own timestamps, which several encoders round to whole
    milliseconds.

    It lives here rather than in one caller because every entry point that
    accepts `--source` faces the same choice, and two copies of it would drift:
    `scripts/step5_perclos.py` and `worker.CaptureWorker` both call this one.
    """
    if isinstance(source, VideoFileSource) and source.container_fps > 0.0:
        fps = source.container_fps
        return lambda frame: frame.index / fps
    return lambda frame: frame.timestamp


def stamp(frame: Frame, clock: Callable[[Frame], float]) -> Frame:
    """`frame` re-stamped on `clock`, or the same object when nothing changes.

    Re-stamping is how the choice of clock is expressed downstream:
    `BlinkPipeline.process()` reads `Frame.timestamp` and owns no clock at all,
    so the pipeline, the calibration inside it and the PERCLOS window then
    agree by construction instead of by three call sites being kept in step.
    """
    moment = clock(frame)
    if moment == frame.timestamp:
        return frame
    return replace(frame, timestamp=moment)


def open_source(
    spec: str | int,
    settings: CameraSettings | None = None,
    loop: bool = False,
) -> FrameSource:
    """Turns a `--source` argument into a source.

    An all-digit `spec` is a camera index, anything else a file path. Every
    entry point routes through this, which is how `--source` works identically
    in the scripts and in the GUI.
    """
    text = str(spec).strip()
    if text.isdigit():
        config = settings or CameraSettings()
        return CameraSource.open(replace(config, index=int(text)))
    return VideoFileSource.open(text, loop=loop)
