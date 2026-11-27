"""Frame sources, verified without a webcam.

Two techniques carry this file:

* a **real** MP4 written with `cv2.VideoWriter`, so `VideoFileSource` is tested
  against an actual decoder rather than a mock of one;
* a fake `cv2.VideoCapture` for the live path, because backend fallback is a
  branch that only occurs on hardware that is broken in a specific way.

Nothing here touches a camera. A test that needed one could not run on the
build machine, and would not be a test.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from blinkdetect import camera as camera_module
from blinkdetect.camera import (
    BACKENDS,
    CameraInfo,
    CameraSource,
    Frame,
    FrameSource,
    VideoFileSource,
    capture_preview_frame,
    enumerate_cameras,
    front_camera_index,
    list_camera_names,
    open_source,
    preferred_camera_index,
)
from blinkdetect.config import CameraSettings
from blinkdetect.errors import CameraError
from blinkdetect.i18n import Translator

CLIP_FRAMES = 20
CLIP_WIDTH = 64
CLIP_HEIGHT = 48


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real 20-frame MP4 whose frames visibly differ from one another."""
    target = tmp_path_factory.mktemp("clips") / "clip.mp4"
    writer = cv2.VideoWriter(
        str(target), cv2.VideoWriter_fourcc(*"mp4v"), 30.0,
        (CLIP_WIDTH, CLIP_HEIGHT))
    assert writer.isOpened(), "OpenCV cannot write mp4v here"
    for number in range(CLIP_FRAMES):
        image = np.full((CLIP_HEIGHT, CLIP_WIDTH, 3), number * 12, dtype=np.uint8)
        image[:, : CLIP_WIDTH // 2] = 255 - number * 12  # a moving edge
        writer.write(image)
    writer.release()
    assert target.stat().st_size > 0
    return target


class FakeCapture:
    """Stand-in for `cv2.VideoCapture` with scriptable failure modes.

    `mode` is one of "ok" (opens and delivers), "closed" (does not open) or
    "blind" (opens and delivers nothing) — the three ways a real device behaves
    when it is fine, absent, or held by another application.
    """

    instances: list["FakeCapture"] = []

    def __init__(self, index: int, api: int | None = None, mode: str = "ok") -> None:
        self.index = index
        self.api = api
        self.mode = mode
        self.released = False
        self.properties: dict[int, float] = {}
        self.reads = 0
        FakeCapture.instances.append(self)

    def isOpened(self) -> bool:  # noqa: N802 - mirrors the OpenCV name
        return self.mode != "closed"

    def set(self, prop: int, value: float) -> bool:  # noqa: A003
        self.properties[prop] = value
        return True

    def get(self, prop: int) -> float:
        return self.properties.get(prop, 0.0)

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.reads += 1
        if self.mode != "ok":
            return False, None
        image = np.full((CLIP_HEIGHT, CLIP_WIDTH, 3), self.reads % 256, np.uint8)
        return True, image

    def release(self) -> None:
        self.released = True


@pytest.fixture
def fake_captures(monkeypatch: pytest.MonkeyPatch):
    """Installs a fake `cv2.VideoCapture`; the test supplies the per-API mode.

    Only calls that name a device index are intercepted. A call with a path
    goes to the real OpenCV, so a test may use a fake camera and a real clip in
    the same breath.
    """
    real = camera_module.cv2.VideoCapture

    def install(modes: dict[int, str]) -> list[FakeCapture]:
        FakeCapture.instances = []

        def factory(target, api=None):  # noqa: ANN001 - mirrors the OpenCV call
            if not isinstance(target, int):
                return real(target) if api is None else real(target, api)
            return FakeCapture(target, api, modes.get(api, "closed"))

        monkeypatch.setattr(camera_module.cv2, "VideoCapture", factory)
        return FakeCapture.instances

    return install


# --------------------------------------------------------------------------
# VideoFileSource
# --------------------------------------------------------------------------

def test_file_source_reads_every_frame_once(clip: Path) -> None:
    with VideoFileSource.open(clip) as source:
        frames = []
        while (frame := source.read()) is not None:
            frames.append(frame)

    assert len(frames) == CLIP_FRAMES
    assert [f.index for f in frames] == list(range(CLIP_FRAMES))
    assert source.read() is None  # still exhausted after the loop


def test_file_source_timestamps_strictly_increase(clip: Path) -> None:
    """MediaPipe's `detect_for_video` rejects a timestamp that is not strictly
    greater than the previous one, so this is a hard requirement, not a nicety."""
    with VideoFileSource.open(clip) as source:
        stamps = []
        while (frame := source.read()) is not None:
            stamps.append(frame.timestamp)

    assert all(later > earlier for earlier, later in zip(stamps, stamps[1:]))


def test_file_source_reports_the_real_geometry(clip: Path) -> None:
    with VideoFileSource.open(clip) as source:
        assert (source.width, source.height) == (CLIP_WIDTH, CLIP_HEIGHT)
        assert source.name == "clip.mp4"
        frame = source.read()
    assert frame is not None
    assert frame.image.shape == (CLIP_HEIGHT, CLIP_WIDTH, 3)
    assert frame.image.dtype == np.uint8
    assert (frame.width, frame.height) == (CLIP_WIDTH, CLIP_HEIGHT)


def test_file_source_frames_are_not_all_identical(clip: Path) -> None:
    """Guards the fixture itself: a clip of 20 identical frames would let a
    broken 'always returns frame 0' implementation pass everything above."""
    with VideoFileSource.open(clip) as source:
        means = []
        while (frame := source.read()) is not None:
            means.append(float(frame.image.mean()))
    assert len(set(round(value) for value in means)) > 1


def test_file_source_loop_wraps_to_the_first_frame(clip: Path) -> None:
    with VideoFileSource.open(clip, loop=True) as source:
        frames = [source.read() for _ in range(CLIP_FRAMES + 5)]

    assert all(frame is not None for frame in frames)
    # The counter keeps running: index is a stream position, not a file position.
    assert [f.index for f in frames] == list(range(CLIP_FRAMES + 5))  # type: ignore[union-attr]


def test_file_source_exposes_container_metadata(clip: Path) -> None:
    """Informational only — the prototype always measures its own frame rate."""
    with VideoFileSource.open(clip) as source:
        assert source.frame_count == CLIP_FRAMES
        assert source.container_fps == pytest.approx(30.0, abs=0.5)


def test_missing_file_raises_a_translated_error(tmp_path: Path) -> None:
    with pytest.raises(CameraError) as info:
        VideoFileSource.open(tmp_path / "absent.mp4")

    assert info.value.key == "camera.file_missing"
    assert "nicht gefunden" in info.value.localize(Translator("de"))
    assert "not found" in info.value.localize(Translator("en"))


def test_non_video_file_raises_unreadable(tmp_path: Path) -> None:
    target = tmp_path / "broken.mp4"
    target.write_bytes(b"not a video")

    with pytest.raises(CameraError) as info:
        VideoFileSource.open(target)
    assert info.value.key == "camera.file_unreadable"


def test_file_source_context_manager_releases(clip: Path) -> None:
    with VideoFileSource.open(clip) as source:
        pass
    assert source.read() is None  # released handles deliver nothing


# --------------------------------------------------------------------------
# CameraSource
# --------------------------------------------------------------------------

def test_camera_uses_the_first_working_backend(fake_captures) -> None:
    fake_captures({BACKENDS["MSMF"]: "ok", BACKENDS["DSHOW"]: "ok"})

    source = CameraSource.open(CameraSettings())
    assert source.backend_used == "MSMF"
    assert source.fallback_used is False
    source.release()


def test_camera_falls_back_to_the_second_backend(fake_captures) -> None:
    captures = fake_captures({BACKENDS["MSMF"]: "closed", BACKENDS["DSHOW"]: "ok"})

    source = CameraSource.open(CameraSettings())
    assert source.backend_used == "DSHOW"
    assert source.fallback_used is True
    assert captures[0].released is True  # the failed attempt is cleaned up
    source.release()


def test_camera_falls_back_when_a_backend_opens_but_is_blind(fake_captures) -> None:
    """The Teams/Zoom case: the device opens and then delivers nothing."""
    fake_captures({BACKENDS["MSMF"]: "blind", BACKENDS["DSHOW"]: "ok"})

    source = CameraSource.open(CameraSettings())
    assert source.backend_used == "DSHOW"
    source.release()


def test_camera_all_backends_closed_raises_open_failed(fake_captures) -> None:
    fake_captures({})

    with pytest.raises(CameraError) as info:
        CameraSource.open(CameraSettings(index=2))
    assert info.value.key == "camera.open_failed"
    assert info.value.params["index"] == 2


def test_camera_opened_but_blind_raises_no_frame(fake_captures) -> None:
    fake_captures({BACKENDS["MSMF"]: "blind", BACKENDS["DSHOW"]: "blind"})

    with pytest.raises(CameraError) as info:
        CameraSource.open(CameraSettings())
    assert info.value.key == "camera.no_frame"
    assert "kein Bild" in info.value.localize(Translator("de"))


def test_camera_failures_release_every_capture(fake_captures) -> None:
    captures = fake_captures({BACKENDS["MSMF"]: "blind", BACKENDS["DSHOW"]: "blind"})

    with pytest.raises(CameraError):
        CameraSource.open(CameraSettings())
    assert captures and all(capture.released for capture in captures)


def test_camera_applies_the_requested_geometry(fake_captures) -> None:
    captures = fake_captures({BACKENDS["MSMF"]: "ok"})

    source = CameraSource.open(CameraSettings(width=800, height=600))
    assert captures[0].properties[cv2.CAP_PROP_FRAME_WIDTH] == 800
    assert captures[0].properties[cv2.CAP_PROP_FRAME_HEIGHT] == 600
    source.release()


def test_camera_reports_the_delivered_geometry_not_the_requested_one(
        fake_captures) -> None:
    """Drivers ignore requests they cannot satisfy. What the HUD shows has to
    be what the frames actually are."""
    fake_captures({BACKENDS["MSMF"]: "ok"})

    source = CameraSource.open(CameraSettings(width=1920, height=1080))
    assert (source.width, source.height) == (CLIP_WIDTH, CLIP_HEIGHT)
    source.release()


def test_camera_uses_the_configured_index(fake_captures) -> None:
    captures = fake_captures({BACKENDS["MSMF"]: "ok"})

    source = CameraSource.open(CameraSettings(index=3))
    assert captures[0].index == 3
    assert source.info == CameraInfo(3, CLIP_WIDTH, CLIP_HEIGHT, "MSMF")
    assert source.name == "camera:3"
    source.release()


def test_camera_skips_unknown_backend_names(fake_captures) -> None:
    """A settings file may name a backend this build of OpenCV does not have."""
    fake_captures({BACKENDS["DSHOW"]: "ok"})

    source = CameraSource.open(CameraSettings(backends=("NONSENSE", "DSHOW")))
    assert source.backend_used == "DSHOW"
    source.release()


def test_camera_probe_frame_is_not_handed_out(fake_captures) -> None:
    """The probe proves the device works; it is a warm-up frame, so the first
    frame the caller sees is a fresh one and numbering starts at 0."""
    captures = fake_captures({BACKENDS["MSMF"]: "ok"})

    source = CameraSource.open(CameraSettings())
    assert captures[0].reads == 1
    frame = source.read()
    assert frame is not None and frame.index == 0
    assert captures[0].reads == 2
    source.release()


def test_camera_read_returns_none_when_the_device_stops(fake_captures) -> None:
    captures = fake_captures({BACKENDS["MSMF"]: "ok"})
    source = CameraSource.open(CameraSettings())

    captures[0].mode = "blind"
    assert source.read() is None
    source.release()


def test_camera_context_manager_releases(fake_captures) -> None:
    captures = fake_captures({BACKENDS["MSMF"]: "ok"})

    with CameraSource.open(CameraSettings()) as source:
        assert source.read() is not None
    assert captures[0].released is True


# --------------------------------------------------------------------------
# enumerate_cameras / open_source
# --------------------------------------------------------------------------

def test_enumerate_returns_only_devices_that_deliver(fake_captures) -> None:
    fake_captures({BACKENDS["MSMF"]: "ok"})

    found = enumerate_cameras(max_index=3)
    assert [info.index for info in found] == [0, 1, 2]
    assert all(info.backend == "MSMF" for info in found)
    assert all(info.width == CLIP_WIDTH for info in found)


def test_enumerate_skips_devices_that_open_without_delivering(
        fake_captures) -> None:
    fake_captures({BACKENDS["MSMF"]: "blind"})
    assert enumerate_cameras(max_index=3) == []


def test_enumerate_releases_everything_it_opened(fake_captures) -> None:
    captures = fake_captures({BACKENDS["MSMF"]: "ok"})
    enumerate_cameras(max_index=2)
    assert captures and all(capture.released for capture in captures)


def test_enumerate_lists_each_index_once(fake_captures) -> None:
    """Two working backends on one device is still one device."""
    fake_captures({BACKENDS["MSMF"]: "ok", BACKENDS["DSHOW"]: "ok"})
    found = enumerate_cameras(max_index=2, backends=("MSMF", "DSHOW"))
    assert [info.index for info in found] == [0, 1]


def test_capture_preview_frame_returns_a_frame(fake_captures) -> None:
    fake_captures({BACKENDS["MSMF"]: "ok"})
    frame = capture_preview_frame(0, "MSMF")
    assert frame is not None
    assert frame.width == CLIP_WIDTH
    assert frame.height == CLIP_HEIGHT


def test_capture_preview_frame_returns_none_when_blind(fake_captures) -> None:
    fake_captures({BACKENDS["MSMF"]: "blind"})
    assert capture_preview_frame(0, "MSMF") is None


def test_capture_preview_frame_returns_none_for_an_unknown_backend(
        fake_captures) -> None:
    fake_captures({BACKENDS["MSMF"]: "ok"})
    assert capture_preview_frame(0, "NOPE") is None


def test_capture_preview_frame_releases_the_device(fake_captures) -> None:
    captures = fake_captures({BACKENDS["MSMF"]: "ok"})
    capture_preview_frame(0, "MSMF")
    assert captures and all(capture.released for capture in captures)


def test_open_source_digits_mean_a_camera(fake_captures) -> None:
    captures = fake_captures({BACKENDS["MSMF"]: "ok"})

    source = open_source("2")
    assert isinstance(source, CameraSource)
    assert captures[0].index == 2
    source.release()


def test_open_source_honours_the_settings_it_is_given(fake_captures) -> None:
    captures = fake_captures({BACKENDS["DSHOW"]: "ok"})

    source = open_source("0", CameraSettings(width=320, height=240,
                                             backends=("DSHOW",)))
    assert captures[0].properties[cv2.CAP_PROP_FRAME_WIDTH] == 320
    source.release()


def test_open_source_anything_else_means_a_file(clip: Path) -> None:
    source = open_source(str(clip))
    assert isinstance(source, VideoFileSource)
    source.release()


def test_open_source_accepts_an_integer(fake_captures) -> None:
    fake_captures({BACKENDS["MSMF"]: "ok"})
    source = open_source(0)
    assert isinstance(source, CameraSource)
    source.release()


def test_both_sources_satisfy_the_frame_source_protocol(clip: Path,
                                                        fake_captures) -> None:
    """The protocol is the contract every later stage is written against."""
    fake_captures({BACKENDS["MSMF"]: "ok"})
    with VideoFileSource.open(clip) as file_source, \
            CameraSource.open(CameraSettings()) as camera_source:
        assert isinstance(file_source, FrameSource)
        assert isinstance(camera_source, FrameSource)


def test_frames_are_immutable_value_objects(clip: Path) -> None:
    with VideoFileSource.open(clip) as source:
        frame = source.read()
    assert isinstance(frame, Frame)
    with pytest.raises(Exception):
        frame.index = 5  # type: ignore[misc]


def test_enumeration_silences_opencv_and_restores_stderr(
        fake_captures, capfd: pytest.CaptureFixture[str]) -> None:
    """OpenCV warns on every index that holds no device. Those warnings come
    from native code, so they are silenced at the descriptor — which must be
    handed back intact afterwards."""
    fake_captures({BACKENDS["MSMF"]: "ok"})
    enumerate_cameras(max_index=2)

    print("visible again", file=sys.stderr)
    assert "visible again" in capfd.readouterr().err


def test_quiet_opencv_swallows_native_output_only_inside_the_block() -> None:
    with camera_module._quiet_opencv():
        os.write(2, b"this must not reach the console\n")
    # Nothing to assert beyond surviving the round trip: a botched restore
    # takes stderr down for the whole process, which the next test would show.
    assert os.dup(2) >= 0


# ---------------------------------------------------------------------------
# device names and the front camera
# ---------------------------------------------------------------------------

SURFACE = ["Surface IR Camera Front", "Surface Camera Rear", "Surface Camera Front"]
"""What `pygrabber` reports on a Surface tablet: the Windows Hello sensor
first, and "front" in two of the three names."""


def test_the_front_camera_is_found_by_name_and_the_ir_sensor_skipped() -> None:
    assert front_camera_index(SURFACE) == 2


@pytest.mark.parametrize("names", [
    [],
    ["HP True Vision FHD Camera"],
    ["USB Camera", "Integrated Webcam"],
    ["Surface IR Camera Front"],              # only an infrared sensor says "front"
    ["Frontline USB Capture"],                # "front" inside a word is not the word
])
def test_no_front_camera_is_guessed_from_anything_weaker(names: list[str]) -> None:
    assert front_camera_index(names) is None


def test_the_match_is_on_words_not_on_case_or_punctuation() -> None:
    assert front_camera_index(["Rear", "camera-FRONT (2)"]) == 1


def test_the_front_camera_is_preferred_while_nobody_has_picked_one() -> None:
    assert preferred_camera_index(CameraSettings(index=0), SURFACE) == 2


def test_an_explicit_choice_beats_the_name() -> None:
    """`prefer_front` is cleared by the picker; the saved index then rules."""
    settings = CameraSettings(index=1, prefer_front=False)
    assert preferred_camera_index(settings, SURFACE) == 1


def test_without_a_front_camera_the_saved_index_is_used() -> None:
    assert preferred_camera_index(CameraSettings(index=3), ["USB Camera"]) == 3


def test_no_names_without_pygrabber(monkeypatch: pytest.MonkeyPatch) -> None:
    """Absent (another platform, a stripped install): numbered cameras, no
    exception."""
    monkeypatch.setitem(sys.modules, "pygrabber.dshow_graph", None)
    assert list_camera_names() == []


def test_no_names_when_the_com_query_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    class Exploding:
        def get_input_devices(self) -> list[str]:
            raise OSError("COM exploded")

    fake = types.ModuleType("pygrabber.dshow_graph")
    fake.FilterGraph = Exploding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pygrabber.dshow_graph", fake)
    assert list_camera_names() == []


def test_names_are_returned_as_plain_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    class Graph:
        def get_input_devices(self) -> list[object]:
            return ["Camera A", b"ignored".decode()]

    fake = types.ModuleType("pygrabber.dshow_graph")
    fake.FilterGraph = Graph  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pygrabber.dshow_graph", fake)
    assert list_camera_names() == ["Camera A", "ignored"]
