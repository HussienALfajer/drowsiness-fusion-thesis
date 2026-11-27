"""The MediaPipe wrapper, verified without MediaPipe — and once with it.

The model needs a real face, which a unit test cannot have. So the file splits
in two:

* **Unit tests** inject a `FakeLandmarker` and cover everything that is our
  logic rather than the model's: timestamp monotonicity, largest-face
  selection, the pixel conversion, the bounding box, the lifecycle.
* **One gated integration test** runs the real detector over
  `recordings/reference_normal.mp4`. It is the only place where the claims
  about detection rate and about the iris binding can actually be checked, so
  it is a test and not a comment — but it is skipped when the clip is absent,
  because a checkout without the recording must still go green.

The fake enforces strictly increasing timestamps exactly as
`detect_for_video` does. Without that the monotonicity test would pass against
a wrapper that had no such logic at all.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest

from blinkdetect.camera import Frame, VideoFileSource
from blinkdetect.config import REPO_ROOT
from blinkdetect.errors import LocalizedError, ModelError
from blinkdetect.i18n import Translator
from blinkdetect.landmarks import (
    DEFAULT_MODEL_PATH,
    IRIS_A,
    IRIS_B,
    LEFT_EYE_EAR,
    LEFT_EYE_IRIS,
    LEFT_EYE_RING,
    NUM_LANDMARKS,
    RIGHT_EYE_EAR,
    RIGHT_EYE_IRIS,
    RIGHT_EYE_RING,
    FaceLandmarkDetector,
    FaceResult,
    bounding_box,
    empty_result,
)

RECORDING = REPO_ROOT / "recordings" / "reference_normal.mp4"

WIDTH = 640
HEIGHT = 480


# --------------------------------------------------------------------------
# test doubles
# --------------------------------------------------------------------------

class FakePoint:
    """Stands in for MediaPipe's `NormalizedLandmark`."""

    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)


class FakeCategory:
    __slots__ = ("category_name", "score")

    def __init__(self, name: str, score: float) -> None:
        self.category_name = name
        self.score = score


class FakeRawResult:
    def __init__(
        self,
        faces: Sequence[Sequence[FakePoint]],
        blendshapes: Sequence[Sequence[FakeCategory]] = (),
    ) -> None:
        self.face_landmarks = list(faces)
        self.face_blendshapes = list(blendshapes)


class FakeLandmarker:
    """Replays canned results and rejects a non-increasing timestamp.

    MediaPipe raises in exactly that situation; a fake that accepted anything
    would let a broken wrapper pass.
    """

    def __init__(self, results: Sequence[FakeRawResult]) -> None:
        self._results = list(results)
        self.timestamps: list[int] = []
        self.close_calls = 0

    def detect_for_video(self, image: Any, timestamp_ms: int) -> FakeRawResult:
        if self.timestamps and timestamp_ms <= self.timestamps[-1]:
            raise ValueError(
                f"timestamp {timestamp_ms} is not greater than "
                f"{self.timestamps[-1]}")
        self.timestamps.append(timestamp_ms)
        index = min(len(self.timestamps) - 1, len(self._results) - 1)
        return self._results[index]

    def close(self) -> None:
        self.close_calls += 1


def face(
    left: float = 0.3,
    top: float = 0.3,
    width: float = 0.2,
    height: float = 0.2,
) -> list[FakePoint]:
    """478 points spread evenly over a normalised rectangle.

    A rectangle rather than a face shape: what is under test here is the
    conversion and the selection, and a grid makes the expected pixel values
    calculable by hand.
    """
    steps = np.linspace(0.0, 1.0, NUM_LANDMARKS, dtype=np.float64)
    return [
        FakePoint(left + width * value, top + height * value, value * 0.01)
        for value in steps
    ]


def frame(timestamp: float = 1.0, index: int = 0) -> Frame:
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    return Frame(image=image, timestamp=timestamp, index=index)


def detector_with(*results: FakeRawResult) -> tuple[FaceLandmarkDetector, FakeLandmarker]:
    fake = FakeLandmarker(results or (FakeRawResult([]),))
    return FaceLandmarkDetector(landmarker=fake), fake


# --------------------------------------------------------------------------
# eye index constants
# --------------------------------------------------------------------------

def test_ear_indices_have_six_points_per_eye() -> None:
    """The EAR formula is defined for exactly p1..p6; a seventh point has no
    place in it."""
    assert len(RIGHT_EYE_EAR) == 6
    assert len(LEFT_EYE_EAR) == 6


def test_every_index_is_within_the_landmark_range() -> None:
    for group in (RIGHT_EYE_EAR, LEFT_EYE_EAR, RIGHT_EYE_RING, LEFT_EYE_RING,
                  IRIS_A, IRIS_B):
        assert group, "an empty index group would draw nothing"
        assert min(group) >= 0
        assert max(group) < NUM_LANDMARKS


def test_the_two_eyes_share_no_index() -> None:
    """One landmark belonging to both eyes would couple the two EAR values and
    make an independent per-eye measurement impossible."""
    assert not set(RIGHT_EYE_RING) & set(LEFT_EYE_RING)
    assert not set(RIGHT_EYE_EAR) & set(LEFT_EYE_EAR)
    assert not set(IRIS_A) & set(IRIS_B)


def test_ear_points_lie_on_their_own_eye_ring() -> None:
    assert set(RIGHT_EYE_EAR) <= set(RIGHT_EYE_RING)
    assert set(LEFT_EYE_EAR) <= set(LEFT_EYE_RING)


def test_indices_within_a_group_are_unique() -> None:
    for group in (RIGHT_EYE_RING, LEFT_EYE_RING, RIGHT_EYE_EAR, LEFT_EYE_EAR):
        assert len(set(group)) == len(group)


def test_iris_binding_is_bound_to_one_of_the_two_measured_blocks() -> None:
    """Guards the empirical result recorded in `landmarks.py`: the binding is
    a measurement, and the two blocks must not both point at the same eye."""
    assert RIGHT_EYE_IRIS == IRIS_A
    assert LEFT_EYE_IRIS == IRIS_B
    assert RIGHT_EYE_IRIS != LEFT_EYE_IRIS


# --------------------------------------------------------------------------
# FaceResult
# --------------------------------------------------------------------------

def test_empty_result_reports_nothing_detected() -> None:
    result = empty_result(timestamp=2.5)
    assert result.detected is False
    assert result.points is None
    assert result.points_3d is None
    assert result.bbox is None
    assert result.face_count == 0
    assert result.blendshapes == {}
    assert result.timestamp == 2.5


def test_empty_result_can_still_carry_a_face_count() -> None:
    """A face that was seen but rejected downstream is not the same thing as
    an empty picture."""
    assert empty_result(timestamp=0.0, face_count=2).face_count == 2


def test_face_result_is_immutable() -> None:
    """One frame's measurement is a value, not a mutable buffer the UI and the
    recorder could edit behind each other's back."""
    result = empty_result(0.0)
    with pytest.raises(FrozenInstanceError):
        result.face_count = 5  # type: ignore[misc]


def test_multiple_faces_flag_follows_the_count() -> None:
    assert empty_result(0.0, face_count=1).multiple_faces is False
    assert empty_result(0.0, face_count=2).multiple_faces is True


# --------------------------------------------------------------------------
# detection
# --------------------------------------------------------------------------

def test_no_face_yields_an_undetected_result() -> None:
    detector, _ = detector_with(FakeRawResult([]))
    result = detector.detect(frame(timestamp=1.0))

    assert result.detected is False
    assert result.points is None
    assert result.face_count == 0
    assert result.timestamp == 1.0


def test_one_face_is_converted_to_pixels_of_the_original_frame() -> None:
    detector, _ = detector_with(FakeRawResult([face(0.25, 0.5, 0.0, 0.0)]))
    result = detector.detect(frame())

    assert result.detected is True
    assert result.points is not None and result.points.shape == (NUM_LANDMARKS, 2)
    assert result.points.dtype == np.float32
    # A degenerate face at a single normalised point: every landmark has to
    # land on the same pixel, and that pixel is x * width, y * height.
    assert result.points[:, 0] == pytest.approx(0.25 * WIDTH)
    assert result.points[:, 1] == pytest.approx(0.5 * HEIGHT)


def test_points_3d_keeps_normalised_coordinates_including_depth() -> None:
    """`pose.py` needs `z`, and it needs it unscaled — mixing pixels and
    normalised units in one array is how a solvePnP call goes silently wrong."""
    detector, _ = detector_with(FakeRawResult([face()]))
    result = detector.detect(frame())

    assert result.points_3d is not None
    assert result.points_3d.shape == (NUM_LANDMARKS, 3)
    assert float(result.points_3d[:, :2].max()) <= 1.0
    assert not np.allclose(result.points_3d[:, 2], 0.0)


def test_bounding_box_stays_inside_the_frame() -> None:
    detector, _ = detector_with(FakeRawResult([face(0.1, 0.2, 0.4, 0.3)]))
    result = detector.detect(frame())

    assert result.bbox is not None
    left, top, width, height = result.bbox
    assert 0 <= left and 0 <= top
    assert width > 0 and height > 0
    assert left + width <= WIDTH
    assert top + height <= HEIGHT


def test_blendshapes_are_exposed_as_a_plain_mapping() -> None:
    raw = FakeRawResult(
        [face()],
        [[FakeCategory("eyeBlinkLeft", 0.25), FakeCategory("eyeBlinkRight", 0.75)]],
    )
    detector, _ = detector_with(raw)
    result = detector.detect(frame())

    assert result.blendshapes == {"eyeBlinkLeft": 0.25, "eyeBlinkRight": 0.75}


def test_missing_blendshapes_are_an_empty_mapping_not_an_error() -> None:
    detector, _ = detector_with(FakeRawResult([face()]))
    assert detector.detect(frame()).blendshapes == {}


def test_inference_time_is_measured_for_the_hud() -> None:
    detector, _ = detector_with(FakeRawResult([face()]))
    assert detector.inference_ms == 0.0
    detector.detect(frame())
    assert detector.inference_ms > 0.0


# --------------------------------------------------------------------------
# several faces
# --------------------------------------------------------------------------

def test_the_largest_face_is_selected_not_the_first() -> None:
    small = face(0.05, 0.05, 0.10, 0.10)
    large = face(0.40, 0.40, 0.40, 0.40)
    detector, _ = detector_with(FakeRawResult([small, large]))
    result = detector.detect(frame())

    assert result.face_count == 2
    assert result.bbox is not None
    assert result.bbox[2] == pytest.approx(0.40 * WIDTH, abs=2)


def test_selection_is_by_area_and_not_by_list_order() -> None:
    """The same two faces in the opposite order must give the same answer —
    MediaPipe promises no stable order, so anything else would make the
    measurement hop between people."""
    small = face(0.05, 0.05, 0.10, 0.10)
    large = face(0.40, 0.40, 0.40, 0.40)

    first, _ = detector_with(FakeRawResult([small, large]))
    second, _ = detector_with(FakeRawResult([large, small]))

    assert first.detect(frame()).bbox == second.detect(frame()).bbox


def test_blendshapes_follow_the_selected_face() -> None:
    small = face(0.05, 0.05, 0.10, 0.10)
    large = face(0.40, 0.40, 0.40, 0.40)
    raw = FakeRawResult(
        [small, large],
        [[FakeCategory("eyeBlinkLeft", 0.1)], [FakeCategory("eyeBlinkLeft", 0.9)]],
    )
    detector, _ = detector_with(raw)

    assert detector.detect(frame()).blendshapes == {"eyeBlinkLeft": 0.9}


def test_a_single_face_is_not_reported_as_multiple() -> None:
    detector, _ = detector_with(FakeRawResult([face()]))
    result = detector.detect(frame())
    assert result.face_count == 1
    assert result.multiple_faces is False


# --------------------------------------------------------------------------
# timestamps — the most likely runtime crash in this module
# --------------------------------------------------------------------------

def test_two_frames_in_the_same_millisecond_still_advance_the_timestamp() -> None:
    """At 30 FPS this happens routinely, and `detect_for_video` raises on it.
    The fake raises too, so a wrapper without the `+1` fails right here."""
    detector, fake = detector_with(FakeRawResult([]), FakeRawResult([]))

    detector.detect(frame(timestamp=10.0000, index=0))
    detector.detect(frame(timestamp=10.0004, index=1))  # same millisecond

    assert len(fake.timestamps) == 2
    assert fake.timestamps[1] > fake.timestamps[0]


def test_a_timestamp_going_backwards_is_forced_forwards() -> None:
    """A source that restarts its clock — a looping video file — must not take
    the detector down with it."""
    detector, fake = detector_with(FakeRawResult([]), FakeRawResult([]))

    detector.detect(frame(timestamp=50.0))
    detector.detect(frame(timestamp=1.0))

    assert fake.timestamps[1] > fake.timestamps[0]


def test_timestamps_track_real_time_when_frames_are_far_apart() -> None:
    """The `+1` is a floor, not a counter: a real gap has to survive, or the
    millisecond scale would drift away from wall clock over a long run."""
    detector, fake = detector_with(FakeRawResult([]), FakeRawResult([]))

    detector.detect(frame(timestamp=100.0))
    detector.detect(frame(timestamp=101.5))

    assert fake.timestamps[1] - fake.timestamps[0] == 1500


def test_many_identical_timestamps_stay_strictly_increasing() -> None:
    results = [FakeRawResult([]) for _ in range(20)]
    detector, fake = detector_with(*results)
    for index in range(20):
        detector.detect(frame(timestamp=7.0, index=index))

    assert fake.timestamps == sorted(set(fake.timestamps))
    assert len(fake.timestamps) == 20


# --------------------------------------------------------------------------
# lifecycle
# --------------------------------------------------------------------------

def test_missing_model_file_raises_a_localized_error(tmp_path: Path) -> None:
    """A bare `FileNotFoundError` would reach the user as a traceback; the
    prototype tells them to run `fetch_model.py` instead, in their language."""
    with pytest.raises(ModelError) as info:
        FaceLandmarkDetector(model_path=tmp_path / "absent.task")

    assert info.value.key == "model.missing"
    assert isinstance(info.value, LocalizedError)
    assert "fetch_model.py" in info.value.localize(Translator("de"))
    assert "fetch_model.py" in info.value.localize(Translator("en"))


def test_close_is_idempotent() -> None:
    detector, fake = detector_with(FakeRawResult([]))
    detector.close()
    detector.close()
    assert fake.close_calls == 1


def test_context_manager_closes_the_landmarker() -> None:
    fake = FakeLandmarker([FakeRawResult([])])
    with FaceLandmarkDetector(landmarker=fake) as detector:
        assert detector.detect(frame()).detected is False
    assert fake.close_calls == 1


def test_context_manager_closes_even_when_the_body_raises() -> None:
    fake = FakeLandmarker([FakeRawResult([])])
    with pytest.raises(RuntimeError):
        with FaceLandmarkDetector(landmarker=fake):
            raise RuntimeError("boom")
    assert fake.close_calls == 1


def test_detecting_after_close_fails_loudly() -> None:
    detector, _ = detector_with(FakeRawResult([]))
    detector.close()
    with pytest.raises(RuntimeError):
        detector.detect(frame())


def test_default_model_path_points_at_the_repository_model() -> None:
    detector, _ = detector_with(FakeRawResult([]))
    assert detector.model_path == DEFAULT_MODEL_PATH
    assert DEFAULT_MODEL_PATH.name == "face_landmarker.task"


def test_default_allows_more_than_one_face() -> None:
    """A detector limited to one face cannot tell one person from three, and
    Aufgabe 2 requires the count to be reported."""
    detector, _ = detector_with(FakeRawResult([]))
    assert detector.max_faces >= 2


# --------------------------------------------------------------------------
# bounding_box
# --------------------------------------------------------------------------

def test_bounding_box_encloses_the_points() -> None:
    points = np.array([[10.0, 20.0], [110.0, 90.0], [50.0, 70.0]], dtype=np.float32)
    left, top, width, height = bounding_box(points, 640, 480)
    assert left <= 10 and top <= 20
    assert left + width >= 110 and top + height >= 90


def test_bounding_box_is_clipped_to_the_frame() -> None:
    """MediaPipe reports landmarks outside the image when the face is at the
    edge. The box is clipped so it can be drawn; the points are not, so the
    geometry PLAN-03 measures stays untouched."""
    points = np.array([[-50.0, -30.0], [900.0, 700.0]], dtype=np.float32)
    left, top, width, height = bounding_box(points, 640, 480)
    assert (left, top) == (0, 0)
    assert left + width <= 640
    assert top + height <= 480


def test_bounding_box_of_a_single_point_is_still_drawable() -> None:
    points = np.array([[100.0, 100.0]], dtype=np.float32)
    _, _, width, height = bounding_box(points, 640, 480)
    assert width >= 1 and height >= 1


# --------------------------------------------------------------------------
# architecture guards
# --------------------------------------------------------------------------

def test_landmarks_module_stays_ui_free_and_silent() -> None:
    """`src/blinkdetect/` knows nothing about Tkinter and formats no sentence
    for a human — the module raises message keys instead."""
    source = (REPO_ROOT / "src" / "blinkdetect" / "landmarks.py").read_text(
        encoding="utf-8")
    assert "tkinter" not in source
    assert "print(" not in source


def test_only_landmarks_imports_mediapipe() -> None:
    """The wrapper exists so that swapping the detector touches one file. A
    second import of MediaPipe anywhere in the core would defeat it."""
    package = REPO_ROOT / "src" / "blinkdetect"
    offenders = [
        path.name
        for path in package.rglob("*.py")
        if path.name != "landmarks.py"
        and "mediapipe" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


# --------------------------------------------------------------------------
# integration — the real model on the reference clip
# --------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.skipif(
    not RECORDING.exists() or not DEFAULT_MODEL_PATH.exists(),
    reason="needs recordings/reference_normal.mp4 and the model file")
def test_reference_clip_detects_reliably_and_the_iris_binding_holds() -> None:
    """The one test that can check what only the real model can answer.

    Three claims in a single pass over the clip, because decoding it twice
    would double the runtime for nothing:

    1. the detection rate is at least 90 %,
    2. landmarks stay inside the frame for a seated user,
    3. `RIGHT_EYE_IRIS` really is the eye that `RIGHT_EYE_RING` outlines, and
       that eye really is on the left half of the unmirrored image.
    """
    frames = 0
    hits = 0
    iris_agrees = 0
    rings_ordered = 0
    outside = 0

    with VideoFileSource.open(RECORDING) as source, FaceLandmarkDetector() as detector:
        while (item := source.read()) is not None:
            frames += 1
            result = detector.detect(item)
            if not result.detected:
                continue
            hits += 1
            points = result.points
            assert points is not None

            if not (
                (-1.0 <= points[:, 0]).all() and (points[:, 0] <= source.width).all()
                and (-1.0 <= points[:, 1]).all()
                and (points[:, 1] <= source.height).all()
            ):
                outside += 1

            right_ring = points[list(RIGHT_EYE_RING), 0].mean()
            left_ring = points[list(LEFT_EYE_RING), 0].mean()
            right_iris = points[list(RIGHT_EYE_IRIS), 0].mean()
            rings_ordered += int(right_ring < left_ring)
            iris_agrees += int(
                abs(right_iris - right_ring) < abs(right_iris - left_ring))

    assert frames > 100, "the reference clip is unexpectedly short"
    assert hits / frames >= 0.90, f"detection rate {hits / frames:.1%} is too low"
    assert outside == 0, f"{outside} frames placed a landmark outside the image"
    # Anatomical right sits on the left half of an unmirrored frame. If this
    # ever flips, either the clip is mirrored or rule 2 was broken upstream.
    assert rings_ordered == hits
    assert iris_agrees == hits, (
        "IRIS_A no longer matches RIGHT_EYE_RING — re-measure the binding "
        "before touching the constants")


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="model not fetched")
def test_the_model_loads_from_a_path_with_non_ascii_characters(
    tmp_path: Path
) -> None:
    """MediaPipe's own file opening fails on such a path — measured on this
    machine, `model_asset_path` raised for `Jürgen_مستخدم/`. A Windows user
    name puts exactly that in front of every installed copy, so the model is
    handed over as bytes."""
    folder = tmp_path / "Jürgen_مستخدم"
    folder.mkdir()
    copy = folder / DEFAULT_MODEL_PATH.name
    copy.write_bytes(DEFAULT_MODEL_PATH.read_bytes())
    detector = FaceLandmarkDetector(copy)
    try:
        assert detector.model_path == copy
    finally:
        detector.close()


def test_an_unreadable_model_is_reported_as_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "face_landmarker.task"
    target.write_bytes(b"x")

    def refuse(self: Path) -> bytes:
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "read_bytes", refuse)
    with pytest.raises(ModelError):
        FaceLandmarkDetector(target)
