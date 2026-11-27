"""Face and eye landmarks — MediaPipe behind an interface of our own.

Nothing outside this module may import MediaPipe. Everything downstream sees a
`FaceResult`: pixel coordinates, a bounding box, how many faces were in the
picture, and the timestamp of the frame they came from. That boundary is what
lets `ear.py`, `pose.py` and the tests work on plain NumPy arrays, and what
would let the detector be swapped without touching a single later stage.

    with FaceLandmarkDetector() as detector:
        result = detector.detect(frame)
        if result.detected:
            ...

Three rules are implemented here that are painful to discover later:

* **Timestamps must increase strictly.** `detect_for_video` raises when they do
  not, and at 30 FPS two frames regularly land in the same millisecond.
* **Detection runs on the original frame, never on a mirrored one.** A mirrored
  face is still a plausible face, so the model happily assigns its anatomical
  labels to the wrong side and the left and right eye swap without any error.
  Mirroring is a display concern and lives in `overlay.py`.
* **Eye labels follow the person, not the image.** `RIGHT_EYE_*` is the
  person's right eye, which appears on the *left* half of an unmirrored frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import TracebackType
from typing import Any, Final, Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)

from blinkdetect.camera import Frame
from blinkdetect.config import RESOURCE_ROOT
from blinkdetect.errors import ModelError

DEFAULT_MODEL_PATH: Final[Path] = RESOURCE_ROOT / "models" / "face_landmarker.task"

NUM_LANDMARKS: Final[int] = 478
"""468 face points plus the two five-point iris blocks. The bundled
`face_landmarker.task` always refines the iris, so the count is fixed."""

# ---------------------------------------------------------------------------
# Eye landmark indices
#
# Anatomical labelling throughout: RIGHT_* is the person's right eye, which
# appears on the LEFT side of an unmirrored image. The labels follow the
# person, never the image — otherwise "left eye" would mean two different
# things depending on whether the preview happens to be mirrored.
# ---------------------------------------------------------------------------

RIGHT_EYE_EAR: Final[tuple[int, ...]] = (33, 160, 158, 133, 153, 144)
LEFT_EYE_EAR: Final[tuple[int, ...]] = (362, 385, 387, 263, 373, 380)
#                                       p1   p2   p3   p4   p5   p6
"""The six points of Soukupová & Čech, in the order the EAR formula expects:
p1 and p4 are the outer and the inner corner, p2/p3 sit on the upper lid and
p6/p5 opposite them on the lower lid. PLAN-03 consumes them; this plan only
draws them."""

RIGHT_EYE_RING: Final[tuple[int, ...]] = (
    33, 7, 163, 144, 145, 153, 154, 155, 133,
    173, 157, 158, 159, 160, 161, 246,
)
LEFT_EYE_RING: Final[tuple[int, ...]] = (
    362, 382, 381, 380, 374, 373, 390, 249, 263,
    466, 388, 387, 386, 385, 384, 398,
)
"""The full eyelid contour, already in contour order — verified on the
reference clip, where the sequence as written traces the ring exactly once
(largest step between neighbours 7.3 px on a 76 px perimeter). A polyline can
therefore be drawn straight from the tuple, with no sorting."""

IRIS_A: Final[tuple[int, ...]] = (468, 469, 470, 471, 472)
IRIS_B: Final[tuple[int, ...]] = (473, 474, 475, 476, 477)
"""The two raw iris blocks as MediaPipe emits them, centre point first. Which
block belongs to which eye is contradicted across the sources, so it was
measured rather than copied — see `RIGHT_EYE_IRIS` below."""

# Measured on 2026-08-21 over all 1351 frames of
# `recordings/reference_normal.mp4`: the mean x of IRIS_A (318.0 px) matches
# RIGHT_EYE_RING (318.4 px) and not LEFT_EYE_RING (396.1 px) — in 100 % of the
# frames, without a single exception. The same clip cross-checks the labelling
# against MediaPipe's own ARKit-named blendshapes: eyelid closure measured on
# RIGHT_EYE_EAR correlates with `eyeBlinkRight` at -0.994 against -0.983 for
# `eyeBlinkLeft`, and the mirror image of that for the left eye.
# `tests/test_landmarks.py` re-asserts this whenever the clip is present, so a
# future model revision cannot silently swap the two blocks.
RIGHT_EYE_IRIS: Final[tuple[int, ...]] = IRIS_A
LEFT_EYE_IRIS: Final[tuple[int, ...]] = IRIS_B


@dataclass(frozen=True, eq=False)
class FaceResult:
    """What one frame yielded. Immutable, and free of MediaPipe types.

    `points` is in **pixels of the original, unmirrored frame**; `points_3d`
    keeps MediaPipe's normalised coordinates including `z`, which `pose.py`
    needs. Both are `None` when no face was found, so `detected` is the single
    thing callers have to check.

    Equality is disabled for the same reason as on `Frame`: comparing two
    results would compare two NumPy arrays, and that yields an array rather
    than a truth value.
    """

    points: np.ndarray | None
    points_3d: np.ndarray | None
    bbox: tuple[int, int, int, int] | None
    face_count: int
    blendshapes: dict[str, float]
    timestamp: float

    @property
    def detected(self) -> bool:
        return self.points is not None

    @property
    def multiple_faces(self) -> bool:
        """More than one face in the picture — the measurement then applies to
        the largest of them only, and the UI has to say so."""
        return self.face_count > 1


def empty_result(timestamp: float, face_count: int = 0) -> FaceResult:
    """A result carrying no face. Used for lost frames and by later stages."""
    return FaceResult(
        points=None,
        points_3d=None,
        bbox=None,
        face_count=face_count,
        blendshapes={},
        timestamp=timestamp,
    )


class FaceLandmarkDetector:
    """`FaceLandmarker` in VIDEO mode, wrapped so nothing else sees MediaPipe.

    `max_faces` defaults to 2 rather than 1 on purpose: the prototype has to
    *report* that several people are in the picture, and a detector limited to
    one face cannot tell one person apart from three.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        max_faces: int = 2,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        *,
        landmarker: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.max_faces = int(max_faces)
        self._last_ts_ms = -1
        self._inference_ms = 0.0
        # `landmarker` is the test seam: the unit tests inject a stand-in and
        # so never touch the 3.7 MB model or MediaPipe's graph runtime.
        self._landmarker = landmarker if landmarker is not None else self._create(
            min_detection_confidence,
            min_presence_confidence,
            min_tracking_confidence,
        )

    def _create(
        self,
        min_detection_confidence: float,
        min_presence_confidence: float,
        min_tracking_confidence: float,
    ) -> Any:
        if not self.model_path.exists():
            raise ModelError("model.missing")
        # The model is handed over as bytes, not as a path. MediaPipe opens a
        # path with its own native file code, which fails on a path containing
        # non-ASCII characters — a Windows user name such as "Jürgen" or an
        # Arabic one puts exactly that in front of every file of an installed
        # copy of the packaged build. Reading the 3.7 MB here with Python's
        # own I/O sidesteps it at no measurable cost, once per session.
        try:
            model_bytes = self.model_path.read_bytes()
        except OSError as exc:
            raise ModelError("model.missing") from exc
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=RunningMode.VIDEO,
            num_faces=self.max_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            # Costs about half a millisecond and hands every later stage a
            # second, independent opinion on eyelid closure to check EAR
            # against. At 10 ms of a 33 ms budget that is affordable.
            output_face_blendshapes=True,
        )
        try:
            return FaceLandmarker.create_from_options(options)
        except Exception as exc:  # noqa: BLE001 - MediaPipe raises RuntimeError
            # A file that exists but cannot be turned into a graph is a
            # truncated or corrupted download, and the cure is exactly the one
            # `model.missing` already names: run `scripts/fetch_model.py`.
            raise ModelError("model.missing") from exc

    @property
    def inference_ms(self) -> float:
        """Duration of the most recent `detect()` call, for the HUD.

        Measured here rather than in the scripts, so that every entry point
        reports the same number and `scripts/` stay free of measurement code.
        """
        return self._inference_ms

    def detect(self, frame: Frame) -> FaceResult:
        """Landmarks for one frame — always the original, unmirrored image."""
        if self._landmarker is None:
            raise RuntimeError("detector is closed")

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB),
        )
        started = perf_counter()
        raw = self._landmarker.detect_for_video(image, self._next_timestamp(frame))
        self._inference_ms = (perf_counter() - started) * 1000.0
        return self._to_result(raw, frame)

    def _next_timestamp(self, frame: Frame) -> int:
        """Strictly increasing milliseconds.

        `detect_for_video` raises on a timestamp that is not greater than the
        previous one, and at 30 FPS two frames land in the same millisecond
        often enough for that to be a crash rather than an edge case. Forcing
        `+1` costs at most a millisecond of skew, and no threshold in this
        project is sensitive to that.
        """
        stamp = max(self._last_ts_ms + 1, int(frame.timestamp * 1000.0))
        self._last_ts_ms = stamp
        return stamp

    def _to_result(self, raw: Any, frame: Frame) -> FaceResult:
        faces = list(getattr(raw, "face_landmarks", None) or [])
        if not faces:
            return empty_result(frame.timestamp)

        height, width = frame.image.shape[:2]
        candidates = [_to_arrays(face, width, height) for face in faces]
        # The largest bounding box wins, and the choice is made from geometry
        # rather than from list order: MediaPipe promises no stable order, so
        # picking `faces[0]` would make the measurement hop between people
        # whenever that order changed.
        chosen = max(range(len(candidates)), key=lambda i: _area(candidates[i][0]))
        points, points_3d = candidates[chosen]

        return FaceResult(
            points=points,
            points_3d=points_3d,
            bbox=bounding_box(points, width, height),
            face_count=len(faces),
            blendshapes=_blendshapes(raw, chosen),
            timestamp=frame.timestamp,
        )

    def close(self) -> None:
        """Releases the MediaPipe graph. Calling it twice is harmless."""
        landmarker, self._landmarker = self._landmarker, None
        if landmarker is not None:
            landmarker.close()

    def __enter__(self) -> "FaceLandmarkDetector":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def bounding_box(
    points: np.ndarray, width: int, height: int
) -> tuple[int, int, int, int]:
    """Axis-aligned box `(x, y, w, h)` around `points`, clipped to the frame.

    Only the box is clipped, never the points themselves: a landmark just off
    the edge is still the best estimate available, and pulling it inwards
    would quietly bias the eye geometry that PLAN-03 measures.
    """
    left = int(np.floor(points[:, 0].min()))
    top = int(np.floor(points[:, 1].min()))
    right = int(np.ceil(points[:, 0].max()))
    bottom = int(np.ceil(points[:, 1].max()))

    left = max(0, min(left, width - 1))
    top = max(0, min(top, height - 1))
    right = max(left + 1, min(right, width))
    bottom = max(top + 1, min(bottom, height))
    return left, top, right - left, bottom - top


def _to_arrays(
    face: Sequence[Any], width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    normalised = np.array(
        [(point.x, point.y, getattr(point, "z", 0.0)) for point in face],
        dtype=np.float32,
    )
    pixels = normalised[:, :2] * np.array([width, height], dtype=np.float32)
    return np.ascontiguousarray(pixels), normalised


def _area(points: np.ndarray) -> float:
    span = points.max(axis=0) - points.min(axis=0)
    return float(span[0] * span[1])


def _blendshapes(raw: Any, index: int) -> dict[str, float]:
    """ARKit-style scores for the selected face, `{}` when unavailable.

    Empty is a normal state rather than an error: a fake landmarker in the
    tests produces none, and neither does a detector built without them.
    """
    groups = getattr(raw, "face_blendshapes", None) or []
    if index >= len(groups):
        return {}
    return {
        str(category.category_name): float(category.score)
        for category in groups[index]
    }
