"""Head orientation, and the gate that decides whether a frame may be measured.

This module exists for one reason: **a downward gaze looks exactly like a
closed eye.** Reading a keyboard drops the eyelid over most of the iris, EAR
collapses, and a prototype without a pose gate reports "geschlossen" for
somebody whose eyes are wide open. That is the single most likely way for this
measurement to be wrong in a way nobody notices, so frames outside the angular
limits are marked invalid instead of being counted.

Method: `cv2.solvePnP` fits a rigid six-point head model to six landmarks and
returns the rotation that maps the model into the camera. The camera is
approximated rather than calibrated — focal length equal to the frame width,
principal point at the image centre, no distortion — which is accurate enough
for a gate, and would not be for a measurement. The angles are therefore
treated as a *criterion*, never as a result.

Sign conventions, measured and not remembered:

* `yaw` > 0 — head turned to the person's **left**
* `pitch` > 0 — looking **up**
* `roll` > 0 — head tilted so the crown moves to the person's left

`tests/test_pose.py` re-derives all three by rotating the model by a known
angle, projecting it through a synthetic pinhole camera and recovering it, so
a convention cannot drift out of the docstring unnoticed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

import cv2
import numpy as np

from blinkdetect.config import PoseSettings

POSE_LANDMARKS: Final[tuple[int, ...]] = (1, 152, 263, 33, 291, 61)
"""Nose tip, chin, left and right eye outer corner, left and right mouth
corner — in the row order of `MODEL_POINTS`. Anatomical labels: 263 and 291
belong to the person's left, 33 and 61 to the person's right."""

MODEL_POINTS: Final[np.ndarray] = np.array(
    [
        (0.0, 0.0, 0.0),        # 1   nose tip
        (0.0, -63.6, -12.5),    # 152 chin
        (43.3, 32.7, -26.0),    # 263 left eye, outer corner
        (-43.3, 32.7, -26.0),   # 33  right eye, outer corner
        (28.9, -28.9, -24.1),   # 291 left mouth corner
        (-28.9, -28.9, -24.1),  # 61  right mouth corner
    ],
    dtype=np.float64,
)
"""A generic adult head in millimetres. Origin at the nose tip, `y` up, `z`
pointing out of the face towards the camera, `x` towards the **viewer's**
right — which is the person's *left*, because an unmirrored frame shows the
person's left eye at the larger image x.

That last sentence is the whole subtlety, and it was measured rather than
assumed. Pairing index 33 (the person's right eye, at the *small* image x)
with a positive model x makes the point set left-handed, and `solvePnP` then
returns the mirror solution: fitted over 150 frames of
`recordings/reference_normal.mp4` it produced a seated, forward-looking user
with a yaw wrapping across the full ±180° range and a roll of 178°, at exactly
the same 4.7 px reprojection error — the mirror of a bilaterally symmetric
face fits just as well as the face does. With the signs as written above the
same frames give yaw +5.1° ± 4.5°, pitch −1.7° ± 0.9°, roll −2.3° ± 0.4°,
which is what a person sitting in front of a laptop actually looks like.
"""

_MIN_SPREAD: Final[float] = 1e-3
"""Minimum extent of the six image points, in pixels. Below it they are
effectively one point, `solvePnP` has nothing to fit, and the result would be
an arbitrary rotation reported with full confidence."""

FRONTAL_ROTATION: Final[np.ndarray] = np.diag([1.0, -1.0, -1.0])
"""Model to camera for a face looking straight into the lens: the model's `y`
points up while the camera's points down, and the model's `z` points at the
camera while the camera's points away from it.

Used as the starting point of the fit, and that is not a micro-optimisation.
**The six model points are strongly near-planar** — their depth spans 26 mm
against roughly 90 mm in width and height, a planarity ratio of 0.26 — which
puts the fit squarely in the two-fold PnP ambiguity: an upright head and an
upside-down one reproject almost identically, so the iterative solver lands on
whichever its DLT initialisation happens to favour, and pixel noise decides
that. Measured over 200 synthetic frames per cell, without a starting guess:

| distance | landmark noise | flipped fits |
|---|---|---|
| 500 mm | 0.0 px | 0 % |
| 500 mm | 0.5 px | 8.5 % |
| 500 mm | 1.0 px | 28.5 % |
| 700 mm | 2.0 px | 54.5 % |

`recordings/reference_normal.mp4` is clean enough that it never flipped across
150 frames, which is exactly why this had to be found on a live camera: with
glasses and ordinary room light the flip is the common case, not the edge one.
"""

MAX_UPRIGHT_ROLL_DEG: Final[float] = 90.0
"""Beyond this the fitted head is upside down, which for somebody sitting at a
laptop means the solver landed in the mirror basin rather than that the person
did. Such a fit is reported as a failure instead of as an angle — see
`estimate_pose`. This is a sanity bound on the *solver*, not a gate on the
user's head, so it does not belong in `PoseSettings` next to the two limits
that are."""


@dataclass(frozen=True)
class HeadPose:
    """Three angles in degrees, plus the limits they are judged against.

    The limits travel with the pose rather than being looked up by the caller,
    so `valid` means the same thing everywhere — the recorder, the HUD and
    PERCLOS cannot end up applying three different gates to the same frame.
    """

    yaw: float
    pitch: float
    roll: float
    settings: PoseSettings = field(default_factory=PoseSettings)

    @property
    def valid(self) -> bool:
        """Whether the eye geometry may be trusted in this frame.

        Roll is deliberately not gated: tilting the head sideways rotates the
        eye in the image plane but does not foreshorten it, and EAR is a ratio
        of two distances that rotate together. Yaw and pitch do foreshorten it,
        and pitch additionally lowers the lid.
        """
        return (
            abs(self.yaw) <= self.settings.max_yaw_deg
            and abs(self.pitch) <= self.settings.max_pitch_deg
        )


def estimate_pose(
    points: np.ndarray,
    image_size: tuple[int, int],
    settings: PoseSettings | None = None,
) -> HeadPose | None:
    """Head pose from a full landmark array, or `None` when it cannot be found.

    `points` is the `(N, 2)` pixel array of `FaceResult.points`; `image_size`
    is `(width, height)` of the frame those pixels came from.

    Returns `None` — never raises — when the fit fails or the input is
    degenerate. A lost pose is an ordinary event in a video stream, and the
    caller has to handle it either way; making it an exception would only move
    the same handling into a `try` block inside the frame loop.
    """
    limits = settings or PoseSettings()
    image_points = _image_points(points)
    if image_points is None:
        return None

    width, height = int(image_size[0]), int(image_size[1])
    if width <= 0 or height <= 0:
        return None

    rotation, translation = _initial_guess(image_points, width, height)
    try:
        # `useExtrinsicGuess=True` starts the refinement from an upright,
        # forward-facing head instead of from a DLT estimate. Because the model
        # is near-planar the two basins are almost equally good, so whichever
        # one the fit starts in is the one it stays in — see FRONTAL_ROTATION.
        found, rotation, translation = cv2.solvePnP(
            MODEL_POINTS,
            image_points,
            camera_matrix(width, height),
            np.zeros((4, 1), dtype=np.float64),
            rotation,
            translation,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        return None
    if not found or not np.all(np.isfinite(rotation)):
        return None

    matrix, _ = cv2.Rodrigues(rotation)
    yaw, pitch, roll = _angles(matrix)
    if not all(np.isfinite(value) for value in (yaw, pitch, roll)):
        return None
    if abs(roll) > MAX_UPRIGHT_ROLL_DEG:
        # The starting guess makes this rare rather than impossible. When it
        # does happen the answer is upside down, and no angle at all is better
        # than an angle that is wrong by 180°.
        return None
    return HeadPose(yaw=yaw, pitch=pitch, roll=roll, settings=limits)


def camera_matrix(width: int, height: int) -> np.ndarray:
    """Pinhole intrinsics guessed from the frame size.

    `f = width` corresponds to a horizontal field of view of about 53°, which
    is the common range for a laptop webcam. A wrong focal length biases the
    absolute angles by a few degrees but not their sign or their ordering, and
    the gate only ever asks whether an angle exceeds a limit — so a calibration
    procedure would add a step for the user without changing any decision.
    """
    return np.array(
        [
            [float(width), 0.0, width / 2.0],
            [0.0, float(width), height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _initial_guess(
    image_points: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """An upright, forward-facing head at roughly the right distance.

    The distance comes from the one measurement that is reliable at any pose:
    the eye corners are 86.6 mm apart in the model, so their separation in
    pixels fixes the depth through `z = f · 86.6 / d`. It only has to be close
    enough to put the refinement in the right basin, and a head turned far
    enough for that estimate to be badly wrong is a head the gate rejects
    anyway.
    """
    focal = float(width)
    model_span = float(np.linalg.norm(MODEL_POINTS[2] - MODEL_POINTS[3]))
    pixel_span = float(np.linalg.norm(image_points[2] - image_points[3]))
    depth = focal * model_span / max(pixel_span, 1.0)

    nose = image_points[0]
    translation = np.array(
        [
            [(nose[0] - width / 2.0) * depth / focal],
            [(nose[1] - height / 2.0) * depth / focal],
            [depth],
        ],
        dtype=np.float64,
    )
    rotation, _ = cv2.Rodrigues(FRONTAL_ROTATION)
    return np.ascontiguousarray(rotation), translation


def _angles(matrix: np.ndarray) -> tuple[float, float, float]:
    """Euler angles read off the head's own axis vectors, in degrees.

    Not `decomposeProjectionMatrix`: for a face looking into the camera the
    rotation is close to a half turn about two axes, and every general Euler
    decomposition then reports a frontal head as ±180°, which every tutorial
    patches up with an `if angle > 90: angle -= 180`. Reading the direction the
    face points instead is wrap-free exactly where the prototype operates, near
    frontal, and each line says what it measures.

    Camera frame: `x` right in the image, `y` down, `z` away from the camera.
    """
    forward = matrix @ np.array([0.0, 0.0, 1.0])  # out of the face
    up = matrix @ np.array([0.0, 1.0, 0.0])

    yaw = np.degrees(np.arctan2(forward[0], -forward[2]))
    pitch = np.degrees(np.arctan2(-forward[1], np.hypot(forward[0], forward[2])))
    roll = np.degrees(np.arctan2(up[0], -up[1]))
    return float(yaw), float(pitch), float(roll)


def _image_points(points: np.ndarray) -> np.ndarray | None:
    """The six landmarks as the contiguous float64 array `solvePnP` requires."""
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] < 2 or len(array) <= max(POSE_LANDMARKS):
        return None

    chosen = np.ascontiguousarray(array[list(POSE_LANDMARKS), :2])
    if not np.all(np.isfinite(chosen)):
        return None
    if float(np.max(chosen.max(axis=0) - chosen.min(axis=0))) < _MIN_SPREAD:
        return None
    return chosen
