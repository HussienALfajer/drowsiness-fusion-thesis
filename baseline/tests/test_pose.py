"""Head pose, verified by rotating a head through a known angle.

No webcam and no model file: the six model points are rotated by an angle we
choose, projected through the same pinhole camera `pose.py` assumes, and fed
back in. Whatever comes out has to be the angle that went in. That closes the
loop on the part of `solvePnP` we actually rely on — the **sign** and the
monotonicity of the angles — which is the one thing a docstring cannot be
trusted with, because a mirrored model fits a symmetric face just as well as
the correct one does and produces silently inverted angles.

`estimate_pose` takes a full landmark array, so the synthetic faces here are
built at full length with the six pose landmarks written into their proper
indices and everything else left at an absurd filler value.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from blinkdetect.config import PoseSettings, Settings
from blinkdetect.landmarks import NUM_LANDMARKS
from blinkdetect.pose import (
    MAX_UPRIGHT_ROLL_DEG,
    MODEL_POINTS,
    POSE_LANDMARKS,
    HeadPose,
    camera_matrix,
    estimate_pose,
)

WIDTH = 640
HEIGHT = 480
DISTANCE = 600.0
"""Millimetres from the camera — a normal seating distance at a laptop."""

FILLER = 1000.0


def rotation(yaw_deg: float = 0.0, pitch_deg: float = 0.0,
             roll_deg: float = 0.0) -> np.ndarray:
    """Rotation of the head itself, in its own coordinate system.

    The three parameters are written so that each one *means* what `pose.py`
    reports, rather than being textbook right-handed rotations: positive
    `yaw_deg` turns the face towards the model's +x, positive `pitch_deg`
    raises it, and positive `roll_deg` tips the crown towards +x. Two of the
    three therefore carry the opposite sign to the usual right-hand rule,
    which is the whole reason the convention gets measured here instead of
    being reasoned about in a comment.
    """
    yaw, pitch, roll = np.radians([yaw_deg, pitch_deg, roll_deg])
    # Forward tilts towards +x.
    about_y = np.array([[np.cos(yaw), 0.0, np.sin(yaw)],
                        [0.0, 1.0, 0.0],
                        [-np.sin(yaw), 0.0, np.cos(yaw)]])
    # Forward tilts towards +y, i.e. the face is raised.
    about_x = np.array([[1.0, 0.0, 0.0],
                        [0.0, np.cos(pitch), np.sin(pitch)],
                        [0.0, -np.sin(pitch), np.cos(pitch)]])
    # Up tilts towards +x, i.e. the crown leans to the person's left.
    about_z = np.array([[np.cos(roll), np.sin(roll), 0.0],
                        [-np.sin(roll), np.cos(roll), 0.0],
                        [0.0, 0.0, 1.0]])
    return about_y @ about_x @ about_z


FRONTAL = np.diag([1.0, -1.0, -1.0])
"""Model to camera for a face looking straight into the lens: the model's `y`
points up and the camera's points down, the model's `z` points at the camera
and the camera's points away from it."""


def project(head: np.ndarray = np.eye(3), distance: float = DISTANCE) -> np.ndarray:
    """A synthetic landmark array of a head rotated by `head`.

    The model points are rotated in their own frame, carried into the camera
    frame, moved `distance` in front of the lens and projected through the
    intrinsics `pose.py` builds from the frame size — the same camera on both
    sides, so any discrepancy is in the angle recovery and nowhere else.
    """
    camera_points = (FRONTAL @ head @ MODEL_POINTS.T).T + np.array(
        [0.0, 0.0, distance])
    intrinsics = camera_matrix(WIDTH, HEIGHT)
    projected = (intrinsics @ camera_points.T).T
    pixels = projected[:, :2] / projected[:, 2:3]

    points = np.full((NUM_LANDMARKS, 2), FILLER, dtype=np.float64)
    points[list(POSE_LANDMARKS)] = pixels
    return points


# --------------------------------------------------------------------------
# angles
# --------------------------------------------------------------------------

def test_a_frontal_head_reads_as_zero() -> None:
    pose = estimate_pose(project(), (WIDTH, HEIGHT))
    assert pose is not None
    assert abs(pose.yaw) < 5.0
    assert abs(pose.pitch) < 5.0
    assert abs(pose.roll) < 5.0


@pytest.mark.parametrize("angle", [-30.0, -15.0, -5.0, 5.0, 15.0, 30.0])
def test_yaw_is_recovered_with_the_right_sign(angle: float) -> None:
    """Positive yaw is the head turned to the person's left.

    The model's +x is the viewer's right, which is the person's left, so a
    positive rotation about the model's up axis points the face there.
    """
    pose = estimate_pose(project(rotation(yaw_deg=angle)), (WIDTH, HEIGHT))
    assert pose is not None
    assert pose.yaw == pytest.approx(angle, abs=1.0)


def test_yaw_changes_monotonically(  ) -> None:
    """Not just the sign: the angle has to increase all the way across the
    range, which is what rules out a decomposition that wraps at ±180°."""
    angles = [-40.0, -20.0, 0.0, 20.0, 40.0]
    measured = []
    for angle in angles:
        pose = estimate_pose(project(rotation(yaw_deg=angle)), (WIDTH, HEIGHT))
        assert pose is not None
        measured.append(pose.yaw)
    assert measured == sorted(measured)
    assert all(abs(b - a) > 10.0 for a, b in zip(measured, measured[1:]))


@pytest.mark.parametrize("angle", [-20.0, -10.0, 10.0, 20.0])
def test_pitch_is_recovered_with_the_right_sign(angle: float) -> None:
    """Positive pitch is looking up — the case the gate exists for is the
    negative one, a person reading their keyboard."""
    pose = estimate_pose(project(rotation(pitch_deg=angle)), (WIDTH, HEIGHT))
    assert pose is not None
    assert pose.pitch == pytest.approx(angle, abs=1.5)


@pytest.mark.parametrize("angle", [-25.0, 25.0])
def test_roll_is_recovered_with_the_right_sign(angle: float) -> None:
    pose = estimate_pose(project(rotation(roll_deg=angle)), (WIDTH, HEIGHT))
    assert pose is not None
    assert pose.roll == pytest.approx(angle, abs=1.5)


def test_angles_do_not_depend_on_the_distance_to_the_camera() -> None:
    """A head twice as far away is the same head; the gate must not move."""
    near = estimate_pose(project(rotation(yaw_deg=18.0), distance=400.0),
                         (WIDTH, HEIGHT))
    far = estimate_pose(project(rotation(yaw_deg=18.0), distance=1200.0),
                        (WIDTH, HEIGHT))
    assert near is not None and far is not None
    assert near.yaw == pytest.approx(far.yaw, abs=2.0)


def test_the_mirrored_pairing_fails_silently_and_is_caught_by_the_gate() -> None:
    """The trap this module was written around.

    Pairing each eye corner with the model point of the *other* eye is what
    happens if the anatomical labels are taken for image sides. Because the
    model is bilaterally symmetric, mirroring the image x of the six landmarks
    is exactly that mistake — and it does not raise, does not return `None`,
    and does not cost any reprojection error. It silently returns the flip
    solution: a head reported as facing away from the camera and upside down.

    That is not a hypothetical. Fitting the model with its x signs swapped over
    150 frames of `recordings/reference_normal.mp4` produced a yaw wrapping
    across the whole ±180° range and a roll of 178° for a person sitting still
    and looking at the screen, at the same 4.7 px reprojection error as the
    correct pairing. Nothing but this test stands between that and the docs.
    """
    points = project(rotation(yaw_deg=20.0))
    mirrored = points.copy()
    mirrored[list(POSE_LANDMARKS), 0] = (WIDTH - 1) - points[
        list(POSE_LANDMARKS), 0]

    upright = estimate_pose(points, (WIDTH, HEIGHT))
    flipped = estimate_pose(mirrored, (WIDTH, HEIGHT))
    assert upright is not None and flipped is not None

    assert upright.yaw == pytest.approx(20.0, abs=1.0)
    assert abs(upright.roll) < 5.0
    assert upright.valid

    # With the fit seeded upright, the mirror mistake no longer shows up as a
    # 180° roll — it shows up as a head turned right around, away from the
    # camera. Either way it is nowhere near the true angle, and either way the
    # gate is the safety net: a mirrored pairing can never pass as a
    # measurement, whatever else goes wrong upstream.
    assert abs(flipped.yaw) > 90.0, "the mirrored fit should face away"
    assert abs(flipped.yaw - upright.yaw) > 45.0
    assert not flipped.valid


# --------------------------------------------------------------------------
# the validity gate
# --------------------------------------------------------------------------

def test_valid_inside_the_limits() -> None:
    limits = PoseSettings(max_yaw_deg=25.0, max_pitch_deg=20.0)
    assert HeadPose(0.0, 0.0, 0.0, limits).valid
    assert HeadPose(24.9, 19.9, 80.0, limits).valid


@pytest.mark.parametrize("yaw,pitch", [
    (25.1, 0.0), (-25.1, 0.0), (0.0, 20.1), (0.0, -20.1),
])
def test_invalid_outside_the_limits(yaw: float, pitch: float) -> None:
    limits = PoseSettings(max_yaw_deg=25.0, max_pitch_deg=20.0)
    assert not HeadPose(yaw, pitch, 0.0, limits).valid


@pytest.mark.parametrize("yaw,pitch", [(25.0, 0.0), (0.0, 20.0), (-25.0, -20.0)])
def test_the_limit_itself_still_counts_as_valid(yaw: float, pitch: float) -> None:
    """The gate flips exactly at the configured value, not one degree early."""
    assert HeadPose(yaw, pitch, 0.0, PoseSettings(25.0, 20.0)).valid


def test_roll_is_not_gated() -> None:
    """Tilting the head rotates the eye in the image plane; EAR is a ratio of
    two distances that rotate together, so it does not care."""
    assert HeadPose(0.0, 0.0, 60.0, PoseSettings()).valid


def test_limits_come_from_the_settings() -> None:
    strict = replace(PoseSettings(), max_yaw_deg=5.0)
    assert HeadPose(10.0, 0.0, 0.0, PoseSettings()).valid
    assert not HeadPose(10.0, 0.0, 0.0, strict).valid


def test_estimate_pose_passes_the_settings_through() -> None:
    strict = PoseSettings(max_yaw_deg=1.0, max_pitch_deg=1.0)
    pose = estimate_pose(project(rotation(yaw_deg=20.0)), (WIDTH, HEIGHT), strict)
    assert pose is not None
    assert pose.settings == strict
    assert not pose.valid


def test_defaults_come_from_the_settings_tree() -> None:
    """No angle limit is written down in `pose.py`."""
    pose = estimate_pose(project(), (WIDTH, HEIGHT))
    assert pose is not None
    assert pose.settings == Settings().pose


def test_head_pose_is_immutable() -> None:
    with pytest.raises(FrozenInstanceError):
        HeadPose(0.0, 0.0, 0.0).yaw = 10.0  # type: ignore[misc]


# --------------------------------------------------------------------------
# degenerate input
# --------------------------------------------------------------------------

def test_identical_points_return_none() -> None:
    """No exception: a lost pose is an ordinary event in a video stream."""
    points = np.zeros((NUM_LANDMARKS, 2), dtype=np.float64)
    assert estimate_pose(points, (WIDTH, HEIGHT)) is None


def test_too_short_an_array_returns_none() -> None:
    assert estimate_pose(np.zeros((10, 2)), (WIDTH, HEIGHT)) is None


def test_wrong_array_shape_returns_none() -> None:
    assert estimate_pose(np.zeros(NUM_LANDMARKS), (WIDTH, HEIGHT)) is None


def test_non_finite_points_return_none() -> None:
    points = project()
    points[POSE_LANDMARKS[0]] = (np.nan, np.nan)
    assert estimate_pose(points, (WIDTH, HEIGHT)) is None


@pytest.mark.parametrize("size", [(0, 480), (640, 0), (-640, 480)])
def test_an_empty_frame_size_returns_none(size) -> None:
    assert estimate_pose(project(), size) is None


# --------------------------------------------------------------------------
# camera matrix
# --------------------------------------------------------------------------

def test_camera_matrix_is_centred_on_the_image() -> None:
    intrinsics = camera_matrix(WIDTH, HEIGHT)
    assert intrinsics[0, 0] == pytest.approx(WIDTH)
    assert intrinsics[1, 1] == pytest.approx(WIDTH)
    assert intrinsics[0, 2] == pytest.approx(WIDTH / 2.0)
    assert intrinsics[1, 2] == pytest.approx(HEIGHT / 2.0)
    assert intrinsics[2, 2] == pytest.approx(1.0)


def test_model_points_are_symmetric_around_the_nose() -> None:
    """The two eye corners and the two mouth corners mirror each other, and the
    nose tip is the origin — a lopsided model would bias every yaw."""
    nose, chin, left_eye, right_eye, left_mouth, right_mouth = MODEL_POINTS
    assert tuple(nose) == (0.0, 0.0, 0.0)
    assert chin[0] == 0.0
    assert left_eye[0] == pytest.approx(-right_eye[0])
    assert left_mouth[0] == pytest.approx(-right_mouth[0])
    assert left_eye[1] == pytest.approx(right_eye[1])
    # The person's left is the viewer's right, and therefore the model's +x.
    assert left_eye[0] > 0.0
    assert left_mouth[0] > 0.0


def test_pose_landmarks_match_the_model_rows() -> None:
    assert len(POSE_LANDMARKS) == len(MODEL_POINTS) == 6
    assert POSE_LANDMARKS == (1, 152, 263, 33, 291, 61)


# --------------------------------------------------------------------------
# the near-planar flip — found on a live camera, not on the reference clip
# --------------------------------------------------------------------------

def test_the_model_is_near_planar_which_is_why_the_fit_needs_a_guess() -> None:
    """The property that makes this whole section necessary.

    The six points span only 26 mm in depth against ~90 mm in width and
    height. That near-planarity is what creates the two-fold PnP ambiguity: an
    upright head and an upside-down one reproject almost identically, so the
    solver picks a basin rather than a solution.
    """
    centred = MODEL_POINTS - MODEL_POINTS.mean(axis=0)
    singular = np.linalg.svd(centred, compute_uv=False)
    planarity = singular[2] / singular[0]
    assert planarity < 0.35, (
        "the model became less planar — re-measure the flip rate before "
        "trusting the fit without a starting guess")


@pytest.mark.parametrize("distance,noise", [
    (350.0, 2.0), (500.0, 1.0), (500.0, 2.0), (700.0, 2.0),
])
def test_landmark_noise_never_flips_the_head_upside_down(
    distance: float, noise: float
) -> None:
    """The regression test for the defect the live camera exposed.

    Without a starting guess these settings flipped between 27 % and 55 % of
    the fits: a seated, forward-facing person reported with a roll of 180°,
    and a downward gaze reported as +40° of pitch. The reference clip is clean
    enough that it never flipped in 150 frames, so nothing headless caught it.
    Noise of 1–2 px is what glasses and ordinary room light produce.
    """
    rng = np.random.default_rng(20260821)
    flips = 0
    trials = 60

    for _ in range(trials):
        head = rotation(
            yaw_deg=float(rng.uniform(-15.0, 15.0)),
            pitch_deg=float(rng.uniform(-10.0, 10.0)),
            roll_deg=float(rng.uniform(-8.0, 8.0)),
        )
        points = project(head, distance=distance)
        points[list(POSE_LANDMARKS)] += rng.normal(
            0.0, noise, (len(POSE_LANDMARKS), 2))

        pose = estimate_pose(points, (WIDTH, HEIGHT))
        # An upside-down fit must never be reported as an angle: either the
        # guess kept it upright, or the guard turned it into `None`.
        if pose is not None and abs(pose.roll) > 90.0:
            flips += 1

    assert flips == 0, f"{flips}/{trials} fits came back upside down"


def test_a_starting_guess_does_not_bias_the_answer_towards_frontal() -> None:
    """Seeding the fit at frontal chooses the basin; it must not pull the
    result. Angles well past the gate limits still come back exactly."""
    for angle in (-60.0, -30.0, 30.0, 60.0):
        for name in ("yaw_deg", "pitch_deg", "roll_deg"):
            pose = estimate_pose(project(rotation(**{name: angle})),
                                 (WIDTH, HEIGHT))
            assert pose is not None
            measured = getattr(pose, name.removesuffix("_deg"))
            assert measured == pytest.approx(angle, abs=1.0)


def test_an_upside_down_fit_is_reported_as_a_failure_not_as_an_angle() -> None:
    """The safety net behind the starting guess.

    A head rolled past 90° is not a person sitting at a laptop; it is the
    solver in the mirror basin. `None` says "no pose", which every caller
    already handles — an angle wrong by 180° is not something anybody handles.
    """
    upright = estimate_pose(project(rotation(roll_deg=45.0)), (WIDTH, HEIGHT))
    assert upright is not None

    upside_down = estimate_pose(project(rotation(roll_deg=170.0)), (WIDTH, HEIGHT))
    assert upside_down is None
    assert MAX_UPRIGHT_ROLL_DEG == 90.0
