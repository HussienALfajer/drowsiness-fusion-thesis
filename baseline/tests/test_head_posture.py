"""Head posture classes, their hysteresis, the head-drop event — and the signs.

The classifier and the detector are driven with synthetic angles and
timestamps: no model, no camera, no clip. The one exception is the sign
convention, which the plan requires to be *measured* rather than assumed —
that test decodes four frames of `recordings/headmove.mp4` and checks each
angle against what the picture shows, and is skipped when the clip is absent.
"""
from __future__ import annotations

import ast
from dataclasses import replace

import numpy as np
import pytest

from blinkdetect.calibration import NeutralPose
from blinkdetect.config import REPO_ROOT, PostureSettings
from blinkdetect.head_posture import (
    POSTURE_KEYS,
    HeadDropDetector,
    HeadPosture,
    PostureClassifier,
    deviation,
)
from blinkdetect.i18n import LANGUAGES, MESSAGES
from blinkdetect.pose import HeadPose

SETTINGS = PostureSettings()
NEUTRAL = NeutralPose(yaw=0.0, pitch=0.0, fallback=False)
FPS = 30.0
HEADMOVE = REPO_ROOT / "recordings" / "headmove.mp4"
MODEL = REPO_ROOT / "models" / "face_landmarker.task"


def pose(yaw: float = 0.0, pitch: float = 0.0) -> HeadPose:
    return HeadPose(yaw=yaw, pitch=pitch, roll=0.0)


def classify(yaw: float, pitch: float, neutral: NeutralPose = NEUTRAL,
             classifier: PostureClassifier | None = None) -> HeadPosture:
    chosen = classifier if classifier is not None else PostureClassifier(SETTINGS)
    return chosen.update(pose(yaw, pitch), neutral)


# ---------------------------------------------------------------------------
# the five classes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("yaw", "pitch", "expected"), [
    (0.0, 0.0, HeadPosture.STRAIGHT),
    (10.0, -8.0, HeadPosture.STRAIGHT),
    (20.0, 0.0, HeadPosture.TURNED_LEFT),     # yaw > 0 is the person's left
    (-20.0, 0.0, HeadPosture.TURNED_RIGHT),
    (0.0, -16.0, HeadPosture.TILTED_DOWN),    # pitch < 0 is down
    (0.0, 16.0, HeadPosture.TILTED_UP),
])
def test_each_class_from_synthetic_angles(
    yaw: float, pitch: float, expected: HeadPosture
) -> None:
    assert classify(yaw, pitch) is expected


def test_the_limits_are_inclusive() -> None:
    assert classify(SETTINGS.turn_deg, 0.0) is HeadPosture.TURNED_LEFT
    assert classify(0.0, -SETTINGS.tilt_deg) is HeadPosture.TILTED_DOWN


def test_no_pose_is_unknown() -> None:
    classifier = PostureClassifier(SETTINGS)
    assert classifier.update(None, NEUTRAL) is HeadPosture.UNKNOWN


def test_the_classes_are_relative_to_the_neutral_pose() -> None:
    """A person whose camera sits above the screen holds pitch -8° while
    looking straight at it (`headmove.mp4`: -5° to -9°). For that person -8°
    is straight and -22° is down; for a neutral of 0°, -14° would already be."""
    sitting_low = NeutralPose(yaw=5.0, pitch=-8.0, fallback=False)
    assert classify(5.0, -8.0, sitting_low) is HeadPosture.STRAIGHT
    assert classify(5.0, -18.0, sitting_low) is HeadPosture.STRAIGHT
    assert classify(5.0, -21.0, sitting_low) is HeadPosture.TILTED_DOWN
    assert classify(5.0, -14.0, NEUTRAL) is HeadPosture.TILTED_DOWN
    assert classify(21.0, -8.0, sitting_low) is HeadPosture.TURNED_LEFT
    assert classify(-11.0, -8.0, sitting_low) is HeadPosture.TURNED_RIGHT


def test_the_deviation_is_pose_minus_neutral() -> None:
    assert deviation(pose(12.0, -3.0), NeutralPose(2.0, -5.0, False)) == (10.0, 2.0)
    assert deviation(None, NEUTRAL) is None


def test_when_both_axes_are_past_their_limit_the_larger_ratio_wins() -> None:
    """Yaw 20° is 1.33 of its 15° limit, pitch -14° is 1.17 of its 12°: turned.
    Pitch -18° is 1.5: tilted."""
    assert classify(20.0, -14.0) is HeadPosture.TURNED_LEFT
    assert classify(20.0, -18.0) is HeadPosture.TILTED_DOWN


# ---------------------------------------------------------------------------
# hysteresis
# ---------------------------------------------------------------------------

def test_a_head_held_at_the_limit_does_not_chatter() -> None:
    """15° ± 1° for three seconds: once turned, it stays turned. Without the
    hysteresis the label would flip on every other frame."""
    classifier = PostureClassifier(SETTINGS)
    rng = np.random.default_rng(3)
    labels = [classify(16.0, 0.0, classifier=classifier)]
    labels += [classify(15.0 + float(rng.uniform(-1.0, 1.0)), 0.0,
                        classifier=classifier) for _ in range(int(3 * FPS))]
    assert set(labels) == {HeadPosture.TURNED_LEFT}


def test_the_control_group_without_hysteresis_chatters() -> None:
    """The same trace with `hysteresis_deg = 0` — the reason the margin exists."""
    classifier = PostureClassifier(replace(SETTINGS, hysteresis_deg=0.0))
    rng = np.random.default_rng(3)
    labels = [classify(15.0 + float(rng.uniform(-1.0, 1.0)), 0.0,
                       classifier=classifier) for _ in range(int(3 * FPS))]
    changes = sum(1 for a, b in zip(labels, labels[1:]) if a is not b)
    assert changes > 10


def test_a_class_is_left_below_the_limit_minus_the_margin() -> None:
    classifier = PostureClassifier(SETTINGS)
    assert classify(16.0, 0.0, classifier=classifier) is HeadPosture.TURNED_LEFT
    assert classify(12.5, 0.0, classifier=classifier) is HeadPosture.TURNED_LEFT
    assert classify(11.5, 0.0, classifier=classifier) is HeadPosture.STRAIGHT


def test_a_held_turn_gives_way_to_a_deeper_tilt() -> None:
    classifier = PostureClassifier(SETTINGS)
    classify(16.0, 0.0, classifier=classifier)
    assert classify(14.0, -20.0, classifier=classifier) is HeadPosture.TILTED_DOWN


@pytest.mark.parametrize("posture", list(HeadPosture))
def test_every_class_names_a_key_in_both_languages(posture: HeadPosture) -> None:
    assert posture.message_key == POSTURE_KEYS[posture]
    assert all(MESSAGES[posture.message_key].get(lang) for lang in LANGUAGES)


# ---------------------------------------------------------------------------
# the head drop
# ---------------------------------------------------------------------------

def drive_drop(
    detector: HeadDropDetector, segments: list[tuple[float | None, float]],
    start: float = 0.0,
) -> list:
    """`(dpitch or None, duration ms)` → the events, one frame per 1/FPS.

    `None` stands for a face lost beyond the bridge, which the pipeline turns
    into `interrupt()`."""
    events = []
    index = 0
    for dpitch, duration_ms in segments:
        for _ in range(int(round(duration_ms / 1000.0 * FPS))):
            moment = start + index / FPS
            if dpitch is None:
                detector.interrupt()
            else:
                event = detector.update(HeadPosture.STRAIGHT, dpitch, moment)
                if event is not None:
                    events.append(event)
            index += 1
    return events


def test_a_drop_of_two_and_a_half_seconds_is_counted_once_at_its_end() -> None:
    detector = HeadDropDetector(SETTINGS)
    frames: list = []
    for dpitch, duration_ms in [(0.0, 1000.0), (-20.0, 2500.0), (0.0, 1000.0)]:
        for _ in range(int(round(duration_ms / 1000.0 * FPS))):
            moment = len(frames) / FPS
            frames.append(detector.update(HeadPosture.TILTED_DOWN, dpitch, moment))
    events = [(index, event) for index, event in enumerate(frames) if event]
    assert len(events) == 1
    index, event = events[0]
    # At the end: after the drop, plus the release confirmation.
    assert index / FPS >= 3.5 + SETTINGS.head_drop_release_ms / 1000.0 - 1 / FPS
    assert event.duration_ms == pytest.approx(2500.0, abs=1000.0 / FPS)
    assert event.max_pitch_deg == pytest.approx(20.0)
    assert detector.count == 1


def test_a_drop_of_one_and_a_half_seconds_is_not_counted() -> None:
    """A glance at the keyboard, not a head that sank and stayed."""
    detector = HeadDropDetector(SETTINGS)
    assert drive_drop(detector, [(0.0, 500.0), (-20.0, 1500.0), (0.0, 1000.0)]) == []
    assert detector.count == 0


def test_a_ten_second_drop_is_one_event() -> None:
    detector = HeadDropDetector(SETTINGS)
    events = drive_drop(detector, [(0.0, 500.0), (-25.0, 10000.0), (0.0, 1000.0)])
    assert len(events) == 1


def test_a_short_lift_inside_a_drop_does_not_split_it() -> None:
    """Shorter than `head_drop_release_ms`: the drop continues."""
    detector = HeadDropDetector(SETTINGS)
    events = drive_drop(detector, [(0.0, 500.0), (-20.0, 1500.0), (0.0, 100.0),
                                   (-20.0, 1500.0), (0.0, 1000.0)])
    assert len(events) == 1
    assert events[0].duration_ms > 3000.0


def test_a_lost_face_interrupts_a_drop_without_counting_it() -> None:
    detector = HeadDropDetector(SETTINGS)
    events = drive_drop(detector, [(0.0, 500.0), (-20.0, 1500.0), (None, 500.0),
                                   (-20.0, 1000.0), (0.0, 1000.0)])
    # Neither half reaches two seconds on its own, and they are not stitched.
    assert events == []
    assert detector.count == 0


def test_a_frame_without_a_pose_neither_starts_nor_ends_a_drop() -> None:
    detector = HeadDropDetector(SETTINGS)
    detector.update(HeadPosture.STRAIGHT, -20.0, 0.0)
    assert detector.active
    assert detector.update(HeadPosture.UNKNOWN, None, 0.5) is None
    assert detector.active


def test_the_drop_angle_can_be_changed() -> None:
    """`HEAD_DROP_DEG` from the threshold panel."""
    detector = HeadDropDetector(SETTINGS)
    detector.set_threshold(25.0)
    assert drive_drop(detector, [(-20.0, 3000.0), (0.0, 1000.0)]) == []
    detector.set_threshold(15.0)
    assert len(drive_drop(detector, [(-20.0, 3000.0), (0.0, 1000.0)],
                          start=10.0)) == 1


def test_reset_clears_the_count() -> None:
    detector = HeadDropDetector(SETTINGS)
    drive_drop(detector, [(-20.0, 3000.0), (0.0, 1000.0)])
    detector.reset()
    assert detector.count == 0 and not detector.active


def test_the_module_reads_no_clock() -> None:
    """Like every state machine here: timestamps arrive as arguments."""
    source = (REPO_ROOT / "src" / "blinkdetect" / "head_posture.py").read_text(
        encoding="utf-8")
    names = {node.attr for node in ast.walk(ast.parse(source))
             if isinstance(node, ast.Attribute)}
    assert "perf_counter" not in names and "time" not in names


# ---------------------------------------------------------------------------
# the sign convention, measured on the recording
# ---------------------------------------------------------------------------

SIGN_FRAMES: dict[int, str] = {
    150: "neutral, looking at the screen",
    299: "head tilted back, chin up",
    668: "turned to the person's left",
    829: "turned to the person's right",
}
"""Picked from a contact sheet of the clip's extreme frames (PLAN-10)."""


@pytest.fixture(scope="module")
def headmove_frames() -> dict[int, tuple[HeadPose, np.ndarray]]:
    if not HEADMOVE.exists():
        pytest.skip(f"recording missing: {HEADMOVE}")
    if not MODEL.exists():
        pytest.skip(f"model missing: {MODEL}")
    import cv2

    from blinkdetect.camera import Frame
    from blinkdetect.landmarks import FaceLandmarkDetector
    from blinkdetect.pose import estimate_pose

    capture = cv2.VideoCapture(str(HEADMOVE))
    images: dict[int, np.ndarray] = {}
    index = 0
    try:
        while index <= max(SIGN_FRAMES):
            ok, image = capture.read()
            if not ok:
                break
            if index in SIGN_FRAMES:
                images[index] = image
            index += 1
    finally:
        capture.release()
    found: dict[int, tuple[HeadPose, np.ndarray]] = {}
    with FaceLandmarkDetector() as detector:
        for number, image in images.items():
            result = detector.detect(Frame(image=image, timestamp=number / FPS,
                                           index=number))
            assert result.detected, f"no face in frame {number}"
            estimated = estimate_pose(
                result.points, (image.shape[1], image.shape[0]))
            assert estimated is not None, f"no pose in frame {number}"
            found[number] = (estimated, np.asarray(result.points))
    return found


def _nose_offsets(points: np.ndarray) -> tuple[float, float]:
    """Nose tip relative to the eye-corner midpoint, in eye spans, in the
    **unmirrored** frame: `(to the larger image x, below the eye line)`."""
    right_eye, left_eye, nose = points[33], points[263], points[1]
    middle = (right_eye + left_eye) / 2.0
    span = float(np.linalg.norm(left_eye - right_eye))
    return (float(nose[0] - middle[0]) / span, float(nose[1] - middle[1]) / span)


def test_positive_yaw_is_the_persons_left_on_the_recording(
    headmove_frames: dict[int, tuple[HeadPose, np.ndarray]]
) -> None:
    """In an unmirrored frame the person's left is the larger image x, so a
    head turned to its own left moves the nose tip that way."""
    left_pose, left_points = headmove_frames[668]
    right_pose, right_points = headmove_frames[829]
    assert left_pose.yaw > 30.0 and _nose_offsets(left_points)[0] > 0.3
    assert right_pose.yaw < -30.0 and _nose_offsets(right_points)[0] < -0.3
    neutral = NeutralPose(yaw=headmove_frames[150][0].yaw,
                          pitch=headmove_frames[150][0].pitch, fallback=False)
    assert PostureClassifier(SETTINGS).update(left_pose, neutral) is (
        HeadPosture.TURNED_LEFT)
    assert PostureClassifier(SETTINGS).update(right_pose, neutral) is (
        HeadPosture.TURNED_RIGHT)


def test_positive_pitch_is_up_on_the_recording(
    headmove_frames: dict[int, tuple[HeadPose, np.ndarray]]
) -> None:
    """With the chin lifted the nose tip rises towards the eye line: 0.32 eye
    spans below it at frame 299 against 0.65 at the neutral frame 150."""
    up_pose, up_points = headmove_frames[299]
    neutral_pose, neutral_points = headmove_frames[150]
    assert up_pose.pitch > neutral_pose.pitch + 10.0
    assert _nose_offsets(up_points)[1] < _nose_offsets(neutral_points)[1] - 0.2
    neutral = NeutralPose(yaw=neutral_pose.yaw, pitch=neutral_pose.pitch,
                          fallback=False)
    assert PostureClassifier(SETTINGS).update(up_pose, neutral) is (
        HeadPosture.TILTED_UP)
