"""The whole chain, driven by a detector that never opens a model or a camera.

`BlinkPipeline` is the only place in the project where every stage is visible at
once, so this is where the interactions get tested rather than the stages: what
a lost face does to a blink that straddles it, which warning wins when three
conditions are true at the same time, and whether a frame nobody could measure
still ends up in a percentage.

The synthetic faces are built the way `tests/test_pose.py` builds them — the six
head-model points projected through the same pinhole camera `pose.py` assumes —
and the eyes are then anchored to the *projected* eye corners rather than drawn
independently. Indices 33 and 263 belong to both sets, so drawing the two apart
would either break the pose or break the EAR; anchoring makes one consistent
face out of them, whose eye aspect ratio is whatever the test asked for and
whose head pose is the angle the test asked for.

The filler value for the 470 unused landmarks is deliberately absurd (1000 px):
a wrong index then produces an obviously wrong number instead of a plausible one.
"""
from __future__ import annotations

def test_metrics_appends_immutable_fatigue_default():
    from blinkdetect.pipeline import initial_metrics
    from blinkdetect.fatigue import FatigueLevel
    from dataclasses import FrozenInstanceError
    import pytest
    m = initial_metrics()
    assert m.fatigue.index is None and m.fatigue.level is FatigueLevel.UNKNOWN
    with pytest.raises(FrozenInstanceError):
        m.fatigue.index = 20

from dataclasses import FrozenInstanceError, dataclass, replace
from typing import Iterable, Sequence

import numpy as np
import pytest

from blinkdetect.blink import EyeState
from blinkdetect.calibration import Thresholds
from blinkdetect.camera import Frame
from blinkdetect.config import REPO_ROOT, Settings
from blinkdetect.errors import ModelError
from blinkdetect.i18n import MESSAGES
from blinkdetect.landmarks import NUM_LANDMARKS, FaceResult, empty_result
from blinkdetect.pipeline import (
    STATUS_PRIORITY,
    BlinkPipeline,
    Metrics,
    initial_metrics,
)
from blinkdetect.pose import MODEL_POINTS, POSE_LANDMARKS, camera_matrix
from blinkdetect.yawn import (
    MOUTH_LEFT_CORNER,
    MOUTH_PAIRS,
    MOUTH_RIGHT_CORNER,
    MouthState,
)

WIDTH = 640
HEIGHT = 480
DISTANCE = 600.0
"""Millimetres from the camera — a normal seating distance at a laptop."""

FILLER = 1000.0
EYE_WIDTH = 30.0

FPS = 30.0
STEP = 1.0 / FPS

OPEN_EAR = 0.30
CLOSED_EAR = 0.09
"""The calibrated modes of the reference user, rounded."""

FRONTAL = np.diag([1.0, -1.0, -1.0])

# Anatomical labels throughout: the person's right eye sits at the smaller
# image x of an unmirrored frame.
RIGHT_OUTER, RIGHT_INNER = 33, 133
RIGHT_LID = ((160, 144), (158, 153), (159, 145))
LEFT_OUTER, LEFT_INNER = 263, 362
LEFT_LID = ((385, 380), (387, 373), (386, 374))


# ---------------------------------------------------------------------------
# synthetic faces
# ---------------------------------------------------------------------------

def head_rotation(yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> np.ndarray:
    """Rotation of the head in its own frame, in `pose.py`'s conventions."""
    yaw, pitch = np.radians([yaw_deg, pitch_deg])
    about_y = np.array([[np.cos(yaw), 0.0, np.sin(yaw)],
                        [0.0, 1.0, 0.0],
                        [-np.sin(yaw), 0.0, np.cos(yaw)]])
    about_x = np.array([[1.0, 0.0, 0.0],
                        [0.0, np.cos(pitch), np.sin(pitch)],
                        [0.0, -np.sin(pitch), np.cos(pitch)]])
    return about_y @ about_x


def project(rotation: np.ndarray, distance: float = DISTANCE) -> np.ndarray:
    """The six head-model points as pixels of a `WIDTH x HEIGHT` frame."""
    camera_points = (FRONTAL @ rotation @ MODEL_POINTS.T).T + np.array(
        [0.0, 0.0, distance])
    projected = (camera_matrix(WIDTH, HEIGHT) @ camera_points.T).T
    return projected[:, :2] / projected[:, 2:3]


def write_eye(
    points: np.ndarray,
    outer: int,
    inner: int,
    lid: Sequence[tuple[int, int]],
    direction: float,
    ear: float,
    width: float = EYE_WIDTH,
) -> None:
    """Draws one rectangular eye of aspect ratio `ear` from its outer corner.

    A rectangle `width` wide and `ear * width` tall has an eye aspect ratio of
    exactly `ear` under both the classic and the robust formula, so the value
    the pipeline reports can be compared against the number that went in rather
    than against an earlier version of the same code.
    """
    origin = np.asarray(points[outer], dtype=np.float64)
    height = ear * width
    points[inner] = origin + (direction * width, 0.0)
    for index, (upper, lower) in enumerate(lid):
        offset = direction * width * ((index + 1) / (len(lid) + 1))
        points[upper] = (origin[0] + offset, origin[1] + height / 2.0)
        points[lower] = (origin[0] + offset, origin[1] - height / 2.0)


CLOSED_MAR = 0.01
"""A closed mouth, as measured on this project's recordings (0.003-0.02)."""
YAWN_MAR = 0.6


def write_mouth(points: np.ndarray, mar: float) -> None:
    """Inner lips of aspect ratio `mar`, anchored to the projected corners.

    The mouth corners 61 and 291 belong to the head model as well, so — like
    the eyes — the lips are placed relative to where the pose put them, and the
    opening is measured perpendicular to the line between the corners.
    """
    right = np.asarray(points[MOUTH_RIGHT_CORNER], dtype=np.float64)
    left = np.asarray(points[MOUTH_LEFT_CORNER], dtype=np.float64)
    axis = left - right
    width = float(np.hypot(*axis))
    normal = np.array([-axis[1], axis[0]]) / width
    for position, (upper, lower) in enumerate(MOUTH_PAIRS):
        centre = right + axis * (position + 1) / (len(MOUTH_PAIRS) + 1)
        points[upper] = centre - normal * mar * width / 2.0
        points[lower] = centre + normal * mar * width / 2.0


def face_points(
    ear: float = OPEN_EAR,
    yaw: float = 0.0,
    pitch: float = 0.0,
    ear_left: float | None = None,
    mar: float = CLOSED_MAR,
) -> np.ndarray:
    """A full landmark array: a head at `yaw`/`pitch` with eyes of `ear` and a
    mouth of aspect ratio `mar`."""
    points = np.full((NUM_LANDMARKS, 2), FILLER, dtype=np.float32)
    points[list(POSE_LANDMARKS)] = project(head_rotation(yaw, pitch))
    # The right eye opens towards the larger image x, the left eye towards the
    # smaller one: both inner corners lie between the two outer ones.
    write_eye(points, RIGHT_OUTER, RIGHT_INNER, RIGHT_LID, +1.0, ear)
    write_eye(points, LEFT_OUTER, LEFT_INNER, LEFT_LID, -1.0,
              ear if ear_left is None else ear_left)
    write_mouth(points, mar)
    return points


@dataclass(frozen=True)
class Look:
    """What the fake detector should report for one frame.

    `ear=None` means no face at all. `result` is the escape hatch for the
    malformed inputs, which cannot be described by an angle and an aspect ratio.
    """

    ear: float | None = OPEN_EAR
    yaw: float = 0.0
    pitch: float = 0.0
    face_count: int = 1
    ear_left: float | None = None
    mar: float = CLOSED_MAR
    result: FaceResult | None = None


def to_look(entry) -> Look:
    if isinstance(entry, Look):
        return entry
    if isinstance(entry, FaceResult):
        return Look(result=entry)
    if entry is None:
        return Look(ear=None)
    return Look(ear=float(entry))


class ScriptedDetector:
    """A `FaceLandmarkDetector` stand-in driven by a list, one entry per frame.

    No model file, no MediaPipe graph, no camera: the pipeline cannot tell the
    difference, because everything it is allowed to know arrives as a
    `FaceResult`.
    """

    def __init__(self, plan: Iterable) -> None:
        self.plan = [to_look(entry) for entry in plan]
        self.closed = False
        self.calls = 0

    def detect(self, frame: Frame) -> FaceResult:
        self.calls += 1
        look = self.plan[min(frame.index, len(self.plan) - 1)]
        if look.result is not None:
            return look.result
        if look.ear is None:
            return empty_result(frame.timestamp, face_count=0)
        points = face_points(look.ear, look.yaw, look.pitch, look.ear_left,
                             look.mar)
        return FaceResult(
            points=points,
            points_3d=None,
            bbox=(0, 0, WIDTH, HEIGHT),
            face_count=look.face_count,
            blendshapes={},
            timestamp=frame.timestamp,
        )

    def close(self) -> None:
        self.closed = True


def blank_frame(index: int, timestamp: float, size: tuple[int, int] | None = None
                ) -> Frame:
    width, height = size if size is not None else (WIDTH, HEIGHT)
    return Frame(
        image=np.zeros((height, width, 3), dtype=np.uint8),
        timestamp=timestamp,
        index=index,
    )


def drive(
    pipeline: BlinkPipeline,
    plan: Sequence,
    fps: float = FPS,
    start: float = 0.0,
    size: tuple[int, int] | None = None,
) -> list[Metrics]:
    """One frame per entry of `plan`; returns every `Metrics` in order."""
    return [
        pipeline.process(blank_frame(index, start + index / fps, size))
        for index in range(len(plan))
    ]


def build(plan: Sequence, settings: Settings | None = None,
          thresholds: Thresholds | None = None) -> BlinkPipeline:
    """A pipeline wired to a scripted detector and to nothing else."""
    return BlinkPipeline(
        settings=settings if settings is not None else Settings(),
        detector=ScriptedDetector(plan),  # type: ignore[arg-type]
        thresholds=thresholds,
    )


def segments(pairs: Sequence[tuple], fps: float = FPS) -> list:
    """`(entry, duration in ms)` expanded into one entry per frame."""
    plan: list = []
    for entry, duration_ms in pairs:
        plan.extend([entry] * int(round(duration_ms / 1000.0 * fps)))
    return plan


def calibration_plan(
    seconds: float = 11.0,
    period_ms: float = 1200.0,
    closed_ms: float = 150.0,
    fps: float = FPS,
) -> list:
    """A blinking timeline long enough to calibrate on.

    Five blinks per period of the ten-second window: enough closed frames for
    `mode_split` to find two modes, which is exactly what the live failure in
    PLAN-03 was about.
    """
    plan: list = []
    while len(plan) < int(round(seconds * fps)):
        plan.extend(segments([(CLOSED_EAR, closed_ms),
                              (OPEN_EAR, period_ms - closed_ms)], fps))
    return plan[:int(round(seconds * fps))]


# ---------------------------------------------------------------------------
# the synthetic face itself — guard the fixture before trusting it
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ear", [0.09, 0.20, 0.30])
def test_the_synthetic_face_has_the_requested_eye_aspect_ratio(ear: float) -> None:
    from blinkdetect.ear import eye_openness

    measured = eye_openness(face_points(ear), robust=True)
    assert measured.left == pytest.approx(ear, abs=1e-4)
    assert measured.right == pytest.approx(ear, abs=1e-4)


def test_the_synthetic_face_is_frontal_when_asked_to_be() -> None:
    from blinkdetect.pose import estimate_pose

    pose = estimate_pose(face_points(), (WIDTH, HEIGHT))
    assert pose is not None
    assert pose.yaw == pytest.approx(0.0, abs=1.0)
    assert pose.pitch == pytest.approx(0.0, abs=1.0)
    assert pose.valid is True


def test_the_synthetic_face_can_be_turned_out_of_range() -> None:
    from blinkdetect.pose import estimate_pose

    pose = estimate_pose(face_points(yaw=40.0), (WIDTH, HEIGHT))
    assert pose is not None
    assert pose.yaw == pytest.approx(40.0, abs=2.0)
    assert pose.valid is False


# ---------------------------------------------------------------------------
# one Metrics per frame, internally consistent
# ---------------------------------------------------------------------------

def test_every_frame_produces_one_metrics() -> None:
    plan = [OPEN_EAR] * 20
    pipeline = build(plan)
    results = drive(pipeline, plan)
    assert len(results) == 20
    assert [m.frame_index for m in results] == list(range(20))
    assert all(isinstance(m, Metrics) for m in results)


def test_the_fields_of_a_normal_frame_agree_with_each_other() -> None:
    plan = [OPEN_EAR] * 20
    pipeline = build(plan, thresholds=Thresholds(ear_open=OPEN_EAR,
                                                 ear_closed=CLOSED_EAR))
    metrics = drive(pipeline, plan)[-1]

    assert metrics.face_detected is True
    assert metrics.face_count == 1
    assert metrics.pose is not None
    assert metrics.pose_valid is True
    assert metrics.frame_valid is True
    assert metrics.bridged is False
    assert metrics.ear_mean == pytest.approx(OPEN_EAR, abs=1e-3)
    assert metrics.ear_left == pytest.approx(metrics.ear_right, abs=1e-4)
    assert metrics.openness == pytest.approx(1.0, abs=1e-3)
    assert metrics.eye_state is EyeState.OPEN
    assert metrics.is_closed is False
    assert metrics.blink_count == 0
    assert metrics.status_key == "fatigue.warmup"


def test_the_two_eyes_are_reported_separately() -> None:
    """Averaging first would hide a one-sided shadow and a wink."""
    plan = [Look(ear=OPEN_EAR, ear_left=0.12)] * 10
    pipeline = build(plan)
    metrics = drive(pipeline, plan)[-1]
    assert metrics.ear_right == pytest.approx(OPEN_EAR, abs=1e-3)
    assert metrics.ear_left == pytest.approx(0.12, abs=1e-3)
    assert metrics.ear_mean == pytest.approx((OPEN_EAR + 0.12) / 2.0, abs=1e-3)


def test_fps_is_measured_from_the_frame_timestamps() -> None:
    plan = [OPEN_EAR] * 40
    pipeline = build(plan)
    metrics = drive(pipeline, plan, fps=15.0)[-1]
    assert metrics.fps == pytest.approx(15.0, abs=0.2)


def test_a_blink_is_counted_once_through_the_pipeline() -> None:
    plan = segments([(OPEN_EAR, 500.0), (CLOSED_EAR, 200.0), (OPEN_EAR, 500.0)])
    pipeline = build(plan, thresholds=Thresholds(ear_open=OPEN_EAR,
                                                 ear_closed=CLOSED_EAR))
    results = drive(pipeline, plan)
    events = [m.blink_event for m in results if m.blink_event is not None]
    assert len(events) == 1
    assert events[0].is_blink is True
    assert events[0].duration_ms == pytest.approx(200.0, abs=35.0)
    assert results[-1].blink_count == 1
    assert results[-1].last_blink_duration_ms == pytest.approx(200.0, abs=35.0)


def test_the_blink_event_appears_on_exactly_one_frame() -> None:
    """A row-per-frame export stays consistent with the counter only if the
    event is reported once, on the frame that completed it."""
    plan = segments([(OPEN_EAR, 300.0), (CLOSED_EAR, 200.0), (OPEN_EAR, 500.0)])
    pipeline = build(plan, thresholds=Thresholds(ear_open=OPEN_EAR,
                                                 ear_closed=CLOSED_EAR))
    results = drive(pipeline, plan)
    carrying = [index for index, m in enumerate(results)
                if m.blink_event is not None]
    assert len(carrying) == 1
    counts = [m.blink_count for m in results]
    assert counts[carrying[0]] == 1
    assert counts[carrying[0] - 1] == 0


# ---------------------------------------------------------------------------
# gap bridging
# ---------------------------------------------------------------------------

def test_a_short_dropout_is_bridged() -> None:
    plan = segments([(OPEN_EAR, 300.0), (None, 200.0), (OPEN_EAR, 300.0)])
    pipeline = build(plan, thresholds=Thresholds(ear_open=OPEN_EAR,
                                                 ear_closed=CLOSED_EAR))
    results = drive(pipeline, plan)
    gap = [m for m in results if not m.face_detected]

    assert gap, "the plan must contain a dropout"
    assert all(m.bridged for m in gap)
    assert all(m.frame_valid for m in gap)
    assert all(m.ear_mean == pytest.approx(OPEN_EAR, abs=1e-3) for m in gap)


def test_a_blink_that_straddles_a_dropout_is_still_one_blink() -> None:
    """A 100 ms detector dropout is an artefact, not a physiological event.
    Without bridging the closure would be cut in two and counted twice."""
    plan = segments([
        (OPEN_EAR, 500.0),
        (CLOSED_EAR, 100.0),
        (None, 100.0),        # the face is lost mid-blink
        (CLOSED_EAR, 100.0),
        (OPEN_EAR, 500.0),
    ])
    pipeline = build(plan, thresholds=Thresholds(ear_open=OPEN_EAR,
                                                 ear_closed=CLOSED_EAR))
    results = drive(pipeline, plan)
    assert results[-1].blink_count == 1
    assert results[-1].long_closure_count == 0


def test_a_long_dropout_is_not_bridged() -> None:
    plan = segments([(OPEN_EAR, 300.0), (None, 1000.0), (OPEN_EAR, 300.0)])
    pipeline = build(plan, thresholds=Thresholds(ear_open=OPEN_EAR,
                                                 ear_closed=CLOSED_EAR))
    results = drive(pipeline, plan)
    gap = [m for m in results if not m.face_detected]

    assert any(m.bridged for m in gap), "the first 300 ms are still bridged"
    late = gap[-1]
    assert late.bridged is False
    assert late.frame_valid is False
    assert late.ear_mean is None
    assert late.status_key == "face.not_detected"


def test_perclos_stops_counting_once_the_bridge_expires() -> None:
    plan = segments([(OPEN_EAR, 1000.0), (None, 1000.0)])
    pipeline = build(plan, thresholds=Thresholds(ear_open=OPEN_EAR,
                                                 ear_closed=CLOSED_EAR))
    results = drive(pipeline, plan)

    blind = [m for m in results if not m.face_detected and not m.bridged]
    assert len(blind) > 10
    assert blind[0].perclos.valid_frames == blind[-1].perclos.valid_frames
    assert blind[-1].perclos.total_frames > blind[0].perclos.total_frames


def test_the_bridge_ends_after_gap_bridge_ms() -> None:
    settings = Settings()
    plan = segments([(OPEN_EAR, 300.0), (None, 600.0)])
    pipeline = build(plan, settings=settings,
                     thresholds=Thresholds(ear_open=OPEN_EAR,
                                           ear_closed=CLOSED_EAR))
    results = drive(pipeline, plan)
    lost_at = next(m.timestamp for m in results if not m.face_detected)
    bridged = [m for m in results if m.bridged]
    assert bridged
    span_ms = (bridged[-1].timestamp - lost_at) * 1000.0
    assert span_ms <= settings.blink.gap_bridge_ms


# ---------------------------------------------------------------------------
# PERCLOS inside the pipeline
# ---------------------------------------------------------------------------

def test_open_eyes_give_a_perclos_of_zero() -> None:
    plan = [OPEN_EAR] * 200
    pipeline = build(plan, thresholds=Thresholds(ear_open=OPEN_EAR,
                                                 ear_closed=CLOSED_EAR))
    metrics = drive(pipeline, plan)[-1]
    assert metrics.perclos.percent == pytest.approx(0.0)
    assert metrics.perclos.reliable is True


def test_closed_eyes_give_a_perclos_of_one_hundred() -> None:
    plan = [CLOSED_EAR] * 200
    pipeline = build(plan, thresholds=Thresholds(ear_open=OPEN_EAR,
                                                 ear_closed=CLOSED_EAR))
    metrics = drive(pipeline, plan)[-1]
    assert metrics.perclos.percent == pytest.approx(100.0)


def test_perclos_uses_p80_and_not_the_blink_threshold() -> None:
    """An eye held at 30 % openness is *closed* for the blink detector — it is
    below `t_close` — and **open** for PERCLOS, which asks whether the lid
    covers 80 % of the pupil. Reusing one threshold for both would silently
    redefine one of them, so the two answers are supposed to differ here."""
    thresholds = Thresholds(ear_open=OPEN_EAR, ear_closed=CLOSED_EAR)
    held = CLOSED_EAR + 0.30 * thresholds.separation
    assert held < thresholds.t_close       # the blink machine calls this closed
    assert held > thresholds.perclos_closed  # P80 does not

    plan = [held] * 200
    pipeline = build(plan, thresholds=thresholds)
    results = drive(pipeline, plan)
    assert results[-1].is_closed is True
    assert results[-1].perclos.percent == pytest.approx(0.0)


def test_the_perclos_window_can_be_switched() -> None:
    plan = segments([(CLOSED_EAR, 10_000.0), (OPEN_EAR, 30_000.0)])
    pipeline = build(plan, thresholds=Thresholds(ear_open=OPEN_EAR,
                                                 ear_closed=CLOSED_EAR))
    drive(pipeline, plan)
    wide = pipeline.process(blank_frame(len(plan), 40.0))
    assert wide.perclos.window_s == pytest.approx(60.0)
    assert wide.perclos.percent == pytest.approx(25.0, abs=1.0)

    pipeline.set_perclos_window(30.0)
    narrow = pipeline.process(blank_frame(len(plan) + 1, 40.0 + STEP))
    assert narrow.perclos.window_s == pytest.approx(30.0)
    assert narrow.perclos.percent == pytest.approx(0.0, abs=1.0)


# ---------------------------------------------------------------------------
# status priority
# ---------------------------------------------------------------------------

def test_status_priority_table_is_the_documented_order() -> None:
    assert STATUS_PRIORITY == (
        "model.missing",
        "face.not_detected",
        "status.long_closure_warning",
        "pose.invalid",
        "perclos.unreliable",
        "calibration",
        "face.multiple",
    )


def test_no_face_outranks_everything_below_it() -> None:
    plan = segments([(OPEN_EAR, 300.0), (None, 1000.0)])
    pipeline = build(plan)          # uncalibrated as well
    results = drive(pipeline, plan)
    assert results[-1].status_key == "face.not_detected"


def test_a_turned_head_outranks_a_second_face_and_a_missing_calibration() -> None:
    plan = [Look(ear=OPEN_EAR, yaw=40.0, face_count=2)] * 10
    pipeline = build(plan)          # uncalibrated
    metrics = drive(pipeline, plan)[-1]
    assert metrics.pose_valid is False
    assert metrics.face_count == 2
    assert metrics.calibrated is False
    assert metrics.status_key == "pose.invalid"


def test_an_unreliable_window_outranks_a_missing_calibration() -> None:
    """The current frame is fine; the window it sits in is not."""
    plan = segments([(None, 2000.0)]) + [Look(ear=OPEN_EAR, face_count=2)]
    pipeline = build(plan)
    metrics = drive(pipeline, plan)[-1]
    assert metrics.face_detected is True
    assert metrics.pose_valid is True
    assert metrics.perclos.validity < 0.5
    assert metrics.status_key == "perclos.unreliable"
    assert metrics.status_params["validity"] == int(
        round(metrics.perclos.validity * 100.0))


def test_a_missing_calibration_outranks_a_second_face() -> None:
    plan = [Look(ear=OPEN_EAR, face_count=2)] * 10
    pipeline = build(plan)
    metrics = drive(pipeline, plan)[-1]
    assert metrics.calibrated is False
    assert metrics.status_key == "calibration.skipped"


def test_a_second_face_is_reported_once_nothing_else_is_wrong() -> None:
    plan = [Look(ear=OPEN_EAR, face_count=3)] * 10
    pipeline = build(plan, thresholds=Thresholds(ear_open=OPEN_EAR,
                                                 ear_closed=CLOSED_EAR))
    metrics = drive(pipeline, plan)[-1]
    assert metrics.status_key == "face.multiple"
    assert metrics.status_params == {"count": 3}


def test_a_missing_model_outranks_everything(monkeypatch) -> None:
    """The pipeline still constructs and still produces a `Metrics` — the GUI
    has to be able to open, say which file is missing and point at
    `scripts/fetch_model.py`. Refusing to construct would leave nothing to say
    it with."""
    def refuse(*args, **kwargs):
        raise ModelError("model.missing")

    monkeypatch.setattr("blinkdetect.pipeline.FaceLandmarkDetector", refuse)
    with BlinkPipeline(thresholds=Thresholds(ear_open=OPEN_EAR,
                                             ear_closed=CLOSED_EAR)) as pipeline:
        metrics = pipeline.process(blank_frame(0, 0.0))
    assert metrics.status_key == "model.missing"
    assert metrics.face_detected is False
    assert metrics.frame_valid is False


def test_every_status_key_the_pipeline_can_emit_is_translatable() -> None:
    """A status the catalogue has no entry for would render as `<key>` on
    screen. The slot names in `STATUS_PRIORITY` are not keys themselves."""
    emitted = {
        "model.missing", "face.not_detected", "pose.invalid",
        "perclos.unreliable", "calibration.running", "calibration.skipped",
        "calibration.insufficient", "calibration.too_few", "face.multiple",
    }
    assert emitted <= set(MESSAGES)


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------

def test_an_uncalibrated_pipeline_runs_on_the_literature_defaults() -> None:
    plan = [OPEN_EAR] * 30
    pipeline = build(plan)
    metrics = drive(pipeline, plan)[-1]
    assert metrics.calibrated is False
    assert metrics.calibrating is False
    assert pipeline.thresholds == Thresholds.fallback(Settings().signal)
    assert metrics.status_key == "calibration.skipped"


def test_calibration_suspends_counting_and_then_updates_the_thresholds() -> None:
    plan = calibration_plan()
    pipeline = build(plan)
    pipeline.start_calibration()
    results = drive(pipeline, plan)

    running = [m for m in results if m.calibrating]
    assert running, "the calibration must actually run"
    assert running[0].calibration_progress < running[-1].calibration_progress
    assert all(m.blink_count == 0 for m in running), "counting stays suspended"
    assert all(m.status_key == "calibration.running" for m in running
               if m.face_detected and m.pose_valid)

    assert results[-1].calibrating is False
    assert results[-1].calibrated is True
    assert pipeline.thresholds.ear_open == pytest.approx(OPEN_EAR, abs=0.02)
    assert pipeline.thresholds.ear_closed == pytest.approx(CLOSED_EAR, abs=0.02)


def test_calibration_starts_on_the_first_frame_and_not_on_the_call() -> None:
    """`Calibrator` measures its ten seconds against the clock it was given, and
    this pipeline's clock is the timestamp of the frame being processed. A run
    armed at `t = 0` and fed frames starting at `t = 100_000` — a live camera —
    must still take ten seconds, not finish immediately."""
    plan = calibration_plan()
    pipeline = build(plan)
    pipeline.start_calibration()
    results = drive(pipeline, plan, start=123_456.0)
    assert results[0].calibrating is True
    assert results[0].calibration_progress == pytest.approx(0.0, abs=0.01)
    assert results[-1].calibrating is False


def test_a_calibration_nobody_blinked_in_falls_back_and_says_why() -> None:
    plan = [OPEN_EAR] * int(round(11.0 * FPS))
    pipeline = build(plan)
    pipeline.start_calibration()
    results = drive(pipeline, plan)

    assert results[-1].calibrating is False
    assert results[-1].calibrated is False
    assert results[-1].status_key == "calibration.insufficient"
    assert "separation" in results[-1].status_params
    assert pipeline.thresholds == Thresholds.fallback(Settings().signal)


def test_calibration_clears_the_perclos_window_but_keeps_the_count() -> None:
    """A new threshold does not unblink the person, but it does redefine what
    "closed" meant for every sample still inside the window."""
    plan = segments([(OPEN_EAR, 500.0), (CLOSED_EAR, 200.0), (OPEN_EAR, 500.0)])
    pipeline = build(plan, thresholds=Thresholds(ear_open=OPEN_EAR,
                                                 ear_closed=CLOSED_EAR))
    results = drive(pipeline, plan)
    assert results[-1].blink_count == 1
    assert results[-1].perclos.total_frames > 0

    pipeline.start_calibration()
    after = pipeline.process(blank_frame(len(plan), len(plan) * STEP))
    assert after.blink_count == 1
    assert after.perclos.total_frames == 0


def test_calibration_samples_are_not_gated_on_the_head_pose() -> None:
    """Closing the eyes alone shifts the estimated pitch by about 2°, so gating
    the samples on `pose.valid` drops precisely the closed-eye frames that
    define `ear_closed` — the live failure that cost PLAN-03 a separation of
    0.048. The gate belongs on the measurement, not on the calibration."""
    plan = [Look(ear=entry, pitch=19.0) if isinstance(entry, float) else entry
            for entry in calibration_plan()]
    pipeline = build(plan)
    pipeline.start_calibration()
    results = drive(pipeline, plan)
    assert results[-1].calibrated is True
    assert pipeline.thresholds.separation == pytest.approx(
        OPEN_EAR - CLOSED_EAR, abs=0.03)


# ---------------------------------------------------------------------------
# controls
# ---------------------------------------------------------------------------

def test_reset_measurement_zeroes_the_counters_and_keeps_the_thresholds() -> None:
    plan = segments([(OPEN_EAR, 500.0), (CLOSED_EAR, 200.0), (OPEN_EAR, 500.0)])
    thresholds = Thresholds(ear_open=OPEN_EAR, ear_closed=CLOSED_EAR)
    pipeline = build(plan, thresholds=thresholds)
    results = drive(pipeline, plan)
    assert results[-1].blink_count == 1

    pipeline.reset_measurement()
    after = pipeline.process(blank_frame(len(plan), len(plan) * STEP))
    assert after.blink_count == 0
    assert after.long_closure_count == 0
    assert after.perclos.total_frames <= 1
    assert pipeline.thresholds is thresholds
    assert after.calibrated is True


def test_last_result_is_the_frame_the_overlay_should_draw() -> None:
    plan = [OPEN_EAR, None]
    pipeline = build(plan)
    drive(pipeline, plan[:1])
    assert pipeline.last_result is not None
    assert pipeline.last_result.detected is True
    pipeline.process(blank_frame(1, STEP))
    assert pipeline.last_result is not None
    assert pipeline.last_result.detected is False


def test_close_releases_the_detector_and_is_idempotent() -> None:
    detector = ScriptedDetector([OPEN_EAR])
    pipeline = BlinkPipeline(detector=detector)  # type: ignore[arg-type]
    pipeline.close()
    pipeline.close()
    assert detector.closed is True


def test_the_pipeline_works_as_a_context_manager() -> None:
    detector = ScriptedDetector([OPEN_EAR])
    with BlinkPipeline(detector=detector) as pipeline:  # type: ignore[arg-type]
        assert pipeline.process(blank_frame(0, 0.0)) is not None
    assert detector.closed is True


# ---------------------------------------------------------------------------
# process() never raises
# ---------------------------------------------------------------------------

def malformed_results() -> list[FaceResult]:
    """Inputs no well-behaved detector produces, and one of them will anyway."""
    return [
        FaceResult(points=np.zeros((3, 2), dtype=np.float32), points_3d=None,
                   bbox=None, face_count=1, blendshapes={}, timestamp=0.0),
        FaceResult(points=np.full((NUM_LANDMARKS, 2), np.nan, dtype=np.float32),
                   points_3d=None, bbox=None, face_count=1, blendshapes={},
                   timestamp=0.0),
        FaceResult(points=np.zeros((NUM_LANDMARKS, 2), dtype=np.float32),
                   points_3d=None, bbox=None, face_count=1, blendshapes={},
                   timestamp=0.0),
        FaceResult(points=np.full((NUM_LANDMARKS,), 1.0, dtype=np.float32),
                   points_3d=None, bbox=None, face_count=1, blendshapes={},
                   timestamp=0.0),
        FaceResult(points=None, points_3d=None, bbox=None, face_count=1,
                   blendshapes={}, timestamp=0.0),
    ]


@pytest.mark.parametrize("result", malformed_results())
def test_process_never_raises_on_a_malformed_result(result: FaceResult) -> None:
    plan = [result] * 5
    pipeline = build(plan)
    results = drive(pipeline, plan)
    assert all(isinstance(m, Metrics) for m in results)
    assert results[-1].frame_valid is False


def test_process_never_raises_on_a_zero_size_frame() -> None:
    plan = [OPEN_EAR] * 3
    pipeline = build(plan)
    results = drive(pipeline, plan, size=(0, 0))
    assert all(isinstance(m, Metrics) for m in results)
    assert results[-1].pose is None
    assert results[-1].pose_valid is False
    assert results[-1].frame_valid is False


def test_process_never_raises_while_calibrating_on_malformed_input() -> None:
    plan = [malformed_results()[0]] * int(round(11.0 * FPS))
    pipeline = build(plan)
    pipeline.start_calibration()
    results = drive(pipeline, plan)
    assert results[-1].calibrating is False
    assert results[-1].calibrated is False


def test_a_pose_that_cannot_be_fitted_is_not_an_exception() -> None:
    collapsed = FaceResult(
        points=np.full((NUM_LANDMARKS, 2), 5.0, dtype=np.float32),
        points_3d=None, bbox=None, face_count=1, blendshapes={}, timestamp=0.0)
    plan = [collapsed] * 3
    pipeline = build(plan)
    metrics = drive(pipeline, plan)[-1]
    assert metrics.pose is None
    assert metrics.pose_valid is False
    assert metrics.status_key == "pose.invalid"


# ---------------------------------------------------------------------------
# the Metrics object
# ---------------------------------------------------------------------------

CSV_FIELDS = (
    "timestamp", "frame_index", "fps",
    "ear_left", "ear_right", "ear_mean", "openness",
    "eye_state", "blink_count", "last_blink_duration_ms",
    "blinks_per_minute", "long_closure_count",
    "face_detected", "face_count", "pose_valid", "pose",
    "calibrated", "status_key",
)
"""Every `Metrics` field PLAN-07's twenty-three CSV columns read from.

Pinned here so that removing one shows up as a failure in this plan rather than
as a missing column two plans later."""


def test_metrics_is_immutable() -> None:
    metrics = initial_metrics()
    with pytest.raises(FrozenInstanceError):
        metrics.blink_count = 5  # type: ignore[misc]


@pytest.mark.parametrize("name", CSV_FIELDS)
def test_metrics_carries_every_field_the_csv_export_needs(name: str) -> None:
    assert name in Metrics.__dataclass_fields__


@pytest.mark.parametrize("name", ["percent", "window_s", "valid_frames"])
def test_the_perclos_block_carries_its_csv_fields(name: str) -> None:
    from blinkdetect.perclos import PerclosResult

    assert name in PerclosResult.__dataclass_fields__


def test_initial_metrics_reads_as_absent_and_not_as_zero() -> None:
    """The GUI needs something to render before the first frame arrives, and a
    `None` there would make every formatter grow a special case."""
    metrics = initial_metrics()
    assert metrics.ear_mean is None
    assert metrics.openness is None
    assert metrics.perclos.percent is None
    assert metrics.face_detected is False
    assert metrics.calibrated is False


def test_metrics_of_a_lost_face_says_none_and_not_zero() -> None:
    """`0.0` is a collapsed eye; `None` is a frame with no eye in it. The CSV
    writes those as different cells, so they must not collapse into one here."""
    plan = [None] * 30
    pipeline = build(plan)
    metrics = drive(pipeline, plan)[-1]
    assert metrics.ear_left is None
    assert metrics.ear_right is None
    assert metrics.ear_mean is None
    assert metrics.openness is None


# ---------------------------------------------------------------------------
# integration — the whole pipeline on the reference clip
# ---------------------------------------------------------------------------

RECORDING = REPO_ROOT / "recordings" / "reference_normal.mp4"


@pytest.mark.slow
@pytest.mark.skipif(
    not RECORDING.exists(),
    reason="needs recordings/reference_normal.mp4 and the model file")
def test_reference_clip_perclos_is_plausible() -> None:
    """The one test with a face in it.

    Scripted plans prove the pipeline does what it is told; only a recording
    can show that what it is told matches an eye. This runs the complete chain
    — landmarks, robust EAR, median-3, pose, calibration, the state machine,
    PERCLOS — over `recordings/reference_normal.mp4`.

    **The percentage is not asserted against the plan's 2–15 % band directly,
    for the same reason PLAN-04 could not assert its 5–40 blinks per minute.**
    That band describes a resting person; this clip is a deliberate calibration
    take in which the subject blinks about every 0.8 s, i.e. 69 per minute
    against a resting 15–20. PERCLOS is closed time over valid time, so at four
    times the blink rate it is four times the value, and 16.4 % is the correct
    answer for this recording rather than a threshold placed wrongly.

    What *is* rate-independent, and what this asserts, is the closed time per
    blink and the value the same eye would produce at a resting blink rate —
    which lands inside the plan's band. Plus the two properties a broken P80
    threshold or a broken openness normalisation would destroy: the window
    stays fully valid, and the percentage stays nowhere near 50 %.
    """
    from blinkdetect.camera import VideoFileSource
    from blinkdetect.landmarks import DEFAULT_MODEL_PATH

    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("model file missing")

    settings = Settings()
    with VideoFileSource.open(RECORDING) as source, \
            BlinkPipeline(settings) as pipeline:
        # Media time, not `frame.timestamp`. A file decodes at whatever rate
        # the machine manages — 85 FPS here against the clip's 29.6 — so wall
        # time compresses every blink by a factor of three and drops it under
        # `min_closed_ms`. Measured in PLAN-04: 3 blinks found instead of 55.
        fps = source.container_fps
        assert fps > 0.0, "the container reports no frame rate"
        pipeline.start_calibration()
        metrics: Metrics | None = None
        frames = 0
        while (raw := source.read()) is not None:
            metrics = pipeline.process(replace(raw, timestamp=raw.index / fps))
            frames += 1

    assert metrics is not None
    assert frames > 1000, "the reference clip is unexpectedly short"
    assert pipeline.thresholds.calibrated is True

    perclos = metrics.perclos
    assert perclos.reliable is True
    assert perclos.validity > 0.90, f"validity {perclos.validity:.2%}"
    assert perclos.percent is not None
    assert perclos.percent < 30.0, (
        f"PERCLOS {perclos.percent:.1f} % — anything near 50 % means the P80 "
        "threshold or the openness normalisation is wrong")

    # Rate-independent: how long one blink spends below P80.
    assert metrics.blink_count > 20
    closed_per_blink = perclos.closed_seconds / metrics.blink_count
    assert 0.05 <= closed_per_blink <= 0.30, f"{closed_per_blink * 1000:.0f} ms"

    # The same eye at a resting 17 blinks per minute — the plan's 2–15 % band.
    resting_percent = closed_per_blink * 17.0 / 60.0 * 100.0
    assert 2.0 <= resting_percent <= 15.0, f"{resting_percent:.1f} %"

    # A stable, reproducible property of this recording, pinned so a change in
    # the chain shows up as a number rather than as a feeling.
    assert 10.0 <= perclos.percent <= 22.0, f"{perclos.percent:.1f} %"


# ---------------------------------------------------------------------------
# architecture guards
# ---------------------------------------------------------------------------

def pipeline_source() -> str:
    return (REPO_ROOT / "src" / "blinkdetect" / "pipeline.py").read_text(
        encoding="utf-8")


def test_pipeline_stays_ui_free_and_silent() -> None:
    source = pipeline_source()
    assert "tkinter" not in source
    assert "print(" not in source


def test_pipeline_formats_no_sentence() -> None:
    """`status_key` is a key. A pipeline that formatted a sentence would decide
    which language the user reads, which is the one thing the core must not do."""
    source = pipeline_source()
    assert "Translator" not in source
    assert "localize(" not in source


def test_pipeline_reads_no_clock() -> None:
    """Every timestamp arrives on a `Frame`. A `perf_counter()` in here would
    make a recorded clip measure wall time and lose 52 of its 55 blinks."""
    import ast

    tree = ast.parse(pipeline_source())
    names = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    } | {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
    }
    assert "perf_counter" not in names
    assert "monotonic" not in names
    assert not any(
        isinstance(node, ast.Import) and any(a.name == "time" for a in node.names)
        for node in ast.walk(tree)
    )


# ---------------------------------------------------------------------------
# baseline tracking — the blink thresholds follow the open eye
# ---------------------------------------------------------------------------

CALIBRATED = Thresholds(ear_open=OPEN_EAR, ear_closed=CLOSED_EAR)
DRIFTED_EAR = 0.24
"""An open eye that has narrowed after calibration, as on `dim.mp4`, where the
open EAR fell by 18 %."""


def test_the_blink_thresholds_follow_a_narrowing_eye() -> None:
    """Twenty seconds of an eye 20 % narrower than calibrated: the blink pair
    moves down with it, the calibration itself does not."""
    pipeline = build([DRIFTED_EAR], thresholds=CALIBRATED)
    drive(pipeline, [DRIFTED_EAR] * int(20 * FPS))
    assert pipeline.thresholds is CALIBRATED
    tracked = pipeline.blink_thresholds
    assert tracked.ear_open == pytest.approx(DRIFTED_EAR, abs=1e-3)
    assert tracked.ear_closed == CALIBRATED.ear_closed
    assert tracked.t_open < CALIBRATED.t_open


def test_perclos_stays_normalised_against_the_calibration() -> None:
    """A baseline that followed a slowly closing eye would hide exactly the
    drowsiness PERCLOS measures, so openness never uses the tracked value."""
    pipeline = build([DRIFTED_EAR], thresholds=CALIBRATED)
    metrics = drive(pipeline, [DRIFTED_EAR] * int(20 * FPS))
    assert metrics[-1].openness == pytest.approx(
        CALIBRATED.openness(DRIFTED_EAR), abs=1e-3)
    assert metrics[-1].openness < 1.0


def test_tracking_can_be_switched_off() -> None:
    settings = Settings()
    settings = replace(settings, signal=replace(settings.signal, track_baseline=False))
    pipeline = build([DRIFTED_EAR], settings=settings, thresholds=CALIBRATED)
    drive(pipeline, [DRIFTED_EAR] * int(20 * FPS))
    assert pipeline.blink_thresholds is CALIBRATED


def test_the_literature_fallback_is_not_tracked() -> None:
    """Half of a borrowed calibration would be nobody's eye."""
    pipeline = build([DRIFTED_EAR])
    drive(pipeline, [DRIFTED_EAR] * int(20 * FPS))
    assert not pipeline.thresholds.calibrated
    assert pipeline.blink_thresholds is pipeline.thresholds


def test_a_long_closure_does_not_drag_the_baseline_down() -> None:
    """Only frames on which the machine is OPEN are the open eye."""
    plan = segments([(OPEN_EAR, 16000.0), (CLOSED_EAR, 6000.0), (OPEN_EAR, 500.0)])
    pipeline = build(plan, thresholds=CALIBRATED)
    drive(pipeline, plan)
    assert pipeline.blink_thresholds.ear_open == pytest.approx(OPEN_EAR, abs=1e-3)


def test_blinks_are_still_counted_on_the_tracked_thresholds() -> None:
    """The point of following the eye: after the drift the counter still works
    — every blink of the narrowed eye is counted exactly once."""
    plan = segments([(DRIFTED_EAR, 20000.0)]
                    + [(CLOSED_EAR, 150.0), (DRIFTED_EAR, 1500.0)] * 5)
    pipeline = build(plan, thresholds=CALIBRATED)
    metrics = drive(pipeline, plan)
    assert metrics[-1].blink_count == 5


# ---------------------------------------------------------------------------
# the mouth — yawns through the whole chain
# ---------------------------------------------------------------------------

def yawning(mar: float = YAWN_MAR, **kwargs: object) -> Look:
    return Look(mar=mar, **kwargs)  # type: ignore[arg-type]


def test_the_synthetic_mouth_has_the_requested_ratio() -> None:
    """Guard the fixture before trusting it — at a turned head as well."""
    from blinkdetect.yawn import mouth_aspect_ratio

    for yaw in (0.0, 15.0):
        points = face_points(mar=0.45, yaw=yaw)
        assert mouth_aspect_ratio(points) == pytest.approx(0.45, abs=1e-3)


def test_every_frame_with_a_face_reports_its_mouth_ratio() -> None:
    """Held across the 300 ms bridge like the EAR, absent beyond it."""
    plan = segments([(yawning(0.2), 100), (None, 600)])
    metrics = drive(build(plan), plan)
    assert metrics[0].mar == pytest.approx(0.2, abs=1e-3)
    assert metrics[4].bridged and metrics[4].mar == pytest.approx(0.2, abs=1e-3)
    assert metrics[-1].mar is None


def test_a_yawn_is_counted_once_through_the_pipeline() -> None:
    plan = segments([(Look(), 500), (yawning(), 2000), (Look(), 600)])
    metrics = drive(build(plan), plan)
    events = [m.yawn_event for m in metrics if m.yawn_event is not None]
    assert len(events) == 1
    assert metrics[-1].yawn_count == 1
    assert metrics[-1].last_yawn_duration_ms == pytest.approx(2000.0, abs=50.0)
    # The eyes stayed open throughout: a yawn is not a blink.
    assert metrics[-1].blink_count == 0


def test_the_mouth_state_follows_the_opening() -> None:
    plan = segments([(yawning(), 1000)])
    metrics = drive(build(plan), plan)
    assert metrics[-1].mouth_state is MouthState.OPEN


def test_a_yawn_with_the_head_tipped_back_still_counts() -> None:
    """Deliberately not gated on the pose: a yawn routinely tips the head back
    past the pitch limit, and gating would cut it in half."""
    tipped = yawning(pitch=35.0)
    plan = segments([(Look(), 300), (tipped, 2000), (Look(), 600)])
    metrics = drive(build(plan), plan)
    assert not any(m.pose_valid for m in metrics if m.mar is not None
                   and m.mar > 0.3)
    assert metrics[-1].yawn_count == 1


def test_a_short_detector_dropout_does_not_split_a_yawn() -> None:
    """Inside the 300 ms bridge the held sample carries the yawn on."""
    plan = segments([(yawning(), 1200), (None, 150), (yawning(), 1200),
                     (Look(), 600)])
    metrics = drive(build(plan), plan)
    assert metrics[-1].yawn_count == 1


def test_a_long_face_loss_drops_the_yawn_in_progress() -> None:
    plan = segments([(yawning(), 1000), (None, 1500), (yawning(), 500),
                     (Look(), 600)])
    metrics = drive(build(plan), plan)
    assert metrics[-1].yawn_count == 0


def test_speech_does_not_count_as_yawning() -> None:
    """Openings of a few hundred milliseconds, repeated — talking."""
    plan = segments([(yawning(0.4), 300), (Look(), 200)] * 12)
    metrics = drive(build(plan), plan)
    assert metrics[-1].yawn_count == 0


def test_reset_clears_the_yawn_count() -> None:
    plan = segments([(yawning(), 2000), (Look(), 600)])
    pipeline = build(plan)
    drive(pipeline, plan)
    pipeline.reset_measurement()
    after = pipeline.process(blank_frame(len(plan), len(plan) / FPS))
    assert after.yawn_count == 0


# ---------------------------------------------------------------------------
# PLAN-10 — the guided calibration through the pipeline
# ---------------------------------------------------------------------------

from blinkdetect.calibration import CalibrationPhase  # noqa: E402
from blinkdetect.head_posture import HeadPosture  # noqa: E402
from blinkdetect.thresholds import ThresholdName, ThresholdSource  # noqa: E402

OPEN_MOUTH_MAR = 0.7


def guided_plan(
    seconds: float = 20.0, open_mouth: float = OPEN_MOUTH_MAR,
    yaw: float = 4.0, pitch: float = -6.0,
) -> list[Look]:
    """A person following the prompts: blinking for ten seconds, then a
    closed mouth, then a wide-open one from 15 s to 18 s, then at rest.
    The head sits at `(yaw, pitch)` throughout — their neutral pose."""
    eyes = calibration_plan(seconds=seconds)
    plan: list[Look] = []
    for index, ear in enumerate(eyes):
        moment = index / FPS
        mar = open_mouth if 15.0 <= moment < 18.0 else CLOSED_MAR
        plan.append(Look(ear=ear, yaw=yaw, pitch=pitch, mar=mar))
    return plan


def test_counting_resumes_after_the_eye_phase_while_the_mouth_phases_run() -> None:
    """The eye phase ends at ten seconds as it always did; blinks during the
    mouth phases are counted."""
    plan = guided_plan()
    pipeline = build(plan)
    pipeline.start_calibration()
    metrics = drive(pipeline, plan)
    at = {round(item.timestamp, 3): item for item in metrics}
    assert at[9.0].calibrating and at[9.0].calibration_phase is CalibrationPhase.EYES
    assert not at[10.5].calibrating
    assert at[12.0].calibration_phase is CalibrationPhase.MOUTH_CLOSED
    assert at[16.0].calibration_phase is CalibrationPhase.MOUTH_OPEN
    assert at[19.0].calibration_phase is None
    assert at[17.0].blink_count >= at[10.5].blink_count + 4


def test_the_wide_open_mouth_of_the_calibration_is_not_a_yawn() -> None:
    plan = guided_plan()
    pipeline = build(plan)
    pipeline.start_calibration()
    assert drive(pipeline, plan)[-1].yawn_count == 0


def test_a_calibrated_mouth_sets_the_yawn_threshold() -> None:
    plan = guided_plan()
    pipeline = build(plan)
    pipeline.start_calibration()
    metrics = drive(pipeline, plan)
    personal = pipeline.personal
    assert personal.mouth is not None
    expected = CLOSED_MAR + 0.6 * (OPEN_MOUTH_MAR - CLOSED_MAR)
    assert pipeline.threshold_set.value(ThresholdName.YAWN_MAR) == pytest.approx(
        expected, abs=1e-3)
    assert pipeline.threshold_set.source(ThresholdName.YAWN_MAR) is (
        ThresholdSource.AUTO)
    assert metrics[-1].status_key == "fatigue.warmup"


def test_the_personal_yawn_threshold_counts_what_the_fixed_one_misses() -> None:
    """A mouth that opens to 0.3 for two seconds: below the fixed 0.32, above
    a personal 0.24 calibrated on an opening of 0.4."""
    opening = [Look(mar=0.3)] * int(2 * FPS) + [Look()] * int(1 * FPS)
    plan = guided_plan(open_mouth=0.4) + opening
    pipeline = build(plan)
    pipeline.start_calibration()
    assert drive(pipeline, plan)[-1].yawn_count == 1

    unguided = build(opening)
    assert drive(unguided, opening)[-1].yawn_count == 0


def test_a_mouth_that_never_opened_falls_back_and_says_so() -> None:
    plan = guided_plan(open_mouth=CLOSED_MAR)
    pipeline = build(plan)
    pipeline.start_calibration()
    metrics = drive(pipeline, plan)
    assert pipeline.personal.mouth is None
    assert pipeline.thresholds.calibrated
    assert metrics[-1].status_key == "calibration.mouth_insufficient"
    assert pipeline.threshold_set.source(ThresholdName.YAWN_MAR) is (
        ThresholdSource.FALLBACK)
    assert pipeline.threshold_set.value(ThresholdName.YAWN_MAR) == (
        Settings().yawn.mar_threshold)


def test_the_mouth_prompt_is_the_status_during_the_mouth_phases() -> None:
    plan = guided_plan()
    pipeline = build(plan)
    pipeline.start_calibration()
    at = {round(item.timestamp, 3): item for item in drive(pipeline, plan)}
    assert at[12.0].status_key == "calibration.phase.mouth_closed"
    assert at[16.0].status_key == "calibration.phase.mouth_open"


def test_the_neutral_pose_is_measured_over_the_eye_phase() -> None:
    plan = guided_plan(yaw=6.0, pitch=-8.0)
    pipeline = build(plan)
    pipeline.start_calibration()
    metrics = drive(pipeline, plan)
    neutral = pipeline.neutral_pose
    assert not neutral.fallback
    assert neutral.yaw == pytest.approx(6.0, abs=0.5)
    assert neutral.pitch == pytest.approx(-8.0, abs=0.5)
    # So the same head reads as straight, with a deviation of about zero.
    assert metrics[-1].posture is HeadPosture.STRAIGHT
    assert metrics[-1].dpitch == pytest.approx(0.0, abs=0.5)


def test_posture_is_relative_to_the_neutral_pose_through_the_pipeline() -> None:
    plan = guided_plan(pitch=-8.0) + [Look(pitch=-22.0)] * int(1 * FPS)
    pipeline = build(plan)
    pipeline.start_calibration()
    last = drive(pipeline, plan)[-1]
    assert last.posture is HeadPosture.TILTED_DOWN
    assert last.dpitch == pytest.approx(-14.0, abs=0.7)


def test_a_head_drop_is_counted_once_even_beyond_the_pose_gate() -> None:
    """Pitch -30° is invalid for the eyes (gate at ±20°) — and exactly the
    frames a head drop consists of. 2.5 s down, then back up: one drop."""
    plan = ([Look()] * int(1 * FPS) + [Look(pitch=-30.0)] * int(2.5 * FPS)
            + [Look()] * int(1 * FPS))
    pipeline = build(plan, thresholds=Thresholds(ear_open=OPEN_EAR,
                                                 ear_closed=CLOSED_EAR))
    metrics = drive(pipeline, plan)
    events = [item.head_drop_event for item in metrics if item.head_drop_event]
    assert len(events) == 1
    assert metrics[-1].head_drop_count == 1
    assert any(not item.pose_valid for item in metrics)
    assert events[0].duration_ms == pytest.approx(2500.0, abs=40.0)


def test_a_lost_face_interrupts_a_head_drop() -> None:
    plan = ([Look()] * int(1 * FPS) + [Look(pitch=-30.0)] * int(1.5 * FPS)
            + [None] * int(1 * FPS) + [Look(pitch=-30.0)] * int(1.5 * FPS)
            + [Look()] * int(1 * FPS))
    pipeline = build(plan)
    assert drive(pipeline, plan)[-1].head_drop_count == 0


def test_the_long_closure_warning_fires_while_the_eyes_are_shut() -> None:
    plan = segments([(OPEN_EAR, 1000.0), (CLOSED_EAR, 3000.0), (OPEN_EAR, 1000.0)])
    pipeline = build(plan, thresholds=Thresholds(ear_open=OPEN_EAR,
                                                 ear_closed=CLOSED_EAR))
    metrics = drive(pipeline, plan)
    warned = [item for item in metrics if item.long_closure_warning]
    assert warned
    first = warned[0]
    assert first.timestamp - 1.0 == pytest.approx(1.0, abs=0.1)
    assert first.status_key == "status.long_closure_warning"
    assert first.is_closed
    assert all(item.closure_ms >= 1000.0 - 1e-6 for item in warned)
    assert metrics[-1].long_closure_warning is False
    assert metrics[-1].last_long_closure is not None
    assert metrics[-1].last_long_closure.warning_reached
    assert metrics[-1].long_closure_count == 1 and metrics[-1].blink_count == 0


def test_the_warning_outranks_a_turned_head_but_not_a_lost_face() -> None:
    assert STATUS_PRIORITY.index("face.not_detected") < STATUS_PRIORITY.index(
        "status.long_closure_warning") < STATUS_PRIORITY.index("pose.invalid")


def test_reset_clears_the_head_drops_and_the_last_long_closure() -> None:
    plan = ([Look()] * int(1 * FPS) + [Look(pitch=-30.0)] * int(2.5 * FPS)
            + [Look()] * int(1 * FPS))
    pipeline = build(plan)
    drive(pipeline, plan)
    pipeline.reset_measurement()
    last = drive(pipeline, [Look()] * 3, start=10.0)[-1]
    assert last.head_drop_count == 0 and last.last_long_closure is None


def test_the_threshold_set_starts_as_the_fallback() -> None:
    pipeline = build([OPEN_EAR])
    thresholds = pipeline.threshold_set
    assert thresholds.source(ThresholdName.T_CLOSE) is ThresholdSource.FALLBACK
    assert thresholds.source(ThresholdName.YAWN_MAR) is ThresholdSource.FALLBACK
    assert thresholds.source(ThresholdName.LONG_CLOSURE_WARN_MS) is (
        ThresholdSource.AUTO)
    assert thresholds.value(ThresholdName.T_CLOSE) == pytest.approx(
        pipeline.thresholds.t_close)
