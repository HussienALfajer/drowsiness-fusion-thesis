"""Overlay geometry: the face box, the eyes, and the mirroring rule.

`tests/test_overlay.py` covers the text block. This file covers everything
that has coordinates, and above all the one rule the whole project depends on:
when the preview is mirrored, the image and the landmark coordinates have to
be mirrored **together**. Getting that wrong raises nothing — it silently
draws the right eye's outline over the left eye — which is why it needs a test
rather than a comment.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from blinkdetect.landmarks import (
    LEFT_EYE_EAR,
    LEFT_EYE_RING,
    NUM_LANDMARKS,
    RIGHT_EYE_EAR,
    RIGHT_EYE_RING,
    FaceResult,
    bounding_box,
)
from blinkdetect.overlay import (
    EAR_POINT_COLOR,
    EYE_COLOR,
    FACE_BOX_COLOR,
    MOUTH_COLOR,
    T_CLOSE_COLOR,
    draw_mouth,
    draw_eye,
    draw_face_box,
    draw_landmarks,
    draw_signal_strip,
    mirror_points,
    render_frame,
)

WIDTH = 200
HEIGHT = 160


@pytest.fixture
def canvas() -> np.ndarray:
    """Mid-grey: every overlay colour used here differs from it."""
    return np.full((HEIGHT, WIDTH, 3), 128, dtype=np.uint8)


@pytest.fixture
def points() -> np.ndarray:
    """478 integer-valued landmarks arranged as two eye-sized rings.

    Integers on purpose. Mirroring maps `x` to `width - 1 - x`, which is exact
    for whole pixels; a coordinate of `x.5` would round one way before
    mirroring and the other way after, and the test would then be measuring
    rounding rather than the mirroring rule.
    """
    array = np.zeros((NUM_LANDMARKS, 2), dtype=np.float32)
    # A plausible face: everything inside a box, both eye rings placed as two
    # small circles on the left and the right half of the (unmirrored) face.
    angles = np.linspace(0.0, 2.0 * np.pi, len(RIGHT_EYE_RING), endpoint=False)
    array[:, 0] = np.linspace(60.0, 140.0, NUM_LANDMARKS).round()
    array[:, 1] = np.linspace(40.0, 120.0, NUM_LANDMARKS).round()
    for centre, ring in ((70.0, RIGHT_EYE_RING), (130.0, LEFT_EYE_RING)):
        for slot, index in enumerate(ring):
            array[index, 0] = round(centre + 12.0 * np.cos(angles[slot]))
            array[index, 1] = round(70.0 + 6.0 * np.sin(angles[slot]))
    return array


@pytest.fixture
def result(points: np.ndarray) -> FaceResult:
    return FaceResult(
        points=points,
        points_3d=None,
        bbox=bounding_box(points, WIDTH, HEIGHT),
        face_count=1,
        blendshapes={},
        timestamp=0.0,
    )


def agreement(left: np.ndarray, right: np.ndarray) -> float:
    """Share of pixels that are identical in both images."""
    return float((left == right).all(axis=2).mean())


# --------------------------------------------------------------------------
# mirror_points
# --------------------------------------------------------------------------

def test_mirror_points_is_its_own_inverse() -> None:
    original = np.array([[0.0, 5.0], [17.0, 9.0], [199.0, 1.0]], dtype=np.float32)
    assert np.array_equal(
        mirror_points(mirror_points(original, WIDTH), WIDTH), original)


def test_mirror_points_matches_what_cv2_flip_does_to_a_column() -> None:
    """`x -> width - 1 - x`. Dropping the `-1` puts every drawing one pixel
    off, which looks like jitter and is impossible to spot by eye."""
    original = np.array([[0.0, 0.0], [WIDTH - 1.0, 0.0]], dtype=np.float32)
    mirrored = mirror_points(original, WIDTH)
    assert mirrored[0, 0] == WIDTH - 1
    assert mirrored[1, 0] == 0


def test_mirror_points_leaves_the_input_untouched() -> None:
    original = np.array([[10.0, 20.0]], dtype=np.float32)
    before = original.copy()
    mirror_points(original, WIDTH)
    assert np.array_equal(original, before)


def test_mirror_points_keeps_y_and_z() -> None:
    """`points_3d` carries the depth `pose.py` needs; mirroring must not touch
    it, only the horizontal axis."""
    original = np.array([[10.0, 20.0, -0.3]], dtype=np.float32)
    mirrored = mirror_points(original, WIDTH)
    assert mirrored[0, 1] == 20.0
    assert mirrored[0, 2] == pytest.approx(-0.3)


# --------------------------------------------------------------------------
# draw_face_box
# --------------------------------------------------------------------------

def test_face_box_draws_and_leaves_the_input_alone(canvas: np.ndarray) -> None:
    before = canvas.copy()
    drawn = draw_face_box(canvas, (20, 30, 60, 40))
    assert drawn is not canvas
    assert np.array_equal(canvas, before)
    assert not np.array_equal(drawn, canvas)
    assert (drawn.reshape(-1, 3) == np.array(FACE_BOX_COLOR)).all(axis=1).any()


def test_face_box_of_none_draws_nothing(canvas: np.ndarray) -> None:
    """A frame without a face must not inherit the previous box."""
    assert np.array_equal(draw_face_box(canvas, None), canvas)


def test_face_box_at_the_image_edge_does_not_raise(canvas: np.ndarray) -> None:
    drawn = draw_face_box(canvas, (0, 0, WIDTH, HEIGHT))
    assert drawn.shape == canvas.shape


# --------------------------------------------------------------------------
# draw_landmarks
# --------------------------------------------------------------------------

def test_landmarks_are_drawn_in_the_requested_colour(canvas: np.ndarray) -> None:
    drawn = draw_landmarks(canvas, np.array([[50.0, 60.0]]), None,
                           radius=3, color=(0, 0, 255))
    assert tuple(drawn[60, 50]) == (0, 0, 255)


def test_landmarks_without_points_draw_nothing(canvas: np.ndarray) -> None:
    assert np.array_equal(draw_landmarks(canvas, None), canvas)


def test_landmark_indices_select_a_subset(canvas: np.ndarray,
                                          points: np.ndarray) -> None:
    everything = draw_landmarks(canvas, points, None, radius=1)
    subset = draw_landmarks(canvas, points, RIGHT_EYE_RING, radius=1)
    assert (everything != canvas).sum() > (subset != canvas).sum() > 0


# --------------------------------------------------------------------------
# draw_eye
# --------------------------------------------------------------------------

def test_eye_draws_a_contour_and_its_ear_points(canvas: np.ndarray,
                                                points: np.ndarray) -> None:
    drawn = draw_eye(canvas, points, RIGHT_EYE_RING, RIGHT_EYE_EAR)
    flat = drawn.reshape(-1, 3)
    assert (flat == np.array(EYE_COLOR)).all(axis=1).any(), "no contour drawn"
    assert (flat == np.array(EAR_POINT_COLOR)).all(axis=1).any(), "no EAR points"


def test_eye_label_adds_text_above_the_eye(canvas: np.ndarray,
                                           points: np.ndarray) -> None:
    plain = draw_eye(canvas, points, RIGHT_EYE_RING, RIGHT_EYE_EAR)
    labelled = draw_eye(canvas, points, RIGHT_EYE_RING, RIGHT_EYE_EAR,
                        label="Auge rechts")
    assert (labelled != canvas).sum() > (plain != canvas).sum()


def test_eye_label_with_umlauts_does_not_raise(canvas: np.ndarray,
                                               points: np.ndarray) -> None:
    """The German label is the default one; it must render, not turn into
    question marks."""
    drawn = draw_eye(canvas, points, LEFT_EYE_RING, LEFT_EYE_EAR,
                     label="Auge links (größer)")
    assert not np.array_equal(drawn, canvas)


def test_eye_near_the_top_edge_keeps_its_label_on_screen(
        canvas: np.ndarray, points: np.ndarray) -> None:
    high = points.copy()
    high[:, 1] = 2.0
    drawn = draw_eye(canvas, high, RIGHT_EYE_RING, RIGHT_EYE_EAR, label="oben")
    assert drawn.shape == canvas.shape
    assert not np.array_equal(drawn, canvas)


# --------------------------------------------------------------------------
# render_frame — the mirroring rule
# --------------------------------------------------------------------------

def test_render_frame_mirrored_is_the_horizontal_mirror_of_the_original(
        canvas: np.ndarray, result: FaceResult) -> None:
    """The image and the coordinates have to be mirrored together.

    Agreement is checked at 99.5 % rather than pixel-for-pixel: OpenCV draws
    lines with Bresenham, whose tie-breaking is not perfectly symmetric under
    reflection, so a handful of pixels along the diagonal segments of the eye
    contour legitimately differ. The bug this guards against is worth tens of
    percent, not a handful of pixels — see the negative control below.
    """
    plain = render_frame(canvas, result, mirror=False, lines=[])
    mirrored = render_frame(canvas, result, mirror=True, lines=[])
    assert agreement(cv2.flip(plain, 1), mirrored) > 0.995


def test_mirroring_only_the_image_would_fail_that_check(
        canvas: np.ndarray, result: FaceResult) -> None:
    """The negative control, so the tolerance above cannot hide the defect.

    Flipping the picture but keeping the original coordinates is exactly the
    mistake `render_frame` exists to prevent: it puts the right eye's outline
    on the left eye.
    """
    plain = render_frame(canvas, result, mirror=False, lines=[])
    buggy = render_frame(cv2.flip(canvas, 1), result, mirror=False, lines=[])
    assert agreement(cv2.flip(plain, 1), buggy) < 0.995


def test_render_frame_does_not_modify_the_captured_image(
        canvas: np.ndarray, result: FaceResult) -> None:
    """The recorder and the display must never disagree about what was
    measured, so the frame flows on untouched."""
    before = canvas.copy()
    render_frame(canvas, result, mirror=True, lines=["x"])
    assert np.array_equal(canvas, before)


def test_render_frame_draws_both_eyes(canvas: np.ndarray,
                                      result: FaceResult) -> None:
    """Aufgabe 2 asks for both eyes to be marked, and separately."""
    drawn = render_frame(canvas, result, mirror=False, lines=[])
    left_half = drawn[:, : WIDTH // 2].reshape(-1, 3)
    right_half = drawn[:, WIDTH // 2:].reshape(-1, 3)
    assert (left_half == np.array(EYE_COLOR)).all(axis=1).any()
    assert (right_half == np.array(EYE_COLOR)).all(axis=1).any()


def test_render_frame_without_a_face_draws_only_the_text(
        canvas: np.ndarray) -> None:
    """No stale outline may survive a lost face — the display frame is rebuilt
    from scratch every time."""
    empty = FaceResult(None, None, None, 0, {}, 0.0)
    with_text = render_frame(canvas, empty, mirror=False, lines=["kein Gesicht"])
    without_text = render_frame(canvas, empty, mirror=False, lines=[])

    assert np.array_equal(without_text, canvas)
    assert not np.array_equal(with_text, canvas)
    flat = with_text.reshape(-1, 3)
    assert not (flat == np.array(EYE_COLOR)).all(axis=1).any()


def test_render_frame_accepts_no_result_at_all(canvas: np.ndarray) -> None:
    """The GUI shows frames before the first detection has finished."""
    assert np.array_equal(render_frame(canvas, None, mirror=False, lines=[]),
                          canvas)


def test_show_all_points_draws_more_than_the_eyes(canvas: np.ndarray,
                                                  result: FaceResult) -> None:
    eyes_only = render_frame(canvas, result, mirror=False, lines=[])
    everything = render_frame(canvas, result, mirror=False, lines=[],
                              show_all_points=True)
    assert (everything != canvas).sum() > (eyes_only != canvas).sum()


def test_eye_labels_are_drawn_when_supplied(canvas: np.ndarray,
                                            result: FaceResult) -> None:
    unlabelled = render_frame(canvas, result, mirror=False, lines=[])
    labelled = render_frame(canvas, result, mirror=False, lines=[],
                            eye_labels=("Auge rechts", "Auge links"))
    assert (labelled != canvas).sum() > (unlabelled != canvas).sum()


def label_columns(base: np.ndarray, labelled: np.ndarray) -> np.ndarray:
    """Image columns in which the label changed something."""
    return np.argwhere((base != labelled).any(axis=2))[:, 1]


@pytest.mark.parametrize("mirror", [False, True])
def test_the_two_eye_labels_can_never_overlap(canvas: np.ndarray,
                                              points: np.ndarray,
                                              mirror: bool) -> None:
    """A label is far wider than the gap between the eyes.

    Anchoring both labels the same way makes them collide on any face that is
    not very close to the camera, and "Auge links" then renders on top of
    "Auge rechts" as an unreadable smear. Each label is therefore anchored to
    the *outer* edge of its own eye, so the boxes grow apart. Because the eye
    rings themselves never overlap, that makes a collision impossible rather
    than merely unlikely — in both orientations.
    """
    small = points.copy()
    # Pull the eyes together, the way a face further from the camera does:
    # this is the case the original placement failed on.
    small[:, 0] = (small[:, 0] - 100.0) * 0.35 + 100.0
    result = FaceResult(small.round(), None, bounding_box(small, WIDTH, HEIGHT),
                        1, {}, 0.0)

    base = render_frame(canvas, result, mirror=mirror, lines=[])
    right_only = render_frame(canvas, result, mirror=mirror, lines=[],
                              eye_labels=("Auge rechts", ""))
    left_only = render_frame(canvas, result, mirror=mirror, lines=[],
                             eye_labels=("", "Auge links"))

    right_cols = label_columns(base, right_only)
    left_cols = label_columns(base, left_only)
    assert right_cols.size and left_cols.size, "a label drew nothing at all"
    assert (right_cols.max() < left_cols.min()
            or left_cols.max() < right_cols.min())


def test_a_label_stays_on_screen_for_a_face_at_the_edge(
        canvas: np.ndarray, points: np.ndarray) -> None:
    """Anchoring outwards must not push the text off the picture."""
    edge = points.copy()
    edge[:, 0] = np.clip(edge[:, 0] - 55.0, 0.0, WIDTH - 1.0).round()
    result = FaceResult(edge, None, bounding_box(edge, WIDTH, HEIGHT),
                        1, {}, 0.0)

    base = render_frame(canvas, result, mirror=False, lines=[])
    labelled = render_frame(canvas, result, mirror=False, lines=[],
                            eye_labels=("Auge rechts", "Auge links"))
    columns = label_columns(base, labelled)
    assert columns.size
    assert columns.min() >= 0 and columns.max() < WIDTH


def test_label_anchor_decides_which_side_the_text_grows_towards(
        canvas: np.ndarray, points: np.ndarray) -> None:
    left_anchored = draw_eye(canvas, points, RIGHT_EYE_RING, RIGHT_EYE_EAR,
                             label="Auge rechts", label_anchor="left")
    right_anchored = draw_eye(canvas, points, RIGHT_EYE_RING, RIGHT_EYE_EAR,
                              label="Auge rechts", label_anchor="right")
    plain = draw_eye(canvas, points, RIGHT_EYE_RING, RIGHT_EYE_EAR)

    growing_right = label_columns(plain, left_anchored)
    growing_left = label_columns(plain, right_anchored)
    assert growing_left.mean() < growing_right.mean()


def test_mirroring_moves_the_face_box_to_the_other_side(
        canvas: np.ndarray, points: np.ndarray) -> None:
    """A face in the left half of the original has to appear in the right half
    of the mirrored preview."""
    shifted = points.copy()
    shifted[:, 0] = np.clip(shifted[:, 0] - 55.0, 1.0, WIDTH - 2.0).round()
    result = FaceResult(shifted, None, bounding_box(shifted, WIDTH, HEIGHT),
                        1, {}, 0.0)

    plain = render_frame(canvas, result, mirror=False, lines=[])
    mirrored = render_frame(canvas, result, mirror=True, lines=[])

    def centre_of_drawing(image: np.ndarray) -> float:
        columns = np.argwhere((image != canvas).any(axis=2))[:, 1]
        return float(columns.mean())

    assert centre_of_drawing(plain) < WIDTH / 2
    assert centre_of_drawing(mirrored) > WIDTH / 2


def test_text_is_not_mirrored(canvas: np.ndarray, result: FaceResult) -> None:
    """The HUD is drawn after the flip; mirrored text would be unreadable."""
    normal_text = render_frame(canvas, result, mirror=False, lines=["ABC"])
    mirrored_text = render_frame(canvas, result, mirror=True, lines=["ABC"])
    corner = (slice(0, 40), slice(0, 80))
    assert np.array_equal(normal_text[corner], mirrored_text[corner])


# --------------------------------------------------------------------------
# the signal strip
# --------------------------------------------------------------------------

def strip_rect() -> tuple[int, int, int, int]:
    return 20, 20, 120, 60


def test_the_strip_leaves_the_rest_of_the_frame_alone(
        canvas: np.ndarray) -> None:
    left, top, width, height = strip_rect()
    drawn = draw_signal_strip(canvas, [0.1, 0.3, 0.2], strip_rect(), (0.0, 0.4))
    outside = drawn.copy()
    outside[top:top + height, left:left + width] = canvas[
        top:top + height, left:left + width]
    assert np.array_equal(outside, canvas)


def test_the_input_frame_is_never_modified(canvas: np.ndarray) -> None:
    before = canvas.copy()
    draw_signal_strip(canvas, [0.1, 0.3], strip_rect(), (0.0, 0.4))
    assert np.array_equal(canvas, before)


def test_a_rising_series_is_drawn_rising(canvas: np.ndarray) -> None:
    """Higher values belong further up the strip — a plot drawn upside down
    would make every threshold crossing read backwards."""
    left, top, width, height = strip_rect()
    rising = draw_signal_strip(
        canvas, list(np.linspace(0.05, 0.35, 40)), strip_rect(), (0.0, 0.4),
        background=None)

    changed = np.argwhere((rising != canvas).any(axis=2))
    first = changed[changed[:, 1] < left + width // 4][:, 0].mean()
    last = changed[changed[:, 1] > left + 3 * width // 4][:, 0].mean()
    assert last < first, "the trace should end higher than it started"


def test_thresholds_are_drawn_as_horizontal_lines(canvas: np.ndarray) -> None:
    left, top, width, height = strip_rect()
    drawn = draw_signal_strip(
        canvas, [], strip_rect(), (0.0, 0.4),
        thresholds=[(0.2, T_CLOSE_COLOR)], background=None)

    rows = np.unique(np.argwhere((drawn != canvas).any(axis=2))[:, 0])
    assert len(rows) == 1, f"a threshold should be one row, got {len(rows)}"
    # 0.2 of a 0.0..0.4 range is the middle of the strip.
    assert abs(int(rows[0]) - (top + height // 2)) <= 1


def test_the_scale_is_fixed_rather_than_auto_ranging(canvas: np.ndarray) -> None:
    """A strip that rescaled itself every frame would hide the crossing it exists
    to show: the same value has to land on the same row every time."""
    quiet = draw_signal_strip(canvas, [0.2] * 20, strip_rect(), (0.0, 0.4),
                              background=None)
    busy = draw_signal_strip(canvas, [0.2] * 19 + [0.05], strip_rect(),
                             (0.0, 0.4), background=None)
    rows = lambda image: np.argwhere((image != canvas).any(axis=2))[:, 0]
    assert rows(quiet).min() == rows(busy).min()


def test_values_outside_the_range_are_clamped_not_dropped(
        canvas: np.ndarray) -> None:
    left, top, width, height = strip_rect()
    drawn = draw_signal_strip(canvas, [0.2, 99.0], strip_rect(), (0.0, 0.4),
                              background=None)
    rows = np.argwhere((drawn != canvas).any(axis=2))[:, 0]
    assert rows.min() >= top
    assert rows.max() <= top + height - 1


def test_a_single_value_draws_no_trace(canvas: np.ndarray) -> None:
    """One point is not a line. The panel is still drawn, so the strip does not
    blink into existence on the second frame."""
    drawn = draw_signal_strip(canvas, [0.2], strip_rect(), (0.0, 0.4),
                              background=None)
    assert np.array_equal(drawn, canvas)


def test_an_inverted_range_draws_only_the_panel(canvas: np.ndarray) -> None:
    drawn = draw_signal_strip(canvas, [0.1, 0.3], strip_rect(), (0.4, 0.0),
                              background=None)
    assert np.array_equal(drawn, canvas)


def test_a_rectangle_outside_the_frame_is_clipped(canvas: np.ndarray) -> None:
    """A HUD laid out for 640x480 must not crash on a smaller frame."""
    drawn = draw_signal_strip(canvas, [0.1, 0.3], (WIDTH - 10, HEIGHT - 10,
                                                   400, 400), (0.0, 0.4))
    assert drawn.shape == canvas.shape


# --------------------------------------------------------------------------
# the mouth outline
# --------------------------------------------------------------------------

def _mouth(points: np.ndarray) -> np.ndarray:
    from blinkdetect.yawn import MOUTH_OUTLINE

    shaped = points.copy()
    angles = np.linspace(0.0, 2.0 * np.pi, len(MOUTH_OUTLINE), endpoint=False)
    for slot, index in enumerate(MOUTH_OUTLINE):
        shaped[index, 0] = round(100.0 + 18.0 * np.cos(angles[slot]))
        shaped[index, 1] = round(125.0 + 6.0 * np.sin(angles[slot]))
    return shaped


def test_the_mouth_is_drawn_in_its_own_colour(
    canvas: np.ndarray, points: np.ndarray
) -> None:
    drawn = draw_mouth(canvas.copy(), _mouth(points))
    assert (drawn == np.array(MOUTH_COLOR, dtype=np.uint8)).all(axis=2).any()


def test_render_frame_draws_the_mouth_on_both_sides_of_the_mirror(
    canvas: np.ndarray, points: np.ndarray, result: FaceResult
) -> None:
    from dataclasses import replace

    face = replace(result, points=_mouth(points))
    for mirror in (False, True):
        frame = render_frame(canvas, face, mirror=mirror)
        magenta = (frame == np.array(MOUTH_COLOR, dtype=np.uint8)).all(axis=2)
        assert magenta.any(), mirror
