"""EAR on geometry whose answer is known before the code runs.

Every eye here is a rectangle: two corners `w` apart, lid points `h/2` above
and below the line between them. The eye aspect ratio of that shape is exactly
`h / w`, so the tests compare against an analytic value rather than against a
number produced by an earlier version of the same function.

The two tests that matter most are the invariances. Scale invariance is the
formal proof behind the documentation's claim that camera distance does not
affect the measurement — it is a property of the ratio, and a test is the only
way to keep it a property after somebody edits the formula. Translation
invariance says the same about where in the frame the face sits.

The filler value for the unused landmarks is deliberately absurd (1000 px): a
wrong index then produces an obviously wrong number instead of something
plausible.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from blinkdetect.calibration import Calibrator
from blinkdetect.camera import VideoFileSource
from blinkdetect.config import REPO_ROOT, Settings
from blinkdetect.ear import (
    EAR_INDICES,
    LEFT_EYE_VERTICAL,
    LEFT_EYE_WIDTH,
    RIGHT_EYE_VERTICAL,
    RIGHT_EYE_WIDTH,
    EyeOpenness,
    MedianFilter,
    eye_aspect_ratio,
    eye_aspect_ratio_robust,
    eye_openness,
)
from blinkdetect.landmarks import (
    DEFAULT_MODEL_PATH,
    LEFT_EYE_EAR,
    NUM_LANDMARKS,
    RIGHT_EYE_EAR,
    FaceLandmarkDetector,
)

RECORDING = REPO_ROOT / "recordings" / "reference_normal.mp4"

FILLER = 1000.0

# p1, p2, p3, p4, p5, p6 plus the third vertical pair of the robust variant.
LAYOUT: dict[str, dict[str, int]] = {
    "right": {"p1": 33, "p2": 160, "p3": 158, "p4": 133, "p5": 153, "p6": 144,
              "up": 159, "low": 145},
    "left": {"p1": 362, "p2": 385, "p3": 387, "p4": 263, "p5": 373, "p6": 380,
             "up": 386, "low": 374},
}


def rectangular_eye(
    points: np.ndarray,
    eye: str,
    width: float,
    height: float,
    third_height: float | None = None,
    origin: tuple[float, float] = (100.0, 100.0),
) -> np.ndarray:
    """Writes one rectangular eye into `points` and returns it.

    `third_height` is the distance of the extra pair the robust variant uses;
    leaving it `None` makes all three pairs equal, which is what a rectangle
    would look like.
    """
    index = LAYOUT[eye]
    third = height if third_height is None else third_height
    x, y = origin
    half, other = height / 2.0, third / 2.0
    points[index["p1"]] = (x, y)
    points[index["p4"]] = (x + width, y)
    points[index["p2"]] = (x + width / 3.0, y + half)
    points[index["p6"]] = (x + width / 3.0, y - half)
    points[index["p3"]] = (x + 2.0 * width / 3.0, y + half)
    points[index["p5"]] = (x + 2.0 * width / 3.0, y - half)
    points[index["up"]] = (x + width / 2.0, y + other)
    points[index["low"]] = (x + width / 2.0, y - other)
    return points


def face(
    width: float = 30.0,
    height: float = 9.0,
    third_height: float | None = None,
    left_height: float | None = None,
) -> np.ndarray:
    """A full landmark array with both eyes drawn as rectangles."""
    points = np.full((NUM_LANDMARKS, 2), FILLER, dtype=np.float32)
    rectangular_eye(points, "right", width, height, third_height,
                    origin=(100.0, 100.0))
    rectangular_eye(points, "left", width,
                    height if left_height is None else left_height,
                    third_height, origin=(300.0, 100.0))
    return points


# --------------------------------------------------------------------------
# classic EAR
# --------------------------------------------------------------------------

@pytest.mark.parametrize("eye,indices", [
    ("right", RIGHT_EYE_EAR),
    ("left", LEFT_EYE_EAR),
])
def test_classic_ear_matches_the_analytic_value(eye: str, indices) -> None:
    points = face(width=30.0, height=9.0)
    assert eye_aspect_ratio(points, indices) == pytest.approx(9.0 / 30.0)


def test_closed_eye_is_zero() -> None:
    """All vertical distances zero — the lid on the lower lid."""
    points = face(width=30.0, height=0.0)
    assert eye_aspect_ratio(points, RIGHT_EYE_EAR) == 0.0
    assert eye_aspect_ratio_robust(points, "right") == 0.0


def test_zero_width_returns_zero_instead_of_dividing() -> None:
    """A collapsed eye is a normal event in a video stream, not an exception."""
    points = face(width=0.0, height=9.0)
    assert eye_aspect_ratio(points, RIGHT_EYE_EAR) == 0.0
    assert eye_aspect_ratio_robust(points, "right") == 0.0


@pytest.mark.parametrize("factor", [0.25, 3.0, 17.0])
def test_classic_ear_is_scale_invariant(factor: float) -> None:
    """The formal proof of "camera distance does not matter".

    Both the lid height and the eye width grow by the same factor when the
    face comes closer, so the quotient cannot change. If this test ever fails,
    the documentation's distance argument has stopped being true.
    """
    points = face(width=30.0, height=9.0)
    reference = eye_aspect_ratio(points, RIGHT_EYE_EAR)
    assert eye_aspect_ratio(points * factor, RIGHT_EYE_EAR) == pytest.approx(
        reference, abs=1e-6)


@pytest.mark.parametrize("offset", [(50.0, -20.0), (-300.0, 400.0)])
def test_classic_ear_is_translation_invariant(offset) -> None:
    points = face(width=30.0, height=9.0)
    reference = eye_aspect_ratio(points, RIGHT_EYE_EAR)
    moved = points + np.array(offset, dtype=np.float32)
    assert eye_aspect_ratio(moved, RIGHT_EYE_EAR) == pytest.approx(
        reference, abs=1e-6)


def test_wrong_number_of_indices_is_rejected() -> None:
    points = face()
    with pytest.raises(ValueError):
        eye_aspect_ratio(points, RIGHT_EYE_EAR[:4])


def test_index_beyond_the_array_is_reported_as_such() -> None:
    with pytest.raises(IndexError):
        eye_aspect_ratio(np.zeros((10, 2)), RIGHT_EYE_EAR)


def test_non_point_array_is_rejected() -> None:
    with pytest.raises(ValueError):
        eye_aspect_ratio(np.zeros(478), RIGHT_EYE_EAR)


# --------------------------------------------------------------------------
# robust EAR
# --------------------------------------------------------------------------

def test_robust_ear_averages_three_pairs() -> None:
    """With a differing third pair the mean of all three has to show up."""
    points = face(width=30.0, height=9.0, third_height=15.0)
    expected = (9.0 + 9.0 + 15.0) / 3.0 / 30.0
    assert eye_aspect_ratio_robust(points, "right") == pytest.approx(expected)
    assert eye_aspect_ratio_robust(points, "left") == pytest.approx(expected)


def test_the_two_variants_share_a_scale_but_not_a_value() -> None:
    """Both are "mean lid height ÷ eye width", so on a rectangle — where all
    three pairs are equally tall — they are the same number. They diverge only
    because the third pair spans the middle of a real lid, which is where the
    eye is tallest: 4.7 % higher on the reference clip. Close enough to look
    interchangeable, far enough to move every threshold."""
    rectangle = face(width=30.0, height=9.0)
    assert eye_aspect_ratio_robust(rectangle, "right") == pytest.approx(
        eye_aspect_ratio(rectangle, RIGHT_EYE_EAR))

    tall_middle = face(width=30.0, height=9.0, third_height=12.0)
    assert eye_aspect_ratio_robust(tall_middle, "right") > eye_aspect_ratio(
        tall_middle, RIGHT_EYE_EAR)


@pytest.mark.parametrize("factor", [0.25, 3.0, 17.0])
def test_robust_ear_is_scale_invariant(factor: float) -> None:
    points = face(width=30.0, height=9.0, third_height=15.0)
    reference = eye_aspect_ratio_robust(points, "right")
    assert eye_aspect_ratio_robust(points * factor, "right") == pytest.approx(
        reference, abs=1e-6)


def test_robust_ear_is_translation_invariant() -> None:
    points = face(width=30.0, height=9.0, third_height=15.0)
    reference = eye_aspect_ratio_robust(points, "left")
    moved = points + np.array((-120.0, 65.0), dtype=np.float32)
    assert eye_aspect_ratio_robust(moved, "left") == pytest.approx(
        reference, abs=1e-6)


def test_unknown_eye_name_is_rejected() -> None:
    with pytest.raises(ValueError):
        eye_aspect_ratio_robust(face(), "middle")  # type: ignore[arg-type]


@pytest.mark.parametrize("eye,vertical,width_pair,classic", [
    ("right", RIGHT_EYE_VERTICAL, RIGHT_EYE_WIDTH, RIGHT_EYE_EAR),
    ("left", LEFT_EYE_VERTICAL, LEFT_EYE_WIDTH, LEFT_EYE_EAR),
])
def test_robust_indices_extend_the_classic_six(
    eye: str, vertical, width_pair, classic
) -> None:
    """The robust variant must be the classic one plus a pair, not a different
    eye: its first two pairs are p2/p6 and p3/p5, and its width is p1/p4."""
    p1, p2, p3, p4, p5, p6 = classic
    assert vertical[0] == (p2, p6)
    assert vertical[1] == (p3, p5)
    assert set(width_pair) == {p1, p4}
    assert len(vertical) == 3
    assert EAR_INDICES[eye] == classic


# --------------------------------------------------------------------------
# EyeOpenness
# --------------------------------------------------------------------------

def test_eye_openness_reports_both_eyes_and_their_mean() -> None:
    openness = EyeOpenness(left=0.30, right=0.20)
    assert openness.mean == pytest.approx(0.25)
    assert openness.asymmetry == pytest.approx(0.10)


def test_asymmetry_has_no_sign() -> None:
    assert EyeOpenness(left=0.1, right=0.3).asymmetry == pytest.approx(
        EyeOpenness(left=0.3, right=0.1).asymmetry)


def test_eye_openness_is_immutable() -> None:
    with pytest.raises(FrozenInstanceError):
        EyeOpenness(left=0.3, right=0.3).left = 0.1  # type: ignore[misc]


def test_eye_openness_uses_one_formula_for_both_eyes() -> None:
    """A left eye measured classically against a right eye measured robustly
    would make `asymmetry` meaningless; one flag decides for both."""
    points = face(width=30.0, height=9.0, third_height=15.0, left_height=6.0)

    robust = eye_openness(points, robust=True)
    assert robust.right == pytest.approx(eye_aspect_ratio_robust(points, "right"))
    assert robust.left == pytest.approx(eye_aspect_ratio_robust(points, "left"))

    classic = eye_openness(points, robust=False)
    assert classic.right == pytest.approx(eye_aspect_ratio(points, RIGHT_EYE_EAR))
    assert classic.left == pytest.approx(eye_aspect_ratio(points, LEFT_EYE_EAR))


def test_a_one_sided_difference_shows_up_as_asymmetry() -> None:
    points = face(width=30.0, height=9.0, left_height=3.0)
    openness = eye_openness(points, robust=False)
    assert openness.asymmetry == pytest.approx((9.0 - 3.0) / 30.0)


# --------------------------------------------------------------------------
# MedianFilter
# --------------------------------------------------------------------------

def test_single_spike_is_removed() -> None:
    """One badly placed landmark must not reach the decision path."""
    values = [0.30, 0.30, 0.90, 0.30, 0.30]
    median = MedianFilter(3)
    output = [median.push(value) for value in values]
    assert max(output) == pytest.approx(0.30), f"the spike survived: {output}"


def test_a_real_step_survives_with_at_most_one_frame_of_delay() -> None:
    """A blink is a step, and a filter that removed steps would remove blinks."""
    values = [0.30] * 3 + [0.05] * 3
    median = MedianFilter(3)
    output = [median.push(value) for value in values]
    assert output[3] == pytest.approx(0.30)   # one frame of delay
    assert output[4] == pytest.approx(0.05)   # and then it is through
    assert output[5] == pytest.approx(0.05)


def test_window_of_one_is_a_passthrough() -> None:
    median = MedianFilter(1)
    for value in (0.1, 0.9, 0.4):
        assert median.push(value) == pytest.approx(value)


def test_warm_up_returns_the_median_of_what_exists() -> None:
    """Never `None` and never a placeholder — the HUD draws from frame one."""
    median = MedianFilter(3)
    assert median.push(0.20) == pytest.approx(0.20)
    assert median.push(0.40) == pytest.approx(0.30)  # median of two = their mean
    assert median.push(0.10) == pytest.approx(0.20)
    assert median.samples == 3


def test_reset_clears_the_window() -> None:
    median = MedianFilter(3)
    for value in (0.9, 0.9, 0.9):
        median.push(value)
    median.reset()
    assert median.samples == 0
    assert median.push(0.1) == pytest.approx(0.1)


def test_window_never_grows_past_its_size() -> None:
    median = MedianFilter(3)
    for value in range(10):
        median.push(float(value))
    assert median.samples == 3
    assert median.window == 3


def test_even_window_averages_the_two_middle_samples() -> None:
    median = MedianFilter(2)
    median.push(0.2)
    assert median.push(0.4) == pytest.approx(0.3)


@pytest.mark.parametrize("window", [0, -1])
def test_window_below_one_is_rejected(window: int) -> None:
    with pytest.raises(ValueError):
        MedianFilter(window)


def test_median_filter_uses_the_configured_window() -> None:
    """`config.SignalSettings` owns the number; nothing here hardcodes 3."""
    settings = Settings()
    assert MedianFilter(settings.signal.median_window).window == (
        settings.signal.median_window)


# --------------------------------------------------------------------------
# integration — the real model on the reference clip
# --------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.skipif(
    not RECORDING.exists() or not DEFAULT_MODEL_PATH.exists(),
    reason="needs recordings/reference_normal.mp4 and the model file")
def test_reference_clip_produces_a_calibratable_signal() -> None:
    """What synthetic rectangles cannot answer: is the signal real?

    Three claims in one pass over the clip — the classic EAR stays inside the
    range the literature reports for a human eye, the value is steady while
    the eye is open, and a calibration over the clip succeeds and produces the
    threshold ordering the rest of the project assumes.
    """
    settings = Settings()
    calibrator = Calibrator(settings.signal)
    classic: list[float] = []
    robust: list[float] = []

    with VideoFileSource.open(RECORDING) as source, FaceLandmarkDetector() as detector:
        while (frame := source.read()) is not None:
            result = detector.detect(frame)
            if not result.detected:
                continue
            points = result.points
            assert points is not None
            classic.append(eye_openness(points, robust=False).mean)
            value = eye_openness(points, robust=True).mean
            robust.append(value)
            calibrator.add(value, timestamp=frame.timestamp)

    assert len(classic) > 100, "the reference clip is unexpectedly short"
    # Measured on this clip: 0.043 .. 0.326 over 1351 frames. The bounds are
    # wider than that on purpose — the test is here to catch a formula that
    # has stopped producing an eye aspect ratio at all (zero, negative, tens),
    # not to pin one recording's exact extremes. A fully closed eye really
    # does reach 0.04: MediaPipe leaves a few pixels between the lid contours.
    assert 0.03 <= min(classic) and max(classic) <= 0.45, (
        f"classic EAR left the plausible range: {min(classic):.3f}"
        f"..{max(classic):.3f}")

    # "Open" is everything above the midpoint of the observed range, which is
    # far enough above the closed mode that no blink frame falls into it.
    values = np.asarray(classic)
    midpoint = (values.min() + values.max()) / 2.0
    open_phase = values[values > midpoint]
    assert open_phase.std() < 0.03, (
        f"the open eye is too noisy: sd {open_phase.std():.4f}")

    thresholds = calibrator.finish()
    assert thresholds.separation >= settings.signal.min_separation
    assert (thresholds.ear_closed < thresholds.perclos_closed
            < thresholds.t_close < thresholds.t_open < thresholds.ear_open)


# --------------------------------------------------------------------------
# architecture guards for the modules this plan added
# --------------------------------------------------------------------------

@pytest.mark.parametrize("module", ["ear.py", "pose.py", "calibration.py"])
def test_the_new_core_modules_stay_ui_free_and_silent(module: str) -> None:
    """`src/blinkdetect/` knows nothing about Tkinter and formats no sentence
    for a human — the core raises message keys and lets the caller translate.

    The guard is per module rather than over the package so that a new file
    has to be added here deliberately, which is the moment to ask whether it
    really belongs in the core.
    """
    source = (REPO_ROOT / "src" / "blinkdetect" / module).read_text(
        encoding="utf-8")
    assert "tkinter" not in source
    assert "print(" not in source


@pytest.mark.parametrize("module", ["ear.py", "pose.py", "calibration.py"])
def test_the_new_core_modules_are_camera_free(module: str) -> None:
    """Every stage has to be drivable from a recorded file, which it cannot be
    if it opens a device of its own. These three take arrays and numbers."""
    source = (REPO_ROOT / "src" / "blinkdetect" / module).read_text(
        encoding="utf-8")
    assert "VideoCapture" not in source
    assert "CameraSource" not in source
