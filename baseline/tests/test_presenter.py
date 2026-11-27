"""Every string the window shows, checked without opening a window.

`ui/presenter.py` exists so that this file can exist: the interface toolkit
cannot be unit-tested usefully, but the decisions a reader actually depends on
— which number gets three decimals, what stands where nothing was measured,
which of several true statements gets the red colour — are all pure functions
of one immutable input, and they are all tested here.

The distinction that runs through the file is `None` against `0.0`. An EAR of
`0.0` is an eye that measured as fully collapsed; an EAR of `None` is a frame
with no face in it. A panel that shows `0.0` for both invents a measurement,
and no amount of care in `app.py` can recover the difference afterwards.
"""
from __future__ import annotations

from dataclasses import fields, replace

import pytest

from blinkdetect.blink import EyeState
from blinkdetect.i18n import MESSAGES, LANGUAGES, Translator
from blinkdetect.perclos import PerclosResult
from blinkdetect.pipeline import Metrics, initial_metrics
from blinkdetect.pose import HeadPose
from blinkdetect.ui.presenter import (
    DASH,
    EAR_DECIMALS,
    DisplayValues,
    format_metrics,
    status_level,
)

DE = Translator("de")
EN = Translator("en")


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------

def perclos_result(
    percent: float | None = 16.4,
    window_s: float = 60.0,
    valid_frames: int = 900,
    total_frames: int = 900,
    reliable: bool = True,
) -> PerclosResult:
    return PerclosResult(
        percent=percent,
        window_s=window_s,
        valid_frames=valid_frames,
        total_frames=total_frames,
        closed_seconds=9.84,
        valid_seconds=60.0,
        reliable=reliable,
    )


def populated(**overrides: object) -> Metrics:
    """A frame in which everything was measured.

    Numbers taken from the reference user's calibrated session (`plans/README.md`)
    rather than invented, so a failure reads as a formatting change and not as a
    disagreement about what a plausible EAR looks like.
    """
    metrics = replace(
        initial_metrics(),
        timestamp=12.5,
        frame_index=375,
        fps=29.7,
        face_detected=True,
        face_count=1,
        pose=HeadPose(yaw=1.0, pitch=-2.0, roll=0.5),
        pose_valid=True,
        frame_valid=True,
        ear_left=0.2981,
        ear_right=0.3024,
        ear_mean=0.2996,
        openness=0.918,
        eye_state=EyeState.OPEN,
        blink_count=17,
        long_closure_count=1,
        last_blink_duration_ms=156.4,
        blinks_per_minute=18.25,
        blinks_per_minute_extrapolated=False,
        perclos=perclos_result(),
        calibrated=True,
        status_key=None,
        status_params={},
    )
    return replace(metrics, **overrides)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# a fully populated frame
# ---------------------------------------------------------------------------

def test_every_field_of_a_populated_frame() -> None:
    """The whole panel at once, so a change to one formatter is visible here."""
    values = format_metrics(populated(), DE, resolution=(640, 480))
    assert values.ear_right == "0.302"
    assert values.ear_left == "0.298"
    assert values.ear_mean == "0.300"
    assert values.openness == "92 %"
    assert values.eye_state == DE("state.open")
    assert values.blink_count == "17"
    assert values.last_duration == "156 ms"
    assert values.blinks_per_minute == "18.2"
    assert values.long_closures == "1"
    assert values.perclos == "16.4 %"
    assert values.perclos_window == "60 s"
    assert values.valid_frames == "900 / 900"
    assert values.fps == "29.7"
    assert values.resolution == "640x480"
    assert values.face_status == DE("face.detected")
    assert values.status_message == DE("ui.running")
    assert values.status_level == "ok"


def test_every_field_is_a_string() -> None:
    """A widget that received a number would have to decide how to render
    `None`, which is the decision this module exists to centralise."""
    values = format_metrics(populated(), DE, resolution=(640, 480))
    for spec in fields(DisplayValues):
        assert isinstance(getattr(values, spec.name), str), spec.name


def test_display_values_is_immutable() -> None:
    values = format_metrics(populated(), DE)
    with pytest.raises(Exception):
        values.perclos = "99 %"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# the em dash — what stands where nothing was measured
# ---------------------------------------------------------------------------

def test_unmeasured_values_render_an_em_dash_not_zero() -> None:
    """A frame with no face in it. Every measured field is absent, and the
    session counters — which are still true — are not."""
    values = format_metrics(
        populated(
            face_detected=False,
            frame_valid=False,
            pose_valid=False,
            ear_left=None,
            ear_right=None,
            ear_mean=None,
            openness=None,
            last_blink_duration_ms=None,
            perclos=perclos_result(percent=None, reliable=False,
                                   valid_frames=400, total_frames=900),
            status_key="face.not_detected",
        ),
        DE,
    )
    assert values.ear_left == DASH
    assert values.ear_right == DASH
    assert values.ear_mean == DASH
    assert values.openness == DASH
    assert values.last_duration == DASH
    assert values.perclos == DASH
    # Counts are not measurements of this frame and stay as they are.
    assert values.blink_count == "17"
    assert values.long_closures == "1"


def test_zero_is_not_rendered_as_a_dash() -> None:
    """The other half of the same rule: a real zero must survive.

    A collapsed eye measures an EAR near zero and a session with no blinks in
    it has counted none. Both are measurements, and dashing them out would hide
    exactly the states the prototype is meant to detect.
    """
    values = format_metrics(
        populated(ear_mean=0.0, openness=0.0, blink_count=0,
                  long_closure_count=0, last_blink_duration_ms=0.0,
                  perclos=perclos_result(percent=0.0)),
        DE,
    )
    assert values.ear_mean == "0.000"
    assert values.openness == "0 %"
    assert values.blink_count == "0"
    assert values.long_closures == "0"
    assert values.last_duration == "0 ms"
    assert values.perclos == "0.0 %"


def test_the_dash_is_an_em_dash() -> None:
    """Not a hyphen and not two hyphens: the on-frame HUD uses U+2014 through
    `perclos.unavailable`, and the window has to agree with it."""
    assert DASH == "—"
    assert MESSAGES["perclos.unavailable"]["de"] == DASH


def test_none_metrics_returns_a_complete_object() -> None:
    """The state before the first frame arrives has to be renderable.

    Returning `None` here would push a special case into every widget, and the
    window is on screen for the whole 3.5 s the camera takes to open.
    """
    values = format_metrics(None, DE)
    dashed = {
        spec.name for spec in fields(DisplayValues)
        if getattr(values, spec.name) == DASH
    }
    assert dashed == {
        "ear_left", "ear_right", "ear_mean", "openness", "eye_state",
        "blink_count", "last_duration", "blinks_per_minute", "long_closures",
        "perclos", "perclos_window", "valid_frames", "fps", "resolution",
        "face_status", "mar", "mouth_state", "yawn_count", "last_yawn_duration",
        "posture", "closure", "head_drops", "last_long_closure",
    }
    assert values.status_message == DE("ui.ready")
    assert values.status_level == "ok"


def test_none_metrics_still_reports_a_known_resolution() -> None:
    """The source is open and its size is known before the first `Metrics`."""
    values = format_metrics(None, DE, resolution=(1280, 720))
    assert values.resolution == "1280x720"


# ---------------------------------------------------------------------------
# EAR precision — the plan asks for one decimal, which cannot work
# ---------------------------------------------------------------------------

def test_ear_keeps_three_decimals() -> None:
    """PLAN-06 specifies one decimal for EAR. This test is the control group
    showing that one decimal cannot work, measured on this user's own numbers.

    The live calibration of PLAN-03 gave `ear_closed 0.103 / ear_open 0.293`,
    which places the hysteresis pair at `t_close 0.170` and `t_open 0.207`. A
    blink is the trace crossing from one to the other, so those two values and
    everything between them are the whole event — and at one decimal all of it
    reads `0.2`. The panel would show a constant number through every blink it
    is meant to make visible.

    Three decimals is also what `step3`…`step5` print on the frame, so the
    window and the step scripts can be compared against each other.
    """
    assert EAR_DECIMALS == 3
    trace = (0.293, 0.207, 0.170, 0.103)   # open, t_open, t_close, closed
    rendered = [format_metrics(populated(ear_mean=value), DE).ear_mean
                for value in trace]
    assert rendered == ["0.293", "0.207", "0.170", "0.103"]
    assert len(set(rendered)) == 4

    at_one_decimal = [f"{value:.1f}" for value in trace]
    assert at_one_decimal[1] == at_one_decimal[2] == "0.2", (
        "one decimal renders both hysteresis thresholds as the same number")
    assert len(set(at_one_decimal)) < len(set(rendered))


def test_perclos_keeps_one_decimal() -> None:
    assert format_metrics(populated(perclos=perclos_result(6.62)), DE).perclos \
        == "6.6 %"


def test_durations_are_whole_milliseconds() -> None:
    """A frame is 33 ms here, so a decimal place would be invented precision."""
    values = format_metrics(populated(last_blink_duration_ms=156.49), DE)
    assert values.last_duration == "156 ms"


# ---------------------------------------------------------------------------
# blink rate
# ---------------------------------------------------------------------------

def test_extrapolated_rate_is_marked_as_one() -> None:
    """Three blinks in the first ten seconds are not 18 blinks a minute."""
    values = format_metrics(
        populated(blinks_per_minute=18.0, blinks_per_minute_extrapolated=True),
        DE)
    assert values.blinks_per_minute == DE("blink.per_minute_estimated", value="18.0")
    assert values.blinks_per_minute != "18.0"


def test_measured_rate_is_not_marked() -> None:
    values = format_metrics(
        populated(blinks_per_minute=18.0, blinks_per_minute_extrapolated=False),
        DE)
    assert values.blinks_per_minute == "18.0"


# ---------------------------------------------------------------------------
# PERCLOS reliability
# ---------------------------------------------------------------------------

def test_unreliable_perclos_is_a_dash_and_a_warning() -> None:
    """A percentage computed from a mostly blind window looks exactly as
    trustworthy as a real one, which is what makes it dangerous."""
    values = format_metrics(
        populated(perclos=perclos_result(
            percent=None, reliable=False, valid_frames=200, total_frames=900)),
        DE)
    assert values.perclos == DASH
    assert values.status_level == "warning"


def test_unreliable_perclos_warns_even_when_another_status_is_ok() -> None:
    """The number the user came for is missing from the panel, so the reason
    has to be visible somewhere even when the status line is about something
    else entirely."""
    values = format_metrics(
        populated(status_key="calibration.skipped",
                  perclos=perclos_result(percent=None, reliable=False,
                                         valid_frames=100, total_frames=900)),
        DE)
    assert values.status_level == "warning"


def test_an_empty_window_does_not_warn() -> None:
    """An empty PERCLOS window is unreliable too, and it is the normal state
    during a ten-second calibration. Colouring that amber would open every
    session with a warning that means nothing."""
    values = format_metrics(
        populated(status_key="calibration.running",
                  status_params={"percent": 40},
                  perclos=perclos_result(
                      percent=None, reliable=False,
                      valid_frames=0, total_frames=0)),
        DE)
    assert values.perclos == DASH
    assert values.status_level == "ok"


# ---------------------------------------------------------------------------
# severity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("key", "expected"),
    [
        (None, "ok"),
        ("model.missing", "error"),
        ("camera.open_failed", "error"),
        ("camera.no_frame", "error"),
        ("camera.file_missing", "error"),
        ("worker.failed", "ok"),
        ("face.not_detected", "warning"),
        ("pose.invalid", "warning"),
        ("perclos.unreliable", "warning"),
        ("calibration.insufficient", "warning"),
        ("calibration.too_few", "warning"),
        ("calibration.running", "ok"),
        ("calibration.skipped", "ok"),
        ("face.multiple", "ok"),
    ],
)
def test_status_level_per_key(key: str | None, expected: str) -> None:
    """Severity is a presentation decision: which of several true statements
    gets the colour that makes somebody stop and look."""
    metrics = populated(status_key=key, status_params={})
    assert status_level(metrics) == expected
    assert format_metrics(metrics, DE).status_level == expected


def test_status_level_of_no_metrics_is_ok() -> None:
    assert status_level(None) == "ok"


def test_calibration_failure_warns_but_a_skipped_calibration_does_not() -> None:
    """PLAN-06 leaves both at "ok". A *refused* calibration is different in
    kind: the session then runs on the literature fallback, so every threshold
    on screen belongs to somebody else. Never having calibrated is simply the
    state a session starts in."""
    failed = populated(status_key="calibration.insufficient",
                       status_params={"separation": 0.111}, calibrated=False)
    skipped = populated(status_key="calibration.skipped", calibrated=False)
    assert format_metrics(failed, DE).status_level == "warning"
    assert format_metrics(skipped, DE).status_level == "ok"


def test_a_camera_error_outranks_an_unreliable_window() -> None:
    """Both are true at once when the lens is covered; only one is the cause."""
    values = format_metrics(
        populated(status_key="camera.no_frame", status_params={"index": 0},
                  perclos=perclos_result(percent=None, reliable=False,
                                         valid_frames=10, total_frames=900)),
        DE)
    assert values.status_level == "error"


# ---------------------------------------------------------------------------
# what the detector saw
# ---------------------------------------------------------------------------

def test_face_status_reports_a_single_face() -> None:
    assert format_metrics(populated(), DE).face_status == DE("face.detected")


def test_face_status_reports_the_count_when_several_are_present() -> None:
    values = format_metrics(populated(face_count=3), DE)
    assert values.face_status == DE("face.multiple", count=3)
    assert "3" in values.face_status


def test_face_status_names_a_bridged_frame() -> None:
    """The face is gone from *this* frame and the measurement is still valid.
    A user watching the panel has to be able to tell that from a real loss."""
    values = format_metrics(
        populated(face_detected=False, bridged=True), DE)
    assert values.face_status == DE("pipeline.bridged")


def test_face_status_reports_a_lost_face() -> None:
    values = format_metrics(
        populated(face_detected=False, bridged=False), DE)
    assert values.face_status == DE("face.not_detected")


# ---------------------------------------------------------------------------
# eye state and status message
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("state", list(EyeState))
def test_every_eye_state_translates(state: EyeState) -> None:
    values = format_metrics(populated(eye_state=state), DE)
    assert values.eye_state == DE(state.message_key)
    assert not values.eye_state.startswith("<")


def test_the_eye_state_is_dashed_out_on_an_invalid_frame() -> None:
    """Found on the live camera, with a hand over the lens.

    The pipeline feeds the blink machine on **valid** frames only, so on a lost
    face the state stops advancing and holds whatever it had. Printing that
    produced `Gesicht: Kein Gesicht erkannt` next to `Augenstatus: offen` — a
    statement about an eye nobody could see. The state follows the same rule as
    the EAR it comes from.
    """
    lost = populated(
        frame_valid=False, face_detected=False, pose_valid=False,
        ear_left=None, ear_right=None, ear_mean=None, openness=None,
        eye_state=EyeState.OPEN, status_key="face.not_detected")
    values = format_metrics(lost, DE)
    assert values.eye_state == DASH
    assert values.ear_mean == DASH
    # The session counters are statements about the run, not about this frame.
    assert values.blink_count == "17"


def test_a_turned_head_also_dashes_the_eye_state() -> None:
    """The face is there and the EAR is measurable, but the machine was not
    fed — the pose gate exists precisely because a downward gaze reads as a
    closed eye, so reporting a state derived from it would defeat the gate."""
    turned = populated(
        frame_valid=False, pose_valid=False, status_key="pose.invalid")
    assert format_metrics(turned, DE).eye_state == DASH


def test_status_message_carries_its_parameters() -> None:
    values = format_metrics(
        populated(status_key="calibration.running",
                  status_params={"percent": 40}),
        DE)
    assert values.status_message == DE("calibration.running", percent=40)
    assert "40" in values.status_message


def test_status_message_says_the_measurement_is_running_when_nothing_is_wrong() -> None:
    """A frame exists, so the measurement is running; an empty status line
    would be less informative than saying so."""
    assert format_metrics(populated(status_key=None), DE).status_message \
        == DE("ui.running")


# ---------------------------------------------------------------------------
# both languages
# ---------------------------------------------------------------------------

def test_languages_agree_on_the_numbers_and_differ_in_the_words() -> None:
    """The point of the whole i18n layer, asserted on one object: switching
    language must not move a measurement."""
    metrics = populated(
        status_key="face.not_detected", eye_state=EyeState.CLOSED,
        blinks_per_minute_extrapolated=False)
    german = format_metrics(metrics, DE, resolution=(640, 480))
    english = format_metrics(metrics, EN, resolution=(640, 480))

    numeric = ("ear_left", "ear_right", "ear_mean", "openness", "blink_count",
               "last_duration", "blinks_per_minute", "long_closures",
               "perclos", "perclos_window", "valid_frames", "fps",
               "resolution")
    for name in numeric:
        assert getattr(german, name) == getattr(english, name), name

    assert german.eye_state != english.eye_state
    assert german.face_status != english.face_status
    assert german.status_message != english.status_message
    assert german.status_level == english.status_level


@pytest.mark.parametrize("lang", LANGUAGES)
def test_no_field_renders_a_missing_key(lang: str) -> None:
    """`Translator` renders an unknown key as `<key>` rather than crashing, so
    a typo would otherwise reach a screenshot."""
    t = Translator(lang)  # type: ignore[arg-type]
    for metrics in (None, populated(), populated(status_key="pose.invalid"),
                    populated(face_detected=False, bridged=True)):
        values = format_metrics(metrics, t, resolution=(640, 480))
        for spec in fields(DisplayValues):
            assert "<" not in getattr(values, spec.name), spec.name


def test_the_keys_the_presenter_can_emit_all_exist() -> None:
    """Named explicitly rather than discovered, so removing one from the
    catalogue fails here and not in a supervisor's screenshot."""
    for key in ("ui.ready", "ui.running", "face.detected", "face.not_detected",
                "face.multiple", "pipeline.bridged",
                "blink.per_minute_estimated"):
        assert key in MESSAGES, key
    for state in EyeState:
        assert state.message_key in MESSAGES


# ---------------------------------------------------------------------------
# purity
# ---------------------------------------------------------------------------

def test_formatting_does_not_touch_the_metrics() -> None:
    """A formatter that mutated its input would let the display change the
    measurement, which is the failure the whole `Metrics` design prevents."""
    metrics = populated()
    before = (metrics.blink_count, metrics.ear_mean, metrics.perclos)
    format_metrics(metrics, DE)
    format_metrics(metrics, EN)
    assert (metrics.blink_count, metrics.ear_mean, metrics.perclos) == before


def test_the_same_metrics_formats_the_same_way_twice() -> None:
    metrics = populated()
    assert format_metrics(metrics, DE) == format_metrics(metrics, DE)


def test_the_presenter_imports_no_toolkit() -> None:
    """`presenter.py` is the half of the interface that can be tested, and it
    stays that way only if nothing in it needs a display."""
    import blinkdetect.ui.presenter as module

    source = module.__file__
    assert source is not None
    with open(source, encoding="utf-8") as handle:
        text = handle.read()
    assert "tkinter" not in text
