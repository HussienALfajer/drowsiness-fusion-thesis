"""`Metrics` in, display strings out. No widgets, no toolkit, no state.

This module exists so that the interface can be tested. Everything a person
reads off the screen — every number, every unit, every em dash standing where a
value could not be measured, and the severity the status line is coloured by —
is decided here, in one pure function over one immutable input. What is left in
`ui/app.py` is placement and event handling, which is the part a unit test
cannot say anything useful about anyway.

    values = format_metrics(metrics, translator, resolution=(640, 480))
    panel.show(values)

Three rules run through all of it.

**`None` is not zero.** A missing measurement renders as `—`. An EAR of `0.0`
is an eye that measured as fully collapsed; an EAR of `None` is a frame with no
face in it, and a display that shows `0.0` for both invents a measurement. The
same applies to PERCLOS: a window too blind to report is a dash and a warning,
never `0.0 %`.

**No sentence is built here.** Every word comes from `i18n` through the
translator that is handed in, so the same `Metrics` rendered in `de` and in `en`
differs in its labels and agrees in its numbers — which is what
`tests/test_presenter.py` asserts.

**Formatting is not computation.** Nothing in this module derives a value the
pipeline did not already produce. The one thing it decides is *severity*, and
that is a presentation question: which of several true statements gets the red
colour.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from blinkdetect.head_posture import HeadPosture
from blinkdetect.i18n import Translator
from blinkdetect.pipeline import Metrics
from blinkdetect.thresholds import ThresholdName, ThresholdSet, ThresholdSource

StatusLevel = Literal["ok", "warning", "error"]

DASH: Final[str] = "—"
"""An em dash, and the only thing that ever stands where a number could not be
measured. `perclos.unavailable` carries the same character for the on-frame HUD;
the two agree on purpose, so a screenshot of the window and a screenshot of a
step script cannot be read as saying different things."""

EAR_DECIMALS: Final[int] = 3
"""EAR is shown to three decimals, as in every step script's HUD.

PLAN-06 asks for one, which cannot work: the calibrated modes of the reference
user are 0.293 open against 0.103 closed, and rounding the whole scale to `0.3`
against `0.1` leaves the panel showing a constant `0.3` through an entire blink.
Three decimals is what `step3`…`step5` display and what the CSV will export, so
this is also the value the panel can be compared against."""

MAR_DECIMALS: Final[int] = 3
"""The mouth aspect ratio to three decimals, like the EAR: a closed mouth
measures 0.003-0.02 and one decimal would show a constant `0.0`."""

ERROR_KEYS: Final[frozenset[str]] = frozenset({"model.missing"})
ERROR_PREFIXES: Final[tuple[str, ...]] = ("camera.",)
"""Red: the session cannot continue until somebody does something. A missing
model file and every camera failure are of that kind."""

WARNING_KEYS: Final[frozenset[str]] = frozenset({
    "face.not_detected",
    "pose.invalid",
    "perclos.unreliable",
    # The two calibration *failures*. PLAN-06 leaves them at "ok"; they belong
    # here because a refused calibration means the session is running on the
    # literature fallback and every threshold on screen is somebody else's.
    # `calibration.skipped` deliberately stays neutral — nothing failed there,
    # the user simply has not calibrated yet.
    "calibration.insufficient",
    "calibration.too_few",
    # The mouth fell back to the fixed yawn threshold: the eyes are this
    # person's, the yawn threshold is not.
    "calibration.mouth_insufficient",
    # Eyes shut for longer than the warning limit — the one warning the
    # prototype exists to be able to give.
    "status.long_closure_warning",
})
"""Amber: the measurement is still running but this frame, or this window,
cannot be trusted."""


@dataclass(frozen=True)
class DisplayValues:
    """One frame, ready to be written into labels.

    Every field is a string, including the counts. A widget that receives a
    number would have to decide how to render `None`, and that decision is
    exactly what this module exists to keep in one place.
    """

    ear_left: str
    ear_right: str
    ear_mean: str
    openness: str
    eye_state: str
    blink_count: str
    last_duration: str
    blinks_per_minute: str
    long_closures: str
    perclos: str
    perclos_window: str
    valid_frames: str
    fps: str
    resolution: str
    face_status: str
    status_message: str
    status_level: StatusLevel
    mar: str = DASH
    mouth_state: str = DASH
    yawn_count: str = DASH
    last_yawn_duration: str = DASH
    posture: str = DASH
    closure: str = DASH
    head_drops: str = DASH
    last_long_closure: str = DASH


@dataclass(frozen=True)
class ThresholdRow:
    """One row of the threshold panel, every cell already a string."""

    name: ThresholdName
    label: str
    auto: str
    manual: str
    """The typed-in value, or `""` — an empty spin box, not a dash, because
    it is an input the person may type into."""
    tag: str
    source: ThresholdSource


def format_metrics(
    metrics: Metrics | None,
    t: Translator,
    resolution: tuple[int, int] | None = None,
) -> DisplayValues:
    """Everything the panels show for one frame.

    `metrics=None` is the state before the first frame arrives — the window is
    open, the worker has not published anything yet — and returns a complete
    object with every value dashed out. Returning `None` here instead would
    push a special case into every widget.
    """
    if metrics is None:
        return _empty(t, resolution)

    perclos = metrics.perclos
    return DisplayValues(
        ear_left=_number(metrics.ear_left, EAR_DECIMALS),
        ear_right=_number(metrics.ear_right, EAR_DECIMALS),
        ear_mean=_number(metrics.ear_mean, EAR_DECIMALS),
        openness=_percent(metrics.openness),
        eye_state=_eye_state(metrics, t),
        blink_count=str(int(metrics.blink_count)),
        last_duration=_milliseconds(metrics.last_blink_duration_ms),
        blinks_per_minute=_rate(metrics, t),
        long_closures=str(int(metrics.long_closure_count)),
        perclos=_perclos(perclos.percent),
        perclos_window=f"{perclos.window_s:.0f} s",
        valid_frames=f"{perclos.valid_frames} / {perclos.total_frames}",
        fps=f"{metrics.fps:.1f}",
        resolution=_resolution(resolution),
        face_status=_face_status(metrics, t),
        status_message=_status_message(metrics, t),
        status_level=status_level(metrics),
        mar=_number(metrics.mar, MAR_DECIMALS),
        mouth_state=_mouth_state(metrics, t),
        yawn_count=str(int(metrics.yawn_count)),
        last_yawn_duration=_milliseconds(metrics.last_yawn_duration_ms),
        posture=_posture(metrics, t),
        closure=_closure(metrics),
        head_drops=str(int(metrics.head_drop_count)),
        last_long_closure=_milliseconds(
            None if metrics.last_long_closure is None
            else metrics.last_long_closure.duration_ms),
    )


def format_thresholds(
    thresholds: ThresholdSet | None, t: Translator
) -> list[ThresholdRow]:
    """The threshold panel's rows, in `ThresholdName` order.

    Three decimals for the ratios, whole numbers for milliseconds and
    degrees. `None` — before the first frame — dashes every automatic value
    out and leaves the inputs empty; the panel still shows all six rows, so it
    does not change shape the moment a session starts.
    """
    rows: list[ThresholdRow] = []
    for name in ThresholdName:
        if thresholds is None:
            rows.append(ThresholdRow(
                name=name, label=t(name.label_key), auto=DASH, manual="",
                tag="", source=ThresholdSource.AUTO))
            continue
        entry = thresholds[name]
        rows.append(ThresholdRow(
            name=name,
            label=t(name.label_key),
            auto=threshold_text(name, entry.auto),
            manual="" if entry.manual is None
            else threshold_text(name, entry.manual),
            tag=t(entry.source.message_key),
            source=entry.source,
        ))
    return rows


def threshold_text(name: ThresholdName, value: float) -> str:
    """One threshold value as the panel writes it."""
    return f"{value:.{name.decimals}f}"


def parse_threshold(text: str) -> float | None:
    """What a person typed into a threshold box, or `None` if not a number.

    Accepts a decimal comma as well as a point: the deliverable is German,
    and `0,15` is how a German user writes a number.
    """
    cleaned = text.strip().replace(",", ".")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def calibration_prompt(metrics: Metrics | None, t: Translator) -> str:
    """The instruction for the phase in progress with its countdown, or `""`.

    Read from `Metrics.calibration_phase`, which — unlike `calibrating` —
    stays set through the mouth phases, so the prompt changes with the phase
    instead of disappearing after the first ten seconds.
    """
    if metrics is None or metrics.calibration_phase is None:
        return ""
    return t("calibration.progress",
             prompt=t(metrics.calibration_phase.message_key),
             percent=int(round(metrics.calibration_phase_progress * 100.0)))


def status_level(metrics: Metrics | None) -> StatusLevel:
    """How severe this frame's status is: `ok`, `warning` or `error`.

    Derived from `Metrics.status_key`, whose priority ordering the pipeline
    already resolved — this only assigns a colour to the winner. One thing is
    added on top of the key: a PERCLOS window that holds data and still cannot
    be reported is at least a warning, even when some other condition won the
    status line, because the number the user is looking for is missing from the
    panel and the reason has to be visible somewhere.

    The escalation deliberately requires the window to hold at least two
    samples. An *empty* window is unreliable too, and it is the normal state
    during the ten seconds of a calibration — colouring that amber would make
    every session start with a warning that means nothing.
    """
    if metrics is None:
        return "ok"

    level: StatusLevel = "ok"
    key = metrics.status_key
    if key is not None:
        if key in ERROR_KEYS or key.startswith(ERROR_PREFIXES):
            return "error"
        if key in WARNING_KEYS:
            level = "warning"

    perclos = metrics.perclos
    if not perclos.reliable and perclos.total_frames >= 2:
        level = "warning"
    return level


# ---------------------------------------------------------------------------
# internals — one formatting rule each
# ---------------------------------------------------------------------------

def _empty(t: Translator, resolution: tuple[int, int] | None) -> DisplayValues:
    """The pre-first-frame object. Complete, and entirely unmeasured."""
    return DisplayValues(
        ear_left=DASH,
        ear_right=DASH,
        ear_mean=DASH,
        openness=DASH,
        eye_state=DASH,
        blink_count=DASH,
        last_duration=DASH,
        blinks_per_minute=DASH,
        long_closures=DASH,
        perclos=DASH,
        perclos_window=DASH,
        valid_frames=DASH,
        fps=DASH,
        resolution=_resolution(resolution),
        face_status=DASH,
        status_message=t("ui.ready"),
        status_level="ok",
    )


def _number(value: float | None, decimals: int) -> str:
    return DASH if value is None else f"{value:.{decimals}f}"


def _percent(openness: float | None) -> str:
    """Normalised openness as whole percent — `92 %`, not `0.918`.

    The normalised value is shown rather than the raw EAR because "92 % open"
    is a statement somebody can check against their own face.
    """
    return DASH if openness is None else f"{openness * 100.0:.0f} %"


def _milliseconds(value: float | None) -> str:
    """Durations are whole milliseconds. A camera frame is 33 ms here, so a
    decimal place would be precision the measurement does not have."""
    return DASH if value is None else f"{value:.0f} ms"


def _perclos(percent: float | None) -> str:
    """PERCLOS to one decimal, or a dash for a window that may not be reported."""
    return DASH if percent is None else f"{percent:.1f} %"


def _rate(metrics: Metrics, t: Translator) -> str:
    """Blinks per minute, marked as an extrapolation while it is one.

    Before a full minute of measurement exists the value is `count / elapsed`
    scaled up, and presenting that as a measured rate would be an invented
    number — three blinks in the first ten seconds are not 18 blinks a minute.
    """
    value = f"{metrics.blinks_per_minute:.1f}"
    if metrics.blinks_per_minute_extrapolated:
        return t("blink.per_minute_estimated", value=value)
    return value


def _resolution(resolution: tuple[int, int] | None) -> str:
    if resolution is None:
        return DASH
    width, height = resolution
    return f"{int(width)}x{int(height)}"


def _eye_state(metrics: Metrics, t: Translator) -> str:
    """The blink machine's state — but only for frames it was actually fed.

    `BlinkPipeline` updates the state machine on **valid** frames only, so on a
    lost face or a head turned past the pose gate the state stops advancing and
    keeps whatever it held. Printing that held value is how a panel ends up
    reading `Gesicht: Kein Gesicht erkannt` beside `Augenstatus: offen`, which
    states something about an eye nobody could see. Observed on the live
    camera with a hand over the lens.

    So an invalid frame dashes it out, exactly like the EAR it would have been
    derived from. The counters underneath are untouched: they are statements
    about the session, not about this frame.
    """
    if not metrics.frame_valid:
        return DASH
    return t(metrics.eye_state.message_key)


def _posture(metrics: Metrics, t: Translator) -> str:
    """The posture class, dashed out for a frame without a pose."""
    if metrics.posture is HeadPosture.UNKNOWN:
        return DASH
    return t(metrics.posture.message_key)


def _closure(metrics: Metrics) -> str:
    """The closure in progress, growing while it lasts; a dash while open —
    `0 ms` would state a closure that is not happening."""
    if metrics.closure_ms <= 0.0:
        return DASH
    return _milliseconds(metrics.closure_ms)


def _mouth_state(metrics: Metrics, t: Translator) -> str:
    """The yawn machine's state, dashed out when this frame measured no mouth —
    the same rule `_eye_state` follows for the eyes."""
    if metrics.mar is None:
        return DASH
    return t(metrics.mouth_state.message_key)


def _face_status(metrics: Metrics, t: Translator) -> str:
    """What the detector saw, which is not the same question as the status line.

    A bridged frame is named as such: the face is gone from *this* frame but
    the measurement is still valid, and a user watching the panel needs to be
    able to tell that apart from a real loss.
    """
    if metrics.face_detected:
        if metrics.face_count > 1:
            return t("face.multiple", count=int(metrics.face_count))
        return t("face.detected")
    if metrics.bridged:
        return t("pipeline.bridged")
    return t("face.not_detected")


def _status_message(metrics: Metrics, t: Translator) -> str:
    """The pipeline's most important warning, or "the measurement is running".

    `status_key is None` means nothing is wrong with this frame; since a frame
    exists at all, the measurement is running, and saying so is more useful
    than an empty status bar.
    """
    if metrics.status_key is None:
        return t("ui.running")
    return t(metrics.status_key, **metrics.status_params)
