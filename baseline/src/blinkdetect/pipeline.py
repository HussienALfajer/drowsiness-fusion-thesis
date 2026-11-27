"""The one place every stage meets: one frame in, one `Metrics` out.

Everything built so far — landmarks, EAR, the median filter, head pose,
calibration, the blink state machine, PERCLOS — is wired together here and
produces a single immutable object per frame. From this module onward the GUI
and the CSV recorder consume that object and nothing else.

That is the point of the module, and it is worth stating why. A prototype like
this fails in a very specific way: the display shows 42 blinks, the export says
41, and neither is wrong on its own because each maintained its own counter
against its own copy of the thresholds. There is no second counter here. The
HUD, the recorder and any later consumer read the same `Metrics`, so they
cannot disagree — not because they are careful, but because there is nothing to
disagree about.

    pipeline = BlinkPipeline(settings)
    pipeline.start_calibration()
    while (frame := source.read()) is not None:
        metrics = pipeline.process(frame)
        draw(metrics)

Three properties are load-bearing:

* **`process()` never raises for an ordinary condition.** No face, no
  calibration, a failed pose fit, a window too blind to report — every one of
  them is a normal state of a video stream and every one of them is expressed
  as a field of the returned `Metrics`. A frame loop that has to wrap its one
  call in `try` grows a second error path that nobody tests.
* **The pipeline reads no clock.** The timestamp is `Frame.timestamp`, whatever
  the source put there. A live camera stamps wall time; a recorded clip is
  stamped by the caller in media time (see `scripts/step5_perclos.py`), because
  this machine decodes a file three times faster than it was recorded and every
  blink would otherwise measure a third of its real length.
* **Nothing here mirrors, draws or formats.** `Metrics.status_key` is an i18n
  key, never a sentence; the display frame is built by `overlay.render_frame()`
  from `last_result`.

## The order inside `process()`

1. Detect. A missing model file is not an exception either — it becomes
   `status_key = "model.missing"` and every frame reports no face.
2. **Bridge short detector dropouts.** If the face is gone but was there less
   than `BlinkSettings.gap_bridge_ms` (300 ms) ago, the last measurement is
   held: the frame stays valid and is marked `bridged`. A 100 ms dropout is an
   artefact of the detector, not a physiological event, and letting it cut a
   blink in half would turn one blink into two.
3. EAR per eye (robust variant) through the median-3 filter, plus head pose.
4. While calibrating: feed the `Calibrator`, suspend blink counting, report
   progress. A calibration that cannot produce usable thresholds falls back to
   the literature defaults and reports the reason through `status_key`.
5. Otherwise: one `BlinkDetector.update()` per **valid** frame. A valid,
   unbridged frame on which the eye is `OPEN` also feeds the baseline tracker,
   and the blink thresholds follow the tracked open eye (see
   `calibration.BaselineTracker`) — the calibration itself is not replaced.
6. PERCLOS on its own P80 criterion, computed from the normalised openness and
   deliberately not from `BlinkDetector.is_closed`.
7. The yawn machine (`yawn.py`) on the mouth aspect ratio of every frame
   that carries a face — not gated on head pose, see `_advance_yawn`.
8. Head posture relative to the neutral pose, and the head-drop detector
   (`head_posture.py`) — not gated on head pose either, see `_advance_posture`.
9. Assemble `Metrics`.

## The guided calibration and the threshold set (PLAN-10)

`start_calibration()` arms the four-phase `calibration.GuidedCalibrator`. Its
eye phase is the calibration this module always ran, fed the same samples and
closed off on the same frame, so the eye thresholds and every blink counted
after them are unchanged. **Blink counting and PERCLOS resume the moment the
eye phase ends**, as they always did; the mouth phases run on for another
eight seconds, during which only the yawn machine is suspended — the second
mouth phase asks for exactly the wide opening it would count.

Every threshold a decision is made against is read from one
`thresholds.ThresholdSet`: the automatic value the calibration (and the
baseline tracker) derived, or the value typed into the window's panel. The
set is rebuilt whenever an automatic value moves and pushed into the blink,
yawn and head-drop machines from one place, `_apply_thresholds()`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Final

import numpy as np

from blinkdetect.blink import BlinkDetector, BlinkEvent, EyeState
from blinkdetect.calibration import (
    BaselineTracker,
    CalibrationPhase,
    GuidedCalibrator,
    NeutralPose,
    PersonalCalibration,
    Thresholds,
    uncalibrated,
)
from blinkdetect.camera import Frame
from blinkdetect.config import FatigueSettings, Settings
from blinkdetect.fatigue import FatigueResult, FatigueScorer
from blinkdetect.ear import MedianFilter, eye_openness
from blinkdetect.errors import LocalizedError
from blinkdetect.fps import FpsMeter
from blinkdetect.head_posture import (
    HeadDropDetector,
    HeadDropEvent,
    HeadPosture,
    PostureClassifier,
    deviation,
)
from blinkdetect.landmarks import FaceLandmarkDetector, FaceResult
from blinkdetect.landmarks import empty_result as empty_face_result
from blinkdetect.perclos import PerclosCalculator, PerclosResult
from blinkdetect.perclos import empty_result as empty_perclos_result
from blinkdetect.pose import HeadPose, estimate_pose
from blinkdetect.thresholds import ThresholdName, ThresholdSet
from blinkdetect.yawn import MouthState, YawnDetector, YawnEvent, mouth_aspect_ratio

STATUS_PRIORITY: Final[tuple[str, ...]] = (
    "model.missing",
    "face.not_detected",
    "status.long_closure_warning",
    "pose.invalid",
    "perclos.unreliable",
    "calibration",
    "face.multiple",
)
"""The order in which competing warnings are resolved, highest first.

The UI has one status line, so the ordering is part of the specification rather
than a detail of the implementation: with the head turned *and* the window
unreliable, the turned head is the cause and the unreliable window is the
consequence, and showing the consequence would send the user looking in the
wrong place.

The long-closure warning sits directly below "no face": eyes that have been
shut for a second are the most important thing on the screen, and a head
that dropped past the pose gate while they are shut is its consequence, not a
competing message.

`"calibration"` is a slot rather than a key. It carries, in this order,
`calibration.running` while the eye phase is in progress, the specific
`CalibrationError` key when the eyes could not be calibrated, the prompt of
the mouth phase that follows the eye phase, `calibration.skipped` when no
calibration was ever run, and the mouth's `calibration.mouth_insufficient`
when only the mouth fell back — different sentences about the same
condition, at one priority."""


@dataclass(frozen=True)
class Metrics:
    """Everything known about one frame. Immutable, and the only output.

    Grouped by origin rather than by importance, so a reader can see which
    stage produced which field. `None` means "not measured in this frame" and
    never "zero": an EAR of `0.0` is a collapsed eye, an EAR of `None` is a
    frame with no face in it, and the CSV writes those as different cells.
    """

    # -- timing --------------------------------------------------------------
    timestamp: float
    frame_index: int
    fps: float

    # -- detection -----------------------------------------------------------
    face_detected: bool
    """Whether *this* frame contained a face. Deliberately the raw detector
    verdict: a bridged frame reports `False` here and `True` in `frame_valid`,
    so the two questions stay separable in the export."""
    face_count: int
    pose: HeadPose | None
    pose_valid: bool
    frame_valid: bool
    """The frame may be measured: a face was present (possibly bridged) and the
    head pose was inside the limits. This is the flag PERCLOS counts on."""
    bridged: bool
    """This frame reused the last known measurement across a short dropout."""

    # -- openness ------------------------------------------------------------
    ear_left: float | None
    ear_right: float | None
    ear_mean: float | None
    """Median-3 filtered, and the value every decision is made on. `ear_left`
    and `ear_right` are the unfiltered per-eye values, kept so a one-sided
    shadow stays visible in the export."""
    openness: float | None
    """`ear_mean` normalised onto 0 … 1 between the calibrated modes."""

    # -- blink ---------------------------------------------------------------
    eye_state: EyeState
    is_closed: bool
    blink_count: int
    long_closure_count: int
    last_blink_duration_ms: float | None
    blinks_per_minute: float
    blinks_per_minute_extrapolated: bool
    blink_event: BlinkEvent | None
    """Non-`None` only on the frame a closure completes on, which is what makes
    a row-per-frame export consistent with the counter."""

    # -- perclos -------------------------------------------------------------
    perclos: PerclosResult

    # -- session -------------------------------------------------------------
    calibrated: bool
    calibrating: bool
    calibration_progress: float
    status_key: str | None
    status_params: dict[str, object] = field(default_factory=dict)

    # -- mouth ---------------------------------------------------------------
    # Last, and with defaults, because they were added after the eye fields:
    # every consumer that builds a `Metrics` by hand keeps working unchanged.
    mar: float | None = None
    """Mouth aspect ratio of this frame, raw (the yawn machine sees exactly
    this value). `None` when no face was measured."""
    mouth_state: MouthState = MouthState.CLOSED
    yawn_count: int = 0
    last_yawn_duration_ms: float | None = None
    yawn_event: YawnEvent | None = None
    """The yawn completed *on this frame*, if any — the counterpart of
    `blink_event`."""

    # -- long closures, posture, guided calibration (PLAN-10) ----------------
    # Appended with defaults for the same reason as the mouth fields.
    closure_ms: float = 0.0
    """How long the closure in progress has lasted; `0.0` while open."""
    long_closure_warning: bool = False
    """True from `LONG_CLOSURE_WARN_MS` into a closure until it is over —
    raised while the eyes are still shut, never after they reopen."""
    last_long_closure: BlinkEvent | None = None
    posture: HeadPosture = HeadPosture.UNKNOWN
    dyaw: float | None = None
    """Yaw minus the neutral pose's yaw, degrees; `None` without a pose."""
    dpitch: float | None = None
    """Pitch minus the neutral pose's pitch, degrees; negative is down."""
    head_drop_active: bool = False
    head_drop_count: int = 0
    head_drop_event: HeadDropEvent | None = None
    """The head drop completed *on this frame*, if any."""
    calibration_phase: CalibrationPhase | None = None
    """The guided calibration's phase, `None` when none is running. Unlike
    `calibrating`, which covers the eye phase only, this stays set through the
    mouth phases."""
    calibration_phase_progress: float = 0.0
    fatigue: FatigueResult = field(default_factory=FatigueResult)


class BlinkPipeline:
    """Frames in, `Metrics` out, plus the four controls a UI needs.

    Owns the whole measurement chain and every piece of state in it. Nothing
    outside keeps a counter, a threshold or a filter of its own.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        detector: FaceLandmarkDetector | None = None,
        thresholds: Thresholds | None = None,
    ) -> None:
        self._settings = settings if settings is not None else Settings()
        self._model_missing = False
        if detector is None:
            try:
                detector = FaceLandmarkDetector()
            except LocalizedError:
                # A missing or corrupted model file is reported through
                # `status_key`, not by refusing to construct. The GUI has to be
                # able to open, show the reason and point at
                # `scripts/fetch_model.py`.
                detector = None
                self._model_missing = True
        self._detector = detector

        self._thresholds = (
            thresholds if thresholds is not None
            else Thresholds.fallback(self._settings.signal)
        )
        self._tracked = self._thresholds
        """The blink thresholds as derived — the calibration, its open mode
        moved to the tracked baseline — before any manual value is applied."""
        self._blinks = BlinkDetector(self._thresholds, self._settings.blink)
        self._baseline = BaselineTracker(self._settings.signal.baseline_window_s)
        self._perclos = PerclosCalculator(self._settings.perclos)
        self._yawns = YawnDetector(self._settings.yawn)
        self._median = MedianFilter(self._settings.signal.median_window)
        self._fps = FpsMeter()
        self._fatigue = FatigueScorer(self._settings.fatigue)
        self._posture = PostureClassifier(self._settings.posture)
        self._drops = HeadDropDetector(self._settings.posture)

        self._guided: GuidedCalibrator | None = None
        self._calibrating = False
        self._calibration_pending = False
        self._calibration_error: LocalizedError | None = None
        self._personal: PersonalCalibration = replace(
            uncalibrated(self._settings.signal), eyes=self._thresholds,
            eyes_fallback=not self._thresholds.calibrated)
        self._last_long_closure: BlinkEvent | None = None

        self._threshold_set = ThresholdSet.from_auto(
            self._auto_values(), self._fallback_flags())
        self._apply_thresholds()

        self._now = 0.0
        self._last_result: FaceResult | None = None
        self._last_face_time: float | None = None
        self._last_sample: _Sample | None = None

    # -- controls ------------------------------------------------------------

    def start_calibration(self) -> None:
        """Arms a calibration; it begins on the next frame.

        Deliberately not started here. `Calibrator` measures its ten seconds
        against the clock it was given, and this pipeline's clock is the
        timestamp of the last frame — which does not exist yet when a GUI
        presses the button. Starting now would compare a media timestamp
        against a stale zero and either finish on the first frame or never
        finish at all. Both were observed while building PLAN-04.

        The PERCLOS window is cleared, because every sample in it was judged
        against the thresholds that are about to be replaced. The blink counter
        is deliberately *not* cleared: the person did blink, and a new
        threshold does not unblink them.
        """
        self._calibration_pending = True
        self._calibrating = True
        self._calibration_error = None
        self._guided = None
        self._perclos.reset()
        self._baseline.reset()
        self._yawns.interrupt()
        self._fatigue = FatigueScorer(self._settings.fatigue)

    def reset_measurement(self) -> None:
        """Zeroes the counters and the PERCLOS window, keeps the calibration.

        "Start counting again" and "forget who is sitting in front of the
        camera" are different requests on different buttons, because the second
        one costs the user ten seconds.
        """
        self._blinks.reset()
        self._perclos.reset()
        self._yawns.reset()
        self._drops.reset()
        self._last_long_closure = None
        self._fatigue = FatigueScorer(self._settings.fatigue)

    def set_fatigue_settings(self, settings: FatigueSettings) -> None:
        """Rebuild the scorer while retaining its timestamp/event windows."""
        scorer = FatigueScorer(settings, self._fatigue.window)
        self._fatigue = scorer
        self._settings = replace(self._settings, fatigue=settings)

    def set_override(self, name: ThresholdName, value: float) -> None:
        """Types `value` in for the threshold `name`.

        Raises `thresholds.ThresholdError` — and changes nothing — for a value
        that is not a positive number or that would break the hysteresis
        between `T_CLOSE` and `T_OPEN`. Takes effect on the next frame.
        """
        self._threshold_set = self._threshold_set.with_override(name, value)
        self._apply_thresholds()

    def clear_override(self, name: ThresholdName) -> None:
        """Puts `name` back on its automatic value. The baseline tracker
        resumes once neither half of the eye pair is typed in."""
        self._threshold_set = self._threshold_set.without_override(name)
        self._apply_thresholds()

    def set_perclos_window(self, seconds: float) -> None:
        """Switches the PERCLOS window, 30 s or 60 s in the UI."""
        self._perclos.set_window(seconds)

    def close(self) -> None:
        """Releases the landmark detector. Calling it twice is harmless."""
        detector, self._detector = self._detector, None
        if detector is not None:
            detector.close()

    def __enter__(self) -> "BlinkPipeline":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # -- state ---------------------------------------------------------------

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def thresholds(self) -> Thresholds:
        """The calibration in force: what PERCLOS normalises against and what
        the session sidecar records."""
        return self._thresholds

    @property
    def blink_thresholds(self) -> Thresholds:
        """What the blink machine is deciding against right now.

        The calibration, with its open mode moved to the tracked baseline once
        there is one — the same object as `thresholds` until then, and always
        when `SignalSettings.track_baseline` is off.
        """
        return self._blinks.thresholds

    @property
    def threshold_set(self) -> ThresholdSet:
        """Every editable threshold: automatic, manual, and which is in force."""
        return self._threshold_set

    @property
    def personal(self) -> PersonalCalibration:
        """What the last guided calibration measured, and what fell back."""
        return self._personal

    @property
    def neutral_pose(self) -> NeutralPose:
        return self._personal.neutral

    @property
    def last_result(self) -> FaceResult | None:
        """The most recent detection, for `overlay.render_frame()` to draw.

        Handed out rather than drawn here: this module computes and does not
        render, and the overlay is the only place in the project allowed to
        mirror anything.
        """
        return self._last_result

    @property
    def calibrating(self) -> bool:
        """Whether the *eye* phase is running — the part during which nothing
        is counted. See `calibration_phase` for the whole sequence."""
        return self._calibrating

    @property
    def calibration_phase(self) -> CalibrationPhase | None:
        """The guided calibration's phase, or `None` when none is running."""
        if self._calibration_pending:
            return CalibrationPhase.EYES
        return None if self._guided is None else self._guided.phase

    @property
    def perclos_window_s(self) -> float:
        return self._perclos.window_s

    # -- measurement ---------------------------------------------------------

    def process(self, frame: Frame) -> Metrics:
        """One frame. Returns the complete measurement and never raises.

        Every failure a video stream produces — no face, a degenerate landmark
        array, a pose that cannot be fitted, a frame of size zero — is a field
        of the result rather than an exception, so the caller's loop has one
        path through it.
        """
        timestamp = float(frame.timestamp)
        self._now = timestamp
        self._fps.tick(timestamp)

        result = self._detect(frame)
        self._last_result = result

        sample = self._measure(frame, result)
        bridged = False
        if sample is not None:
            self._last_face_time = timestamp
            self._last_sample = sample
        elif self._within_bridge(timestamp) and self._last_sample is not None:
            sample = self._last_sample
            bridged = True
        else:
            # Beyond the bridge the gap is real. The filter is emptied so that
            # values from before it cannot leak into after it, and the held
            # sample is dropped so a later dropout cannot resurrect it.
            self._median.reset()
            self._last_sample = None

        pose = sample.pose if sample is not None else None
        pose_valid = sample.pose_valid if sample is not None else False
        frame_valid = sample is not None and pose_valid
        openness = (
            None if sample is None else self._thresholds.openness(sample.ear_mean)
        )

        blink_event: BlinkEvent | None = None
        was_calibrating = self._calibrating
        if self._calibration_pending or self._guided is not None:
            self._advance_calibration(sample, bridged)
        if not was_calibrating:
            if frame_valid and sample is not None:
                blink_event = self._blinks.update(sample.ear_mean, timestamp)
                if not bridged:
                    self._track_baseline(sample.ear_mean, timestamp)
            self._perclos.update(
                timestamp,
                None if not frame_valid or sample is None
                else self._perclos_closed(sample.ear_mean, openness),
            )
        if blink_event is not None and not blink_event.is_blink:
            self._last_long_closure = blink_event

        yawn_event = self._advance_yawn(sample)
        posture, offsets, drop_event = self._advance_posture(sample)
        warning = sample is not None and self._blinks.long_closure_warning

        perclos = self._perclos.result(timestamp)
        status_key, status_params = self._status(
            face_detected=result.detected,
            face_count=result.face_count,
            pose_valid=pose_valid,
            perclos=perclos,
            long_closure_warning=warning,
        )
        phase = self.calibration_phase

        metrics = Metrics(
            timestamp=timestamp,
            frame_index=int(frame.index),
            fps=self._fps.fps,
            face_detected=result.detected,
            face_count=int(result.face_count),
            pose=pose,
            pose_valid=pose_valid,
            frame_valid=frame_valid,
            bridged=bridged,
            ear_left=None if sample is None else sample.ear_left,
            ear_right=None if sample is None else sample.ear_right,
            ear_mean=None if sample is None else sample.ear_mean,
            openness=openness,
            eye_state=self._blinks.state,
            is_closed=self._blinks.is_closed,
            blink_count=self._blinks.blink_count,
            long_closure_count=self._blinks.long_closure_count,
            last_blink_duration_ms=self._blinks.last_blink_duration_ms,
            blinks_per_minute=self._blinks.blinks_per_minute(timestamp),
            blinks_per_minute_extrapolated=self._blinks.is_extrapolated,
            blink_event=blink_event,
            perclos=perclos,
            calibrated=self._thresholds.calibrated,
            calibrating=self._calibrating,
            calibration_progress=(
                self._guided.eyes_progress
                if self._calibrating and self._guided is not None else 0.0
            ),
            status_key=status_key,
            status_params=status_params,
            mar=None if sample is None else sample.mar,
            mouth_state=self._yawns.state,
            yawn_count=self._yawns.yawn_count,
            last_yawn_duration_ms=self._yawns.last_yawn_duration_ms,
            yawn_event=yawn_event,
            closure_ms=self._blinks.closure_ms,
            long_closure_warning=warning,
            last_long_closure=self._last_long_closure,
            posture=posture,
            dyaw=None if offsets is None else offsets[0],
            dpitch=None if offsets is None else offsets[1],
            head_drop_active=self._drops.active,
            head_drop_count=self._drops.count,
            head_drop_event=drop_event,
            calibration_phase=phase,
            calibration_phase_progress=(
                0.0 if self._guided is None else self._guided.phase_progress),
        )
        fatigue = self._fatigue.update(metrics)
        if metrics.status_key is None and fatigue.index is None:
            key = ("fatigue.warmup" if self._fatigue.window.valid_time < self._settings.fatigue.warmup_s
                   else "fatigue.unknown")
            metrics = replace(metrics, status_key=key)
        return replace(metrics, fatigue=fatigue)

    # -- internals -----------------------------------------------------------

    def _detect(self, frame: Frame) -> FaceResult:
        """Landmarks for this frame, or an empty result when there is no model."""
        if self._detector is None:
            return empty_face_result(float(frame.timestamp))
        try:
            return self._detector.detect(frame)
        except LocalizedError:
            # The model went away underneath a running session. Report it the
            # same way a missing file is reported at construction.
            self._model_missing = True
            return empty_face_result(float(frame.timestamp))

    def _measure(self, frame: Frame, result: FaceResult) -> "_Sample | None":
        """EAR, filtered EAR and head pose, or `None` when nothing is measurable.

        The guard around the geometry is not defensive padding: `points` comes
        from outside this module, and PLAN-06 will feed it from a worker thread
        that has no error path of its own. A landmark array of the wrong shape
        is treated exactly like a frame with no face in it.
        """
        points = result.points
        if not result.detected or points is None:
            return None
        try:
            openness = eye_openness(points, robust=True)
            filtered = self._median.push(openness.mean)
            pose = estimate_pose(
                points, (frame.width, frame.height), self._settings.pose)
        except (ValueError, IndexError, TypeError, AttributeError):
            return None
        if not np.isfinite(filtered):
            return None
        try:
            mar: float | None = mouth_aspect_ratio(points)
        except ValueError:
            mar = None
        if mar is not None and not np.isfinite(mar):
            mar = None
        return _Sample(
            ear_left=openness.left,
            ear_right=openness.right,
            ear_mean=float(filtered),
            pose=pose,
            pose_valid=pose is not None and pose.valid,
            mar=mar,
        )

    def _advance_yawn(self, sample: "_Sample | None") -> YawnEvent | None:
        """Feeds the yawn machine one frame, or tells it the face is gone.

        **Not gated on the head pose**, unlike the blink machine, and on
        purpose. The pose gate protects the *eyes* from a downward gaze that
        reads as a closure; a yawn, on the other hand, routinely tips the head
        back past the pitch limit, and gating on it would cut most yawns in
        half. Pitch shortens the vertical lip distances rather than inflating
        them, and the largest yaw the pose gate allows (25°) widens the ratio
        by only 10 % — on a closed-mouth MAR of 0.003-0.02 that is nowhere
        near the threshold.

        A bridged frame repeats the held sample, which is the right answer for
        a 300 ms detector dropout in the middle of a yawn. Beyond the bridge
        the opening in progress is dropped (`YawnDetector.interrupt`).
        """
        if sample is None or sample.mar is None:
            self._yawns.interrupt()
            return None
        if self._calibration_pending or self._guided is not None:
            # The mouth phases ask for a wide opening on purpose; counting it
            # would make every calibration end with a yawn on the counter.
            self._yawns.interrupt()
            return None
        return self._yawns.update(sample.mar, self._now)

    def _advance_posture(
        self, sample: "_Sample | None"
    ) -> tuple[HeadPosture, tuple[float, float] | None, HeadDropEvent | None]:
        """Posture relative to the neutral pose, and the head-drop machine.

        **Not gated on the head pose.** The gate invalidates frames whose
        pitch is beyond ±20°, and a head that has dropped is exactly such a
        frame — gating would make the detector blind to the one thing it is
        for. A bridged frame repeats the held pose, like every other stage. A
        face lost beyond the bridge interrupts a drop without counting it.
        """
        pose = None if sample is None else sample.pose
        neutral = self._personal.neutral
        posture = self._posture.update(pose, neutral)
        offsets = deviation(pose, neutral)
        if sample is None:
            self._drops.interrupt()
            return posture, offsets, None
        event = self._drops.update(
            posture, None if offsets is None else offsets[1], self._now)
        return posture, offsets, event

    def _perclos_closed(self, ear: float, openness: float | None) -> bool:
        """The P80 decision for one valid frame.

        On the calibration's normalised openness, exactly as before, unless
        `PERCLOS_CLOSED` was typed in — then the typed EAR is the criterion.
        """
        manual = self._threshold_set.manual(ThresholdName.PERCLOS_CLOSED)
        if manual is not None:
            return ear <= manual
        return (openness is not None
                and openness <= self._settings.signal.perclos_closed_factor)

    def _within_bridge(self, timestamp: float) -> bool:
        """Whether a lost face is still inside the 300 ms bridging window."""
        if self._last_face_time is None:
            return False
        elapsed_ms = (timestamp - self._last_face_time) * 1000.0
        return 0.0 <= elapsed_ms <= self._settings.blink.gap_bridge_ms

    def _advance_calibration(self, sample: "_Sample | None", bridged: bool) -> None:
        """Feeds one frame to the guided calibration and adopts its results.

        The eye thresholds are adopted the moment the eye phase ends, the
        mouth thresholds and the complete `PersonalCalibration` when the whole
        sequence does. The calibrator is started here rather than in
        `start_calibration()`, on the first frame that arrives, so that its
        clock and the frame timestamps share an origin.

        Samples are **not** gated on `pose.valid`. That gate is self-defeating
        during calibration: closing the eyes alone shifts the estimated pitch
        by about 2°, so near a limit it would drop precisely the closed-eye
        frames that define `ear_closed` — measured live in PLAN-03, where it
        collapsed the separation to 0.048. Bridged frames are skipped instead,
        because they repeat a value that is already in the sample.
        """
        if self._calibration_pending or self._guided is None:
            self._guided = GuidedCalibrator(
                self._settings.signal, self._settings.calibration,
                clock=self._read_clock)
            self._guided.start()
            self._calibration_pending = False
        guided = self._guided

        measured = sample is not None and not bridged
        # No timestamp: the injected clock already *is* the frame timestamp,
        # and pinning the calibrator's idea of "now" to the last frame that
        # carried a face would freeze the progress bar whenever the face is
        # lost.
        guided.add(
            ear=sample.ear_mean if measured and sample is not None else None,
            mar=sample.mar if measured and sample is not None else None,
            pose=(None if not measured or sample is None or sample.pose is None
                  else (sample.pose.yaw, sample.pose.pitch)))

        if self._calibrating:
            if not guided.eyes_complete:
                return
            try:
                thresholds = guided.finish_eyes()
            except LocalizedError as exc:
                # Not usable, so the session continues on the literature
                # defaults and says so. Raising here would take down a frame
                # loop over a condition whose remedy is "please blink during
                # calibration".
                self._calibration_error = exc
                thresholds = Thresholds.fallback(self._settings.signal)
            else:
                self._calibration_error = None
            self._thresholds = thresholds
            self._tracked = thresholds
            self._baseline.reset()
            self._calibrating = False
            # The neutral pose is measured over the eye phase, so it is known
            # now — posture does not have to wait eight more seconds for it.
            self._personal = replace(
                self._personal, eyes=thresholds,
                eyes_fallback=not thresholds.calibrated,
                eyes_error=self._calibration_error,
                neutral=guided.neutral(), pose_fallback=guided.neutral().fallback)
            self._refresh_thresholds()
            return

        if not guided.done:
            return
        personal = guided.finish()
        self._personal = replace(personal, eyes=self._thresholds,
                                 eyes_fallback=not self._thresholds.calibrated,
                                 eyes_error=self._calibration_error)
        self._guided = None
        self._refresh_thresholds()

    def _track_baseline(self, ear: float, timestamp: float) -> None:
        """Feeds one valid frame to the baseline and re-derives the blink
        thresholds from it.

        Only frames on which the machine is `OPEN` count — a closure in
        progress is not the open eye, and a tracked open mode that sank during
        a long closure would take the thresholds down with it. Only a real
        calibration is tracked: the literature fallback is not this person's
        eye, and moving half of it would make it neither theirs nor the
        literature's. A tracked value that fails the calibration's own guards
        leaves the calibration in force.
        """
        if not self._settings.signal.track_baseline:
            return
        if not self._thresholds.calibrated:
            return
        if self._threshold_set.eyes_frozen:
            # A typed-in `T_CLOSE` or `T_OPEN` freezes the pair: a person who
            # typed a number expects to see that number.
            return
        if self._blinks.state is not EyeState.OPEN:
            return
        self._baseline.add(timestamp, ear)
        tracked = self._baseline.ear_open()
        moved = None if tracked is None else self._thresholds.with_open(tracked)
        current = moved if moved is not None else self._thresholds
        if current != self._tracked:
            self._tracked = current
            self._refresh_thresholds()

    # -- thresholds ----------------------------------------------------------

    def _auto_values(self) -> dict[ThresholdName, float]:
        """What the prototype derived for each editable threshold."""
        return {
            ThresholdName.T_CLOSE: self._tracked.auto_t_close,
            ThresholdName.T_OPEN: self._tracked.auto_t_open,
            ThresholdName.PERCLOS_CLOSED: self._thresholds.perclos_closed,
            ThresholdName.YAWN_MAR: self._personal.yawn_threshold(
                self._settings.yawn.mar_threshold),
            ThresholdName.LONG_CLOSURE_WARN_MS:
                self._settings.blink.long_closure_warn_ms,
            ThresholdName.HEAD_DROP_DEG: self._settings.posture.head_drop_deg,
        }

    def _fallback_flags(self) -> dict[ThresholdName, bool]:
        """Which automatic values are not this person's: the literature EAR
        pair and the fixed yawn threshold. The two settings are neither."""
        eyes = not self._thresholds.calibrated
        return {
            ThresholdName.T_CLOSE: eyes,
            ThresholdName.T_OPEN: eyes,
            ThresholdName.PERCLOS_CLOSED: eyes,
            ThresholdName.YAWN_MAR: self._personal.mouth is None,
            ThresholdName.LONG_CLOSURE_WARN_MS: False,
            ThresholdName.HEAD_DROP_DEG: False,
        }

    def _refresh_thresholds(self) -> None:
        """New automatic values in, manual ones kept, machines updated."""
        self._threshold_set = self._threshold_set.with_auto(
            self._auto_values(), self._fallback_flags())
        self._apply_thresholds()

    def _apply_thresholds(self) -> None:
        """Pushes the values in force into every machine that decides on one.

        The one place that happens, so a threshold cannot be applied to the
        blink machine and forgotten for the display, or the other way round.
        """
        values = self._threshold_set
        self._blinks.update_thresholds(self._tracked.with_manual(
            values.manual(ThresholdName.T_CLOSE),
            values.manual(ThresholdName.T_OPEN)))
        self._yawns.set_threshold(values.value(ThresholdName.YAWN_MAR))
        self._blinks.set_long_closure_warn_ms(
            values.value(ThresholdName.LONG_CLOSURE_WARN_MS))
        self._drops.set_threshold(values.value(ThresholdName.HEAD_DROP_DEG))

    def _read_clock(self) -> float:
        """The pipeline's clock: the timestamp of the frame being processed."""
        return self._now

    def _status(
        self,
        face_detected: bool,
        face_count: int,
        pose_valid: bool,
        perclos: PerclosResult,
        long_closure_warning: bool = False,
    ) -> tuple[str | None, dict[str, object]]:
        """The single most important thing to tell the user about this frame.

        Resolved in `STATUS_PRIORITY` order. Returns a key and its parameters;
        turning them into a sentence is the caller's job and the caller's
        language.
        """
        if self._model_missing:
            return "model.missing", {}
        if not face_detected:
            return "face.not_detected", {}
        if long_closure_warning:
            return "status.long_closure_warning", {
                "seconds": f"{self._blinks.closure_ms / 1000.0:.1f}"}
        if not pose_valid:
            return "pose.invalid", {}
        if (perclos.total_frames >= 2
                and perclos.validity < self._settings.perclos.min_validity):
            return "perclos.unreliable", {
                "validity": int(round(perclos.validity * 100.0))}
        if self._calibrating:
            progress = self._guided.eyes_progress if self._guided else 0.0
            return "calibration.running", {"percent": int(round(progress * 100.0))}
        if self._calibration_error is not None:
            # Before the mouth prompt: a refused eye calibration lasts for the
            # whole session, the prompt for eight seconds — and the window
            # shows the prompt on a line of its own anyway.
            return self._calibration_error.key, dict(self._calibration_error.params)
        if self._guided is not None:
            return self._guided.phase.message_key, {}
        if not self._thresholds.calibrated:
            return "calibration.skipped", {}
        mouth_error = self._personal.mouth_error
        if mouth_error is not None:
            return mouth_error.key, dict(mouth_error.params)
        if face_count > 1:
            return "face.multiple", {"count": int(face_count)}
        return None, {}


@dataclass(frozen=True)
class _Sample:
    """One frame's geometry, and the unit that gap bridging holds on to.

    Private: it exists so that "reuse the last known state" is one assignment
    rather than five, which is what keeps a bridged frame from accidentally
    carrying this frame's pose and the previous frame's EAR.
    """

    ear_left: float
    ear_right: float
    ear_mean: float
    pose: HeadPose | None
    pose_valid: bool
    mar: float | None = None


def initial_metrics(settings: Settings | None = None) -> Metrics:
    """A `Metrics` describing "nothing measured yet".

    The GUI needs something to render before the first frame arrives, and a
    `None` there would make every formatter grow a special case. Everything
    reads as absent rather than as zero.
    """
    config = settings if settings is not None else Settings()
    return Metrics(
        timestamp=0.0,
        frame_index=-1,
        fps=0.0,
        face_detected=False,
        face_count=0,
        pose=None,
        pose_valid=False,
        frame_valid=False,
        bridged=False,
        ear_left=None,
        ear_right=None,
        ear_mean=None,
        openness=None,
        eye_state=EyeState.OPEN,
        is_closed=False,
        blink_count=0,
        long_closure_count=0,
        last_blink_duration_ms=None,
        blinks_per_minute=0.0,
        blinks_per_minute_extrapolated=True,
        blink_event=None,
        perclos=empty_perclos_result(config.perclos.window_s),
        calibrated=False,
        calibrating=False,
        calibration_progress=0.0,
        status_key=None,
        status_params={},
    )
