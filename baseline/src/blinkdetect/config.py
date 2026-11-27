"""Every tunable value of the prototype, in one place.

Two rules follow from having this module:

* No other module defines a threshold. Later stages read `Settings` instead of
  introducing a constant of their own, so a value can be changed in exactly one
  file and reviewed in exactly one file.
* The defaults in this module *are* the specification. `config/settings.json`
  is only a materialised copy of them, so a corrupted or deleted file can never
  make the prototype behave differently from its documentation — it falls back
  to these values.

    from blinkdetect.config import Settings
    settings = Settings.load()          # defaults when the file is absent

The thresholds are justified in `CLAUDE.md` under "Signal-processing rules"
and, with their measurements, in the docstrings of the modules that use them. Durations are milliseconds
throughout, never frame counts — the frame rate varies with the lighting, a
blink does not.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Final, TypeVar

from blinkdetect.errors import ConfigError

def _roots() -> tuple[Path, Path]:
    """(writable root, bundled-resource root).

    In a normal checkout: src/blinkdetect/config.py -> src/blinkdetect -> src
    -> repository root, and both roots are the same directory. In a
    PyInstaller build there is no repository, so the two uses split: writable
    state (`config/settings.json`, `data/`) belongs next to the .exe and must
    survive the process exiting, while bundled read-only resources
    (`models/face_landmarker.task`) live wherever PyInstaller unpacked them
    (`sys._MEIPASS`) and are never written to.
    """
    if getattr(sys, "frozen", False):
        writable = Path(sys.executable).resolve().parent
        return writable, Path(getattr(sys, "_MEIPASS", writable))
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root, repo_root


REPO_ROOT: Final[Path]
RESOURCE_ROOT: Final[Path]
REPO_ROOT, RESOURCE_ROOT = _roots()

DEFAULT_SETTINGS_PATH: Final[Path] = REPO_ROOT / "config" / "settings.json"

T = TypeVar("T")


@dataclass(frozen=True)
class CameraSettings:
    """Which device to open, at which size, through which backend.

    `prefer_front` lets a start without `--source` pick the device whose
    DirectShow name marks it as the front camera (`camera.default_camera_index`)
    instead of `index`. It is cleared the moment the operator picks a camera
    in the window: an explicit choice always wins over a guess from a name.

    `backends` is an order of preference, not a set. MSMF comes first because
    it measured 29.7 FPS against 19.9 FPS for DSHOW on the target machine
    (see `CLAUDE.md`, *Measured facts*), which is worth its ~2.5 s slower open.
    """

    index: int = 0
    width: int = 640
    height: int = 480
    backends: tuple[str, ...] = ("MSMF", "DSHOW")
    prefer_front: bool = True


@dataclass(frozen=True)
class SignalSettings:
    """Filtering, and the calibration-derived eye-openness thresholds.

    `median_window` is the median filter length in the decision path. Never
    raise it: a longer window smooths away exactly the short blinks the
    prototype has to catch.

    `min_separation` is the smallest usable distance between the open and the
    closed EAR. Below it the calibration is rejected instead of producing
    thresholds that would fire on noise.

    The two factors define the hysteresis, both measured from the closed EAR:
    `T_close = ear_closed + t_close_factor * separation` to enter the closed
    state, `T_open = ear_closed + t_open_factor * separation` to leave it.
    `t_open_factor` is strictly the larger of the two; the gap between them is
    what stops the counter chattering at the threshold.

    `perclos_closed_factor` is the P80 criterion: a normalised openness at or
    below 0.20 counts as closed. That is deliberately a separate definition
    from the blink threshold.

    `track_baseline` lets the blink thresholds follow the open eye after
    calibration, over the last `baseline_window_s` seconds of open-eye frames
    (`calibration.BaselineTracker`). The closed mode and the PERCLOS
    normalisation stay where the calibration put them.
    """

    median_window: int = 3
    calibration_seconds: float = 10.0
    min_separation: float = 0.08
    t_close_factor: float = 0.35
    t_open_factor: float = 0.55
    perclos_closed_factor: float = 0.20
    track_baseline: bool = True
    baseline_window_s: float = 30.0


@dataclass(frozen=True)
class BlinkSettings:
    """Temporal gates of the blink state machine, all in milliseconds.

    `min_closed_ms` is about two frames at 30 FPS. Shorter closures cannot be
    told apart from noise at this frame rate — a documented physical limit of
    the camera, not something to tune around.

    `max_blink_ms` separates a blink from a drowsiness episode: a longer
    closure is one continuous event and is reported separately, never counted
    as a blink.

    `reopen_ms` is how long the eye must stay above the open threshold before
    the closure is accepted as finished, and `gap_bridge_ms` how long a lost
    face may hold the previous state before the measurement turns invalid.

    `long_closure_warn_ms` is when the long-closure **warning** fires, while
    the eye is still shut. Deliberately a second number next to
    `max_blink_ms`: that one is physiology (a blink does not last longer) and
    decides what is *classified* as a long closure; this one is a user choice
    (how long a closure may last before somebody wants to be told) and can be
    changed in the window's threshold panel. Initial choice, measured in
    PLAN-12.
    """

    min_closed_ms: float = 70.0
    max_blink_ms: float = 500.0
    reopen_ms: float = 40.0
    gap_bridge_ms: float = 300.0
    long_closure_warn_ms: float = 1000.0


@dataclass(frozen=True)
class YawnSettings:
    """The yawn detector (`yawn.py`), all durations in milliseconds.

    `mar_threshold` is the mouth aspect ratio at or above which the mouth
    counts as open. `min_open_ms` is the shortest opening that is a yawn —
    speech and a laugh open the mouth for a fraction of that. `close_confirm_ms`
    is how long the mouth must stay below the threshold before an opening is
    accepted as over, so that one yawn whose MAR dips for a frame is not split
    into two.

    **Not yet measured against a real yawn.** 0.32 and 1.2 s come from the
    earlier prototype this feature was taken from. What *is* measured is the
    other side: on all nine recordings of this project the closed-mouth MAR
    stays at 0.003-0.02 (median) and never exceeds 0.196, so 0.32 produces no
    false yawn on any of them. The yawn scenarios in the README's test plan
    are what will place the threshold properly.
    """

    mar_threshold: float = 0.32
    min_open_ms: float = 1200.0
    close_confirm_ms: float = 250.0


@dataclass(frozen=True)
class CalibrationSettings:
    """The guided calibration after the eye phase (`calibration.GuidedCalibrator`).

    The eye phase keeps its own length, `SignalSettings.calibration_seconds`.
    After it come two mouth phases — relaxed and closed, then wide open as for
    a yawn — each preceded by `phase_gap_s` whose samples are thrown away: the
    person needs a moment to read the next prompt and move, and the frames of
    that movement belong to neither phase.

    `yawn_factor` places the yawn threshold on the way from the closed to the
    wide-open mouth, `mar_closed + yawn_factor * (mar_open - mar_closed)`. At
    0.6 a mouth opened as far as for speech stays under it; whether it really
    does is measured in PLAN-12 on the talking and laughing recordings — until
    then 0.6 is an initial choice. `min_mouth_separation` refuses a mouth
    calibration in which the mouth never opened (every recording of this
    project so far: closed-mouth MAR 0.003-0.02, never above 0.196), and the
    fixed `YawnSettings.mar_threshold` stays in force instead. 0.15 is half the
    fixed threshold: an opening smaller than that is not the deliberate wide
    opening the prompt asked for. Both are initial choices, measured in
    PLAN-12. The durations are initial choices too: three seconds is long
    enough for a median and a 90th percentile at 30 FPS (90 frames).
    """

    mouth_closed_s: float = 3.0
    mouth_open_s: float = 3.0
    phase_gap_s: float = 1.0
    yawn_factor: float = 0.6
    min_mouth_separation: float = 0.15


@dataclass(frozen=True)
class PostureSettings:
    """Head posture classes and the head-drop event (`head_posture.py`).

    Every angle is a deviation from the person's own **neutral pose**, measured
    during the eye phase of the calibration, never an absolute one: on
    `recordings/headmove.mp4` a person looking straight at the screen already
    reads pitch -5° to -9°, because the camera sits above the eyes.

    `turn_deg` and `tilt_deg` open the TURNED and TILTED classes;
    `hysteresis_deg` is how far back inside the limit a deviation has to come
    before the class is left again, so a head held at 15° ± 1° does not
    flicker. `tilt_deg` sits below the pose gate's `max_pitch_deg` (20°) so a
    tilt is named before the frame is invalidated. Initial choices, measured
    in PLAN-12.

    `head_drop_deg` / `head_drop_min_ms` / `head_drop_release_ms` define the
    head-drop event: the head more than 15° below neutral for at least 2 s,
    ended by 300 ms back above — the same shape as the yawn machine. Two
    seconds is what separates a glance at the keyboard (well under a second)
    from a head that sinks and stays; initial choice, measured in PLAN-12.
    """

    turn_deg: float = 15.0
    tilt_deg: float = 12.0
    hysteresis_deg: float = 3.0
    head_drop_deg: float = 15.0
    head_drop_min_ms: float = 2000.0
    head_drop_release_ms: float = 300.0


@dataclass(frozen=True)
class PerclosSettings:
    """Sliding window for the PERCLOS value.

    Below `min_validity` valid time in the window, PERCLOS is shown as an em
    dash plus a warning: a number computed from half a window would look just
    as trustworthy as a real one.
    """

    window_s: float = 60.0
    min_validity: float = 0.5


@dataclass(frozen=True)
class PoseSettings:
    """Head-pose gate.

    Beyond these angles the eye landmarks foreshorten and a downward gaze
    reads as a closed eye, so the frame is marked invalid instead of being
    counted.
    """

    max_yaw_deg: float = 25.0
    max_pitch_deg: float = 20.0


@dataclass(frozen=True)
class CsvSettings:
    """`dialect` is "excel_de" (decimal comma) or "standard" (decimal point);
    `sample_every_n` thins the export without affecting the computation."""

    dialect: str = "excel_de"
    sample_every_n: int = 1


@dataclass(frozen=True)
class UiSettings:
    """`calibrate_on_start` arms the guided calibration on the first frame of
    every Start, so a session never runs on somebody else's thresholds just
    because nobody pressed **Kalibrieren**."""

    language: str = "de"
    graph_seconds: float = 10.0
    calibrate_on_start: bool = True


@dataclass(frozen=True)
class FatigueSettings:
    """Initial rule-based anchors, not fitted or medically validated.

    PERCLOS normal/severe: Wierwille/Dinges P80, severe cut 0.15.
    Long closures: >500 ms is abnormal; three in 120 s is decisive.
    Blink duration: alert 100–200 ms, prolonged with fatigue (Schleicher 2008).
    Yawns: rare events, three in 300 s; initial engineering choice.
    Head drops: two in 300 s; initial choice, reading is a confounder.
    Blink rate: 20–35/min, weak because dry air/screens/talking also raise it.
    Weights: literature-backed PERCLOS 30, direct closures 20, duration/yawns
    15 each, confounded head drops/rate 10 each (see fatigue.py).
    Coverage/share 0.5 follow the existing invalid-time exclusion rule.
    Three blinks avoid a single-event mean; 30 valid seconds is warm-up.
    Levels 31/61 and four-point hysteresis are initial presentation choices.
    All values remain configurable; PLAN-12 supplies event measurements.
    """

    perclos_weight: float = 30.0
    """Highest: validated P80 literature (Wierwille/Dinges)."""
    long_closure_weight: float = 20.0
    """Second: most direct sign, a sustained eye closure (PLAN-11 rule)."""
    blink_duration_weight: float = 15.0
    """Prolonged blinks support P80 (Schleicher et al. 2008); correlated EAR."""
    yawn_weight: float = 15.0
    """Rare fatigue cue; initial rule, also confounded by laughing."""
    head_drop_weight: float = 10.0
    """Weak alone: reading mimics nodding off (initial PLAN-11 choice)."""
    blink_rate_weight: float = 10.0
    """Lowest: dry air, screens and talking confound it (PLAN-11)."""
    perclos_normal: float = 0.075
    """Half the literature severe cut, initial normal P80 anchor."""
    perclos_severe: float = 0.15
    """Usual Wierwille/Dinges P80 drowsiness cut."""
    long_closure_normal: float = 0.0
    """No >500 ms events is the normal reference (PLAN-11)."""
    long_closure_severe: float = 3.0
    """Three abnormal closures in two minutes, initial engineering rule."""
    blink_duration_normal: float = 150.0
    """Midpoint of the alert 100–200 ms range (Schleicher et al. 2008)."""
    blink_duration_severe: float = 400.0
    """Prolonged drowsy blink anchor (Schleicher et al. 2008; PLAN-11)."""
    yawn_normal: float = 0.0
    """No yawn in the window is the normal reference (PLAN-11)."""
    yawn_severe: float = 3.0
    """Three yawns in five minutes, initial engineering rule."""
    head_drop_normal: float = 0.0
    """No sustained drop is the normal reference (PLAN-11)."""
    head_drop_severe: float = 2.0
    """Two sustained drops in five minutes, initial engineering rule."""
    blink_rate_normal: float = 20.0
    """Initial population alert anchor in blinks/min (PLAN-11)."""
    blink_rate_severe: float = 35.0
    """Initial elevated-rate anchor, explicitly weak/confounded (PLAN-11)."""
    blink_window_s: float = 60.0
    """One minute, matching existing PERCLOS/rate time scales (PLAN-11)."""
    long_closure_window_s: float = 120.0
    """Two-minute window for rare abnormal closures (PLAN-11)."""
    yawn_window_s: float = 300.0
    """Five-minute window because yawns are rare (PLAN-11)."""
    head_drop_window_s: float = 300.0
    """Five-minute window for rare sustained drops (PLAN-11)."""
    min_feature_coverage: float = 0.5
    """Half valid time, following the PERCLOS invalid-time rule."""
    min_blinks: int = 3
    """Three events avoid single-blink statistics, initial PLAN-11 choice."""
    min_weight_share: float = 0.5
    """Half the enabled evidence weight must be available (PLAN-11)."""
    warmup_s: float = 30.0
    """Thirty valid seconds after calibration, initial PLAN-11 choice."""
    yellow_from: float = 31.0
    """Initial PLAN-11 traffic-light yellow bound."""
    red_from: float = 61.0
    """Initial PLAN-11 traffic-light red bound."""
    level_hysteresis: float = 4.0
    """Four points of downward deadband prevent flashing (PLAN-11)."""


@dataclass(frozen=True)
class EvaluationSettings:
    """Interval matching allows 0.5 s annotation error on each side (PLAN-11)."""

    interval_tolerance_s: float = 0.5


@dataclass(frozen=True)
class Settings:
    """The complete tree. Immutable — use `dataclasses.replace` to vary one."""

    camera: CameraSettings = field(default_factory=CameraSettings)
    signal: SignalSettings = field(default_factory=SignalSettings)
    blink: BlinkSettings = field(default_factory=BlinkSettings)
    yawn: YawnSettings = field(default_factory=YawnSettings)
    perclos: PerclosSettings = field(default_factory=PerclosSettings)
    pose: PoseSettings = field(default_factory=PoseSettings)
    csv: CsvSettings = field(default_factory=CsvSettings)
    ui: UiSettings = field(default_factory=UiSettings)
    # Appended after the original groups: a `settings.json` written before
    # they existed simply lacks the keys and loads with these defaults.
    calibration: CalibrationSettings = field(default_factory=CalibrationSettings)
    posture: PostureSettings = field(default_factory=PostureSettings)
    fatigue: FatigueSettings = field(default_factory=FatigueSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        """Reads `path`, falling back to the defaults for anything absent.

        A missing file is not an error, and is deliberately *not* created here:
        writing on read would turn a diagnostic run into a configuration
        change. Use `save()` to create it explicitly.

        Unknown keys are ignored, so a file written by a later version still
        loads. A file that is not valid JSON, or whose values cannot be
        interpreted, raises `ConfigError` instead — falling back silently there
        would hide an edit the user believes is in effect.
        """
        target = DEFAULT_SETTINGS_PATH if path is None else Path(path)
        if not target.exists():
            return cls()

        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(
                "config.invalid", path=str(target), error=str(exc)) from exc

        if not isinstance(raw, dict):
            raise ConfigError(
                "config.invalid", path=str(target),
                error=f"expected an object, found {type(raw).__name__}")

        try:
            return _merge(cls(), raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                "config.invalid", path=str(target), error=str(exc)) from exc

    def save(self, path: Path | None = None) -> None:
        """Writes the tree as indented JSON, creating the directory if needed.

        The write goes through a temporary file and an atomic replace, so an
        interrupted run cannot leave behind a half-written file that `load()`
        would then reject.
        """
        target = DEFAULT_SETTINGS_PATH if path is None else Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        tmp = target.with_suffix(target.suffix + ".part")
        tmp.write_text(payload + "\n", encoding="utf-8")
        tmp.replace(target)

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-compatible mapping; tuples become lists."""
        return _to_plain(self)


def _to_plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, tuple):
        return [_to_plain(item) for item in value]
    return value


def _merge(instance: T, data: dict[str, Any]) -> T:
    """Returns a copy of `instance` with the keys present in `data` applied.

    Values are coerced to the type of the corresponding default. That is what
    turns `backends` back into a tuple after a JSON round trip, and what keeps
    a `640.0` in the file from making `width` a float.
    """
    updates: dict[str, Any] = {}
    for spec in fields(instance):  # type: ignore[arg-type]
        if spec.name not in data:
            continue  # missing keys keep their default
        current = getattr(instance, spec.name)
        updates[spec.name] = _coerce(spec.name, current, data[spec.name])
    return replace(instance, **updates)  # type: ignore[type-var]


def _coerce(name: str, default: Any, value: Any) -> Any:
    if is_dataclass(default):
        if not isinstance(value, dict):
            raise TypeError(f"{name}: expected an object, got {type(value).__name__}")
        return _merge(default, value)
    if isinstance(default, tuple):
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            raise TypeError(f"{name}: expected a list, got {type(value).__name__}")
        return tuple(value)
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise TypeError(f"{name}: expected true or false")
        return value
    if isinstance(default, int):
        # bool subclasses int, so an accidental `true` must not become 1.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name}: expected a number, got {type(value).__name__}")
        return int(value)
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name}: expected a number, got {type(value).__name__}")
        return float(value)
    if isinstance(default, str):
        if not isinstance(value, str):
            raise TypeError(f"{name}: expected a string, got {type(value).__name__}")
        return value
    return value
