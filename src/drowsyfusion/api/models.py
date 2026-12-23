"""Request and response models: the contract between server and frontend.

`frontend/src/api/schema.ts` is generated from the OpenAPI document these
models produce; the frontend has no hand-written API types.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from drowsyfusion.fusion.base import LevelMap

_LEVELS = LevelMap()
Level = Literal["unknown", "green", "yellow", "red"]


class Strict(BaseModel):
    """Requests: a misspelt field is an error, not ignored."""

    model_config = ConfigDict(extra="forbid")


class ErrorDetail(BaseModel):
    code: str
    message_de: str
    message_en: str


class ErrorResponse(BaseModel):
    detail: ErrorDetail


# --------------------------------------------------------------- recordings
class DatasetInfo(BaseModel):
    name: str
    recordings: int
    cached: int
    label_kind: str | None


class RecordingInfo(BaseModel):
    id: str
    dataset: str
    subject: str
    scenario: str
    label_kind: str
    duration_s: float | None
    frames: int | None
    has_video: bool
    has_truth: bool
    cached: bool


class SeriesResponse(BaseModel):
    recording: str
    step_s: float
    t: list[float]
    fields: dict[str, list[float | None]]
    in_segment: list[bool]


class Interval(BaseModel):
    kind: str
    start: float
    end: float


class KssReport(BaseModel):
    t: float
    value: int
    at: str


class TruthResponse(BaseModel):
    recording: str
    annotated: list[str] = Field(description="Event kinds that were annotated at all; others are unknown, not absent.")
    blinks: list[float]
    intervals: list[Interval]
    detected: list[Interval] = Field(description="Events the baseline detected.")
    kss: list[KssReport]


# ------------------------------------------------------------------- fusion
class ParamInfo(BaseModel):
    name: str
    type: Literal["number", "choice", "boolean"]
    default: float | str | bool
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[str] | None = None
    label_de: str
    label_en: str


class FuserInfoModel(BaseModel):
    type: str
    label_de: str
    label_en: str
    summary_de: str
    summary_en: str
    params: list[ParamInfo]
    needs_reference: bool
    available: bool = Field(description="False for supervised approaches while no labelled data exist.")


class FeatureInfo(BaseModel):
    name: str
    weight: float
    normal: float
    severe: float


class WindowInfo(BaseModel):
    name: str
    default: float
    min: float
    max: float


class FusersResponse(BaseModel):
    fusers: list[FuserInfoModel]
    features: list[FeatureInfo]
    windows: list[WindowInfo]
    normalisers: list[str]
    yellow_from: float
    red_from: float
    hysteresis: float


class NormaliserConfig(Strict):
    kind: Literal["anchors", "zscore", "percentile"] = "anchors"


class SmoothingConfig(Strict):
    kind: Literal["none", "ema", "median"] = "none"
    seconds: float = Field(0.0, ge=0, le=120)


class LevelsConfig(Strict):
    yellow_from: float = Field(_LEVELS.yellow_from, ge=0, le=100)
    red_from: float = Field(_LEVELS.red_from, ge=0, le=100)
    hysteresis: float = Field(_LEVELS.hysteresis, ge=0, le=50)


class FuserConfig(Strict):
    type: str
    name: str | None = Field(None, min_length=1, max_length=40)
    params: dict[str, float | str | bool] = {}
    weights: dict[str, float] | None = None
    normaliser: NormaliserConfig = NormaliserConfig()
    smoothing: SmoothingConfig = SmoothingConfig()
    levels: LevelsConfig | None = None

    def config(self) -> dict[str, Any]:
        out = self.model_dump(exclude_none=True)
        out["name"] = self.name or self.type
        return out


class FuseRequest(Strict):
    dataset: str = "baseline"
    recording: str
    fuser: FuserConfig
    windows: dict[str, float] = {}
    step_s: float = Field(0.5, ge=0.1, le=10)


class FusedSeries(BaseModel):
    name: str
    index: list[float | None]
    confidence: list[float]
    level: list[Level]
    override: list[bool]
    contributions: dict[str, list[float | None]]


class FuseSummary(BaseModel):
    scored_share: float
    median: float | None
    p90: float | None
    share_yellow: float | None
    share_red: float | None
    mean_abs_difference: float | None = Field(description="Mean absolute difference from the baseline index.")


class FuseResponse(BaseModel):
    recording: str
    t: list[float]
    result: FusedSeries
    baseline: FusedSeries
    summary: FuseSummary
    baseline_summary: FuseSummary
    monotone: bool
    fitted_on: int = Field(description="Reference recordings used for fitting; the shown one is never among them.")
    elapsed_ms: float


# -------------------------------------------------------------- experiments
class ExperimentInfo(BaseModel):
    id: str
    kind: str
    description: str
    truth: str
    status: Literal["done", "outdated", "missing"]
    """outdated: the configuration changed after the last run."""
    tables: list[str]
    figures: list[str]


class Table(BaseModel):
    name: str
    columns: list[str]
    rows: list[list[float | str | bool | None]]


class ExperimentResults(BaseModel):
    info: ExperimentInfo
    config: dict[str, Any]
    summary: dict[str, Any]
    findings: list[str]
    tables: list[Table]


class JobInfo(BaseModel):
    id: str
    experiment: str
    state: Literal["running", "done", "failed", "cancelled"]
    lines: list[str]


class EvaluationSummary(BaseModel):
    available: bool
    systems: Table | None = None
    friedman: Table | None = None
    wilcoxon: Table | None = None
    response: Table | None = None
    monotonicity: Table | None = None
    robustness: Table | None = None
    robustness_friedman: Table | None = None
    robustness_summary: Table | None = None
    criteria: Table | None = None


# --------------------------------------------------------------------- live
class CameraModel(BaseModel):
    index: int
    width: int
    height: int


class LiveMetrics(BaseModel):
    face: bool
    face_count: int
    frame_valid: bool
    openness: float | None
    ear: float | None
    mar: float | None
    pitch: float | None
    yaw: float | None
    eye_state: str
    posture: str
    perclos: float | None
    perclos_validity: float
    blink_count: int
    long_closure_count: int
    yawn_count: int
    head_drop_count: int
    blinks_per_minute: float
    long_closure_warning: bool
    calibrated: bool
    calibrating: bool
    calibration_phase: str | None
    calibration_progress: float
    message_de: str | None
    message_en: str | None


class LiveFuserOutput(BaseModel):
    name: str
    index: float | None
    level: Level
    confidence: float
    override: bool
    contributions: dict[str, float]


class LiveTick(BaseModel):
    number: int
    t: float
    values: dict[str, float | None]
    coverage: dict[str, float]
    fusers: list[LiveFuserOutput]
    baseline_index: float | None
    baseline_level: str


class LiveEventModel(BaseModel):
    id: int
    t: float
    kind: str
    duration_ms: float | None
    value: int | None


class LiveRecording(BaseModel):
    id: str
    participant: str
    seconds: float
    kss: int
    last_kss_s: float | None
    video: bool
    study: bool
    kss_interval_min: float | None


class LiveMessage(BaseModel):
    """Header of every binary WebSocket message (see `live_ws`)."""

    type: Literal["update"] = "update"
    seq: int
    state: Literal["idle", "starting", "running", "ended", "error"]
    source: str | None
    width: int | None
    height: int | None
    fps: float
    overlay: str
    metrics: LiveMetrics | None
    tick: LiveTick | None
    events: list[LiveEventModel]
    recording: LiveRecording | None
    unavailable: list[str]
    """Fusers left out because their reference recordings are missing."""
    error: ErrorDetail | None


class LiveStatus(BaseModel):
    message: LiveMessage
    history: list[LiveTick]
    fusers: list[dict[str, Any]]


class LiveCommand(Strict):
    """What a viewer may send over the WebSocket."""

    action: Literal["start", "stop", "calibrate", "overlay", "fusers", "record", "stop_recording"]
    camera: int | None = Field(None, ge=0, le=15)
    dataset: str | None = None
    recording: str | None = None
    overlay: Literal["none", "eyes", "mesh"] | None = None
    fusers: list[FuserConfig] | None = Field(None, min_length=1, max_length=8)
    participant: str | None = Field(None, max_length=16)
    video: bool = True
    consent: bool = False
    study: bool = False
    kss_interval_min: float | None = Field(None, ge=1, le=120)
    note: str = Field("", max_length=500)


class LiveReply(BaseModel):
    """Text message that answers a command."""

    type: Literal["ok", "error"]
    action: str
    error: ErrorDetail | None = None


class KssRequest(Strict):
    value: int = Field(ge=1, le=9)


class KssResponse(BaseModel):
    t: float
    value: int


class SessionInfo(BaseModel):
    id: str
    participant: str
    started_at: str
    ended_at: str | None
    duration_s: float
    frames: int
    source: str
    study: bool
    video: str | None
    note: str
    kss: list[KssReport]
