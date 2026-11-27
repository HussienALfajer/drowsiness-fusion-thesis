"""Ground truth, matching and the numbers Aufgabe 8 is graded on.

Every earlier module answers "what does the prototype measure?". This one
answers the only question a test protocol may rest on: **how often is that
measurement right**, judged against a list of blinks a human marked without
looking at the detector.

Three parts, deliberately separable:

* a **ground-truth file** — `<clip>.truth.json` next to the recording, holding
  video-relative blink times. Video-relative rather than wall-clock, because a
  clip decoded at 85 FPS on this machine replays in a third of its real time
  and every annotation would land somewhere else on replay;
* the **matcher** — greedy nearest neighbour inside a +/-300 ms window,
  producing TP / FP / FN and therefore precision, recall and F1. It is fifty
  lines and it is the piece most likely to be subtly wrong, so it is pure,
  takes two lists of floats and is tested on synthetic data alone;
* the **clip evaluation** — one pass of the real pipeline over one recording,
  collecting the detected blinks plus the supporting figures (detection rate,
  frame rate, EAR stability, PERCLOS) and matching them.

## Why the tolerance is +/-300 ms

A person marking blinks in a video presses the key *after* seeing the eye
close: human reaction time to a visual cue is 200-300 ms, and it varies. The
tolerance absorbs that lag instead of pretending it is not there. It is far
wider than the quantity being judged (a blink lasts 100-400 ms) and far
narrower than the gap between two blinks at any natural rate (2-4 s), so it
cannot merge two neighbouring blinks into one match — which is exactly the
property the two double-count tests in `tests/test_evaluate.py` pin down.

Detections are compared at the **midpoint of the closure**, because that is
what a human perceives as "the blink": the start is a moving eyelid nobody
reacts to, and the end is already over.

## Why calibration is cut out of the evaluated interval

The prototype spends its first ten seconds measuring this person's open and
closed EAR, and deliberately counts nothing during them. Comparing the whole
annotation against a run that was blind for its first ten seconds would
manufacture a false negative for every blink in that window — around fourteen
of them on the reference clip, an invented recall of 0.75 for a detector that
did nothing wrong. So `evaluate_clip()` records the moment counting began and
judges both lists from there on, and `ClipEvaluation.evaluated_s` reports how
much of the clip that left.

## Fixed against personal thresholds (Aufgabe 9)

`compare_thresholds()` runs every annotated clip twice — once on the
literature EAR pair with no calibration and no tracking (**fixed**), once with
the guided calibration on the clip's first seconds and tracking on
(**personal**) — and scores both over **the same span**: the one after the
personal run's calibration. Scoring the fixed run from the first frame would
hand it ten seconds the personal run was not allowed to count in, and the
comparison would favour it for a reason that has nothing to do with the
thresholds.

Nothing here draws, prints or decides a language: the matrix headers are i18n
keys and the caller hands in the `Translator`, exactly as `recorder.py` does.
"""
from __future__ import annotations

import json
import math
import time
import statistics
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Final, Iterable, Mapping, Sequence

import numpy as np

from blinkdetect.blink import EyeState
from blinkdetect.calibration import Thresholds
from blinkdetect.camera import VideoFileSource, frame_clock, stamp
from blinkdetect.config import Settings
from blinkdetect.errors import LocalizedError
from blinkdetect.i18n import Translator
from blinkdetect.landmarks import FaceLandmarkDetector
from blinkdetect.pipeline import BlinkPipeline, Metrics
from blinkdetect.recorder import EXCEL_DE, CsvDialect, format_cell, write_table

TRUTH_SUFFIX: Final[str] = ".truth.json"
"""`recordings/normal.mp4` is annotated in `recordings/normal.truth.json`.

Next to the clip rather than in a separate folder: the two only mean anything
together, and a truth file that has been separated from its recording is
indistinguishable from one that belongs to a different take."""

TRUTH_VERSION: Final[int] = 1

DEFAULT_PERSON: Final[str] = "P1"
"""The `person` a truth file names when it names none. Every recording made so
far shows the same person, so an absent field means that one."""

DEFAULT_TOLERANCE_S: Final[float] = 0.3
"""The matching window, +/-300 ms. See the module docstring."""

_EPSILON_S: Final[float] = 1e-9
"""One nanosecond, so that "exactly at the tolerance" counts as a match.

The same reasoning as `blink._EPSILON_S`: the values compared here are
differences of floats, and an exact boundary would otherwise fall on either
side of `<=` depending on rounding that has nothing to do with the eye."""

VIDEO_SUFFIXES: Final[tuple[str, ...]] = (".mp4", ".avi", ".mkv", ".mov")

CONDITION_PREFIX: Final[str] = "reference_"
"""Stripped from a clip's stem to get its row label in the protocol.

`recordings/reference_normal.mp4` predates the test matrix and is the baseline
row of it, so it labels itself `normal` like every clip recorded afterwards.
Only this one prefix is stripped; anything else is its own condition."""


class TruthError(LocalizedError):
    """A ground-truth file is missing, unreadable or not about this clip."""


# ---------------------------------------------------------------------------
# ground truth
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroundTruth:
    """What a human marked on one clip, and enough context to trust it.

    `fps` and `frame_count` are stored even though the times are already in
    seconds: they are what makes a truth file falsifiable. A file whose
    `frame_count` does not match the clip it sits next to was annotated on a
    different take, and that is worth finding out before its numbers reach a
    protocol.
    """

    clip: str
    fps: float
    frame_count: int
    blinks: tuple[float, ...]
    annotated_at: str = ""
    annotator_note: str = ""
    version: int = TRUTH_VERSION
    person: str = DEFAULT_PERSON
    """Who is in the clip — what `compare_thresholds()` counts persons by."""
    sequence: str = ""
    long_closures: tuple[tuple[float, float], ...] = ()
    yawns: tuple[tuple[float, float], ...] = ()
    head_drops: tuple[tuple[float, float], ...] = ()

    @property
    def count(self) -> int:
        return len(self.blinks)

    def within(self, start: float, end: float | None = None) -> tuple[float, ...]:
        """The marks inside `[start, end]` — the interval actually evaluated."""
        return tuple(
            value for value in self.blinks
            if value >= start and (end is None or value <= end)
        )

    def to_dict(self) -> dict[str, Any]:
        """The exact JSON shape, in the order the plan specifies.

        `person` is written only when it is not the default, so every truth
        file annotated before the field existed round-trips unchanged.
        """
        data: dict[str, Any] = {
            "version": int(self.version),
            "clip": str(self.clip),
            "fps": float(self.fps),
            "frame_count": int(self.frame_count),
            "blinks": [round(float(value), 4) for value in self.blinks],
            "annotated_at": str(self.annotated_at),
            "annotator_note": str(self.annotator_note),
        }
        if self.person != DEFAULT_PERSON:
            data["person"] = str(self.person)
        if self.version >= 2:
            data.update(sequence=self.sequence, person=self.person,
                        long_closures=[list(pair) for pair in self.long_closures],
                        yawns=[list(pair) for pair in self.yawns],
                        head_drops=[list(pair) for pair in self.head_drops])
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any], path: Path | str = "") -> "GroundTruth":
        """Parses one file. Raises `TruthError` rather than half-filling itself.

        A truth file is written by hand-driven tooling and edited by hand often
        enough that "the JSON parsed" is not the same as "this is an
        annotation". Every field is checked here, once, so that no consumer has
        to guess what a missing `blinks` key means.
        """
        if not isinstance(data, dict):
            raise TruthError("eval.truth_invalid", path=str(path),
                             error="not an object")
        blinks = data.get("blinks")
        if not isinstance(blinks, (list, tuple)):
            raise TruthError("eval.truth_invalid", path=str(path),
                             error="blinks missing")
        try:
            values = tuple(sorted(float(value) for value in blinks))
        except (TypeError, ValueError) as exc:
            raise TruthError("eval.truth_invalid", path=str(path),
                             error=str(exc)) from exc
        if any(not math.isfinite(value) for value in values):
            raise TruthError("eval.truth_invalid", path=str(path),
                             error="blinks not finite")
        return cls(
            clip=str(data.get("clip", "")),
            fps=float(data.get("fps", 0.0) or 0.0),
            frame_count=int(data.get("frame_count", 0) or 0),
            blinks=values,
            annotated_at=str(data.get("annotated_at", "")),
            annotator_note=str(data.get("annotator_note", "")),
            version=int(data.get("version", TRUTH_VERSION) or TRUTH_VERSION),
            person=str(data.get("person", DEFAULT_PERSON) or DEFAULT_PERSON),
            sequence=str(data.get("sequence", "")),
            long_closures=_truth_intervals(data.get("long_closures", []), path),
            yawns=_truth_intervals(data.get("yawns", []), path),
            head_drops=_truth_intervals(data.get("head_drops", []), path),
        )


def _truth_intervals(values: object, path: Path | str) -> tuple[tuple[float, float], ...]:
    """Reject unfinished, reversed and non-finite interval annotations."""
    try:
        if not isinstance(values, (list, tuple)):
            raise ValueError("intervals")
        result = []
        for pair in values:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("interval")
            start, end = float(pair[0]), float(pair[1])
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
                raise ValueError("interval")
            result.append((start, end))
        return tuple(sorted(result))
    except (TypeError, ValueError) as exc:
        raise TruthError("eval.truth_invalid", path=str(path), error=str(exc)) from exc


def truth_path(clip: Path | str) -> Path:
    """`recordings/normal.mp4` -> `recordings/normal.truth.json`."""
    target = Path(clip)
    return target.with_name(target.stem + TRUTH_SUFFIX)


def write_truth(truth: GroundTruth, path: Path | str | None = None) -> Path:
    """Writes the annotation as UTF-8 JSON and returns where it went.

    Written through a temporary file in the same directory and then moved into
    place: an annotation session is twenty minutes of somebody's attention, and
    a crash during the write must not be able to leave a truncated file where
    the previous good one was.
    """
    target = Path(path) if path is not None else truth_path(truth.clip)
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.with_suffix(target.suffix + ".part")
    scratch.write_text(
        json.dumps(truth.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    scratch.replace(target)
    return target


def read_truth(path: Path | str) -> GroundTruth:
    """Reads one annotation file. Raises `TruthError` when it cannot."""
    target = Path(path)
    if not target.exists():
        raise TruthError("eval.truth_missing", path=str(target))
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TruthError("eval.truth_invalid", path=str(target),
                         error=str(exc)) from exc
    return GroundTruth.from_dict(data, target)


def load_truth(clip: Path | str) -> GroundTruth | None:
    """The annotation belonging to `clip`, or `None` when there is none.

    The `None` case is not an error: most recordings are not annotated yet, and
    an evaluation without ground truth still reports every figure that does not
    need one — which is what keeps an unannotated row in the protocol honest
    instead of absent.
    """
    target = truth_path(clip)
    if not target.exists():
        return None
    return read_truth(target)


# ---------------------------------------------------------------------------
# matching
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Match:
    """One annotated blink and the detection that was paired with it."""

    truth: float
    detected: float

    @property
    def offset_s(self) -> float:
        """`detected - truth`. Positive means the detector was late."""
        return self.detected - self.truth

    @property
    def offset_ms(self) -> float:
        return self.offset_s * 1000.0


@dataclass(frozen=True)
class MatchResult:
    """The outcome of one comparison, with the pairs it was derived from.

    The pairs travel with the counts on purpose. `F1 = 0.87` is not reviewable;
    the three detections that went unmatched, with their times, are — and they
    are what turns "the dim row is worse" into a statement about which blinks
    were lost.
    """

    matches: tuple[Match, ...]
    false_positives: tuple[float, ...]
    false_negatives: tuple[float, ...]
    tolerance_s: float = DEFAULT_TOLERANCE_S

    # -- counts --------------------------------------------------------------

    @property
    def true_positives(self) -> int:
        return len(self.matches)

    @property
    def truth_count(self) -> int:
        return len(self.matches) + len(self.false_negatives)

    @property
    def detected_count(self) -> int:
        return len(self.matches) + len(self.false_positives)

    # -- rates ---------------------------------------------------------------

    @property
    def precision(self) -> float:
        """`TP / (TP + FP)`, and **0.0 when nothing was detected at all**.

        Defined rather than undefined, and stated here because the choice is
        arguable: a detector that reports nothing has no precision in the
        mathematical sense. Reporting `0.0` keeps a whole row of the protocol
        readable and makes the failure loud; reporting `1.0` — the other
        defensible convention — would give a blind detector a perfect score.
        """
        total = self.detected_count
        return self.true_positives / total if total else 0.0

    @property
    def recall(self) -> float:
        """`TP / (TP + FN)`, `0.0` when the annotation is empty."""
        total = self.truth_count
        return self.true_positives / total if total else 0.0

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall, `0.0` when both are zero."""
        precision, recall = self.precision, self.recall
        if precision + recall <= 0.0:
            return 0.0
        return 2.0 * precision * recall / (precision + recall)

    # -- counting error ------------------------------------------------------

    @property
    def count_error(self) -> int:
        """`detected - truth`. Negative means blinks were missed.

        Deliberately reported next to precision and recall: a detector can
        count exactly right and still be wrong about every single blink, and a
        supervisor reading only the counter would never see it.
        """
        return self.detected_count - self.truth_count

    @property
    def count_error_percent(self) -> float | None:
        """The counting error relative to the annotation, or `None` for an
        empty annotation — where a percentage would be a division by zero
        dressed up as a measurement."""
        if not self.truth_count:
            return None
        return 100.0 * self.count_error / self.truth_count

    # -- timing --------------------------------------------------------------

    @property
    def offsets_ms(self) -> tuple[float, ...]:
        return tuple(match.offset_ms for match in self.matches)

    @property
    def mean_offset_ms(self) -> float | None:
        offsets = self.offsets_ms
        return float(np.mean(offsets)) if offsets else None

    @property
    def std_offset_ms(self) -> float | None:
        offsets = self.offsets_ms
        return float(np.std(offsets)) if offsets else None


def match_blinks(
    truth: Iterable[float],
    detected: Iterable[float],
    tolerance_s: float = DEFAULT_TOLERANCE_S,
) -> MatchResult:
    """Pairs annotated blinks with detected ones, greedily and one to one.

    The algorithm, in the order it runs — it is short, and every line of it is
    a decision somebody could make differently:

    1. sort both lists, so the result cannot depend on the order they arrived
       in;
    2. walk the annotation in time order and, for each mark, look at the
       detections still unpaired and inside the tolerance;
    3. take the nearest of them and consume both;
    4. whatever detection is left over is a **false positive**, whatever mark
       is left over a **false negative**.

    One-to-one is the whole point. Two detections inside one mark's tolerance
    are a true positive and a false positive, never two true positives — a
    detector that fires twice per blink must not be rewarded for it, and that
    double count is the defect this project's hysteresis exists to prevent.
    Symmetrically, two marks inside one detection's tolerance are one true
    positive and one false negative.

    Ties — two unpaired detections exactly equidistant from one mark — go to
    the earlier one. Arbitrary, but fixed, so the result is reproducible.
    """
    marks = sorted(float(value) for value in truth)
    hits = sorted(float(value) for value in detected)
    limit = float(tolerance_s) + _EPSILON_S

    consumed = [False] * len(hits)
    matches: list[Match] = []
    missed: list[float] = []

    for mark in marks:
        best_index, best_gap = -1, math.inf
        for index, hit in enumerate(hits):
            if consumed[index]:
                continue
            gap = abs(hit - mark)
            # Strict `<` keeps the earlier detection on a tie, because `hits`
            # is sorted and the first of two equidistant ones is seen first.
            if gap <= limit and gap < best_gap:
                best_index, best_gap = index, gap
        if best_index < 0:
            missed.append(mark)
            continue
        consumed[best_index] = True
        matches.append(Match(truth=mark, detected=hits[best_index]))

    extra = tuple(hit for index, hit in enumerate(hits) if not consumed[index])
    return MatchResult(
        matches=tuple(matches),
        false_positives=extra,
        false_negatives=tuple(missed),
        tolerance_s=float(tolerance_s),
    )


# ---------------------------------------------------------------------------
# evaluating one clip
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClipEvaluation:
    """One recording, run through the pipeline and compared with its annotation.

    Everything the protocol's table needs is a field or a property here, so
    that `tools/run_matrix.py`, `scripts/step8_eval.py` and the documentation
    quote one object instead of three re-derivations of it.
    """

    clip: Path
    condition: str
    frames: int
    face_frames: int
    duration_s: float
    evaluated_s: float
    measured_from: float
    fps: float
    ear_open_std: float | None
    perclos_percent: float | None
    perclos_window_s: float
    perclos_validity: float
    long_closures: int
    detections: tuple[float, ...]
    thresholds: Thresholds
    calibrated: bool
    truth: GroundTruth | None = None
    match: MatchResult | None = None
    tolerance_s: float = DEFAULT_TOLERANCE_S

    @property
    def detection_rate(self) -> float:
        """Share of frames that contained a face, 0.0 … 1.0."""
        return self.face_frames / self.frames if self.frames else 0.0

    @property
    def detected_count(self) -> int:
        return len(self.detections)

    @property
    def blinks_per_minute(self) -> float | None:
        if self.evaluated_s <= 0.0:
            return None
        return 60.0 * self.detected_count / self.evaluated_s

    @property
    def has_truth(self) -> bool:
        return self.match is not None


def evaluate_clip(
    clip: Path | str,
    settings: Settings | None = None,
    *,
    tolerance_s: float = DEFAULT_TOLERANCE_S,
    calibrate: bool = True,
    truth: GroundTruth | None = None,
    detector: FaceLandmarkDetector | None = None,
    on_frame: Callable[[int], None] | None = None,
    evaluated_from: float | None = None,
) -> ClipEvaluation:
    """Runs the complete pipeline over `clip` and scores it.

    `evaluated_from` overrides where scoring starts — by default the moment
    the run stopped calibrating. `compare_thresholds()` uses it to score a run
    without calibration over the same span as one with it.

    The run is the one the prototype actually performs: the same
    `BlinkPipeline`, the same calibration, and `camera.frame_clock()` for the
    timestamps — a file is measured in **media time**, because this machine
    decodes it about three times faster than it was recorded and wall time
    would shrink every blink below `min_closed_ms`. Sharing that one function
    with the scripts and the worker is what makes an evaluation a statement
    about the prototype rather than about a second implementation of it.

    `on_frame` is called with the running frame count so a command-line caller
    can show progress; this module prints nothing itself.
    """
    config = settings if settings is not None else Settings()
    path = Path(clip)
    annotation = truth if truth is not None else load_truth(path)

    frames = 0
    face_frames = 0
    open_ear: list[float] = []
    detections: list[float] = []
    long_closures = 0
    first_ts: float | None = None
    last_ts = 0.0
    measured_from: float | None = None
    perclos_percent: float | None = None
    perclos_validity = 0.0
    perclos_window = config.perclos.window_s

    pipeline = BlinkPipeline(config, detector=detector)
    if calibrate:
        pipeline.start_calibration()

    with VideoFileSource.open(path) as source, pipeline:
        clock = frame_clock(source)
        while (raw := source.read()) is not None:
            metrics = pipeline.process(stamp(raw, clock))
            frames += 1
            if on_frame is not None:
                on_frame(frames)

            if first_ts is None:
                first_ts = metrics.timestamp
            last_ts = metrics.timestamp
            if metrics.face_detected:
                face_frames += 1
            if not metrics.calibrating and measured_from is None:
                measured_from = metrics.timestamp

            event = metrics.blink_event
            if event is not None:
                if event.is_blink:
                    detections.append(0.5 * (event.start + event.end))
                else:
                    long_closures += 1

            if (metrics.frame_valid and metrics.ear_mean is not None
                    and metrics.eye_state is EyeState.OPEN
                    and not metrics.calibrating):
                open_ear.append(metrics.ear_mean)

            perclos_percent = metrics.perclos.percent
            perclos_validity = metrics.perclos.validity
            perclos_window = metrics.perclos.window_s

    start = first_ts if first_ts is not None else 0.0
    duration = max(0.0, last_ts - start)
    counted_from = measured_from if measured_from is not None else start
    if evaluated_from is not None:
        counted_from = float(evaluated_from)
    evaluated = max(0.0, last_ts - counted_from)

    match: MatchResult | None = None
    if annotation is not None and "Unscorable:" not in annotation.annotator_note:
        # Both lists are cut to the interval the detector was actually
        # counting in. See the module docstring: judging a blind calibration
        # window would invent a false negative per blink in it.
        match = match_blinks(
            annotation.within(counted_from),
            [value for value in detections if value >= counted_from],
            tolerance_s)

    return ClipEvaluation(
        clip=path,
        condition=condition_of(path),
        frames=frames,
        face_frames=face_frames,
        duration_s=duration,
        evaluated_s=evaluated,
        measured_from=counted_from,
        fps=(frames - 1) / duration if duration > 0.0 and frames > 1 else 0.0,
        ear_open_std=float(np.std(open_ear)) if len(open_ear) > 1 else None,
        perclos_percent=perclos_percent,
        perclos_window_s=perclos_window,
        perclos_validity=perclos_validity,
        long_closures=long_closures,
        detections=tuple(detections),
        thresholds=pipeline.thresholds,
        calibrated=pipeline.thresholds.calibrated,
        truth=annotation,
        match=match,
        tolerance_s=float(tolerance_s),
    )


def condition_of(clip: Path | str) -> str:
    """The row label of `clip` in the protocol — its stem, minus the prefix.

    See `CONDITION_PREFIX`: the baseline recording is called
    `reference_normal.mp4` because it existed before the matrix did.
    """
    stem = Path(clip).stem
    if stem.startswith(CONDITION_PREFIX):
        return stem[len(CONDITION_PREFIX):]
    return stem


def find_clips(
    directory: Path | str, annotated_only: bool = True
) -> list[Path]:
    """Video files in `directory`, sorted, optionally only annotated ones.

    Sorted by condition rather than by file name so that the protocol table
    comes out in the same order every run — a table whose rows move between
    two runs cannot be diffed, and diffing two runs is how a regression in this
    project becomes visible.
    """
    root = Path(directory)
    if not root.is_dir():
        return []
    clips = [
        path for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
        and (not annotated_only or truth_path(path).exists())
    ]
    return sorted(clips, key=lambda path: (condition_of(path), path.name))


# ---------------------------------------------------------------------------
# the protocol table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MatrixColumn:
    """One column of the protocol table: header key, value, precision.

    Same shape and same reason as `recorder.Column` — pairing the header with
    the extractor is what stops a table from silently putting every value one
    column to the left after somebody inserts a field.
    """

    key: str
    extract: Callable[[ClipEvaluation], object]
    decimals: int = 2


def _percent(value: float | None) -> float | None:
    return None if value is None else 100.0 * value


def _match_of(evaluation: ClipEvaluation) -> MatchResult | None:
    return evaluation.match


def _from_match(
    pick: Callable[[MatchResult], object]
) -> Callable[[ClipEvaluation], object]:
    """Lifts a `MatchResult` accessor to a `ClipEvaluation` one.

    An unannotated clip has no match, and every one of those cells has to come
    out **empty** rather than as a zero — a `0` in the `F1` column of a row
    nobody annotated is the single most misleading thing this table could
    contain.
    """
    def extract(evaluation: ClipEvaluation) -> object:
        match = _match_of(evaluation)
        return None if match is None else pick(match)
    return extract


MATRIX_COLUMNS: Final[tuple[MatrixColumn, ...]] = (
    MatrixColumn("eval.condition", lambda e: e.condition),
    MatrixColumn("eval.clip", lambda e: e.clip.name),
    MatrixColumn("eval.duration", lambda e: e.evaluated_s, decimals=1),
    MatrixColumn("eval.fps", lambda e: e.fps, decimals=1),
    MatrixColumn("eval.detection_rate",
                 lambda e: _percent(e.detection_rate), decimals=1),
    MatrixColumn("eval.truth_blinks",
                 _from_match(lambda m: m.truth_count)),
    MatrixColumn("eval.detected_blinks", lambda e: e.detected_count),
    MatrixColumn("eval.true_positives",
                 _from_match(lambda m: m.true_positives)),
    MatrixColumn("eval.false_positives",
                 _from_match(lambda m: len(m.false_positives))),
    MatrixColumn("eval.false_negatives",
                 _from_match(lambda m: len(m.false_negatives))),
    MatrixColumn("eval.precision", _from_match(lambda m: m.precision), decimals=3),
    MatrixColumn("eval.recall", _from_match(lambda m: m.recall), decimals=3),
    MatrixColumn("eval.f1", _from_match(lambda m: m.f1), decimals=3),
    MatrixColumn("eval.count_error", _from_match(lambda m: m.count_error)),
    MatrixColumn("eval.count_error_percent",
                 _from_match(lambda m: m.count_error_percent), decimals=1),
    MatrixColumn("eval.offset_mean",
                 _from_match(lambda m: m.mean_offset_ms), decimals=0),
    MatrixColumn("eval.offset_std",
                 _from_match(lambda m: m.std_offset_ms), decimals=0),
    MatrixColumn("eval.ear_stability", lambda e: e.ear_open_std, decimals=4),
    MatrixColumn("eval.perclos", lambda e: e.perclos_percent, decimals=1),
    MatrixColumn("eval.validity",
                 lambda e: _percent(e.perclos_validity), decimals=1),
    MatrixColumn("eval.long_closures", lambda e: e.long_closures),
)
"""Every column of the committed results table, in order.

Order is part of the specification for the same reason it is in `recorder.py`:
the file is read by a human next to the document that quotes it."""

SUMMARY_KEYS: Final[tuple[str, ...]] = (
    "eval.condition", "eval.fps", "eval.detection_rate", "eval.truth_blinks",
    "eval.detected_blinks", "eval.true_positives", "eval.false_positives",
    "eval.false_negatives", "eval.precision", "eval.recall", "eval.f1",
    "eval.perclos",
)
"""The subset that goes into the Markdown table printed for the protocol.

The CSV carries everything; a table meant to be read in a document carries
what a reader can hold in their head at once."""


def matrix_cells(
    evaluation: ClipEvaluation,
    t: Translator,
    dialect: CsvDialect = EXCEL_DE,
    columns: Sequence[MatrixColumn] = MATRIX_COLUMNS,
) -> list[str]:
    """One row, already formatted for `dialect`.

    Formatting goes through `recorder.format_cell()` rather than a second
    implementation of it, so this table and the session export agree about
    what an empty measurement and a decimal comma look like.
    """
    return [
        format_cell(column.extract(evaluation), column.decimals, dialect, t)
        for column in columns
    ]


def matrix_header(
    t: Translator, columns: Sequence[MatrixColumn] = MATRIX_COLUMNS
) -> list[str]:
    return [t(column.key) for column in columns]


def write_matrix_csv(
    path: Path | str,
    evaluations: Sequence[ClipEvaluation],
    t: Translator,
    dialect: CsvDialect = EXCEL_DE,
    columns: Sequence[MatrixColumn] = MATRIX_COLUMNS,
) -> Path:
    """Writes the protocol table and returns the path it wrote.

    The project's CSV conventions apply unchanged — separator, decimal mark,
    BOM and line terminator all come from `dialect`, so the file opens in a
    German Excel by double-click like every other export here.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = [matrix_header(t, columns)]
    rows.extend(matrix_cells(evaluation, t, dialect, columns)
                for evaluation in evaluations)
    write_table(target, rows, dialect)
    return target


def markdown_table(
    evaluations: Sequence[ClipEvaluation],
    t: Translator,
    keys: Sequence[str] = SUMMARY_KEYS,
    dialect: CsvDialect = EXCEL_DE,
) -> str:
    """The same numbers as a Markdown table, ready to paste into a report.

    Printed rather than written to a file: the protocol is prose with a table
    in it, and a table that has to be pasted once is better than a document
    that includes a file nobody can see while reading the paragraph above it.
    """
    columns = [column for column in MATRIX_COLUMNS if column.key in set(keys)]
    header = matrix_header(t, columns)
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    for evaluation in evaluations:
        cells = matrix_cells(evaluation, t, dialect, columns)
        lines.append("| " + " | ".join(cell if cell else "—"
                                       for cell in cells) + " |")
    return "\n".join(lines)


@dataclass(frozen=True)
class MatrixSummary:
    """What the whole matrix says, for the one line a runner prints at the end."""

    evaluations: tuple[ClipEvaluation, ...] = field(default_factory=tuple)

    @property
    def scored(self) -> tuple[ClipEvaluation, ...]:
        """Only the rows that have an annotation to be scored against."""
        return tuple(item for item in self.evaluations if item.has_truth)

    @property
    def mean_f1(self) -> float | None:
        scored = self.scored
        if not scored:
            return None
        return float(np.mean([item.match.f1 for item in scored  # type: ignore[union-attr]
                              if item.match is not None]))

    @property
    def worst(self) -> ClipEvaluation | None:
        """The row a reader should look at first, or `None` if nothing scored."""
        scored = self.scored
        if not scored:
            return None
        return min(scored, key=lambda item: item.match.f1)  # type: ignore[union-attr]


def run_matrix(
    directory: Path | str,
    settings: Settings | None = None,
    *,
    tolerance_s: float = DEFAULT_TOLERANCE_S,
    calibrate: bool = True,
    on_clip: Callable[[Path], None] | None = None,
    on_result: Callable[[ClipEvaluation], None] | None = None,
    on_frame: Callable[[int], None] | None = None,
) -> MatrixSummary:
    """Evaluates every annotated clip in `directory`, in condition order.

    The three callbacks are the whole reason a command-line runner does not
    need a loop of its own: `on_clip` fires before a clip is decoded,
    `on_frame` during, `on_result` after. Reporting progress is the only thing
    the runners were ever going to differ in, and a second loop is how two
    entry points of one Aufgabe start producing two different tables.
    """
    results: list[ClipEvaluation] = []
    for clip in find_clips(directory):
        if on_clip is not None:
            on_clip(clip)
        evaluation = evaluate_clip(
            clip, settings, tolerance_s=tolerance_s, calibrate=calibrate,
            on_frame=on_frame)
        results.append(evaluation)
        if on_result is not None:
            on_result(evaluation)
    return MatrixSummary(tuple(results))


def now_iso() -> str:
    """Local time to the second — what an annotation records as `annotated_at`."""
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# fixed against personal thresholds (Aufgabe 9)
# ---------------------------------------------------------------------------

MODE_FIXED: Final[str] = "fixed"
MODE_PERSONAL: Final[str] = "personal"
MODE_KEYS: Final[dict[str, str]] = {
    MODE_FIXED: "compare.mode_fixed",
    MODE_PERSONAL: "compare.mode_personal",
}


@dataclass(frozen=True)
class ComparisonRow:
    """One clip under one threshold mode, scored.

    `persons` is the number of distinct persons in the whole comparison the
    row belongs to — carried on every row so no reader of the table can miss
    that "different persons" needs more than one.
    """

    clip: str
    condition: str
    person: str
    mode: str
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    evaluated_s: float
    persons: int = 1


DetectorFactory = Callable[[Path], "FaceLandmarkDetector | None"]
"""Builds the detector for one run of one clip. Each run needs its own: the
pipeline closes its detector when the run ends. `None` lets the pipeline build
the real one; the tests hand in a scripted stand-in."""


def _row(
    evaluation: ClipEvaluation, mode: str, person: str
) -> ComparisonRow:
    match = evaluation.match
    assert match is not None  # compare_thresholds() only runs annotated clips
    return ComparisonRow(
        clip=evaluation.clip.name,
        condition=evaluation.condition,
        person=person,
        mode=mode,
        true_positives=match.true_positives,
        false_positives=len(match.false_positives),
        false_negatives=len(match.false_negatives),
        precision=match.precision,
        recall=match.recall,
        f1=match.f1,
        evaluated_s=evaluation.evaluated_s,
    )


def compare_thresholds(
    clips: Sequence[Path | str],
    settings: Settings | None = None,
    *,
    tolerance_s: float = DEFAULT_TOLERANCE_S,
    truths: Mapping[str, GroundTruth] | None = None,
    detector_factory: DetectorFactory | None = None,
    on_run: Callable[[Path, str], None] | None = None,
) -> list[ComparisonRow]:
    """Every annotated clip twice — fixed, then personal — scored alike.

    * **fixed**: `Thresholds.fallback()` for the whole clip, no calibration,
      no baseline tracking;
    * **personal**: the guided calibration on the clip's first seconds, then
      the calibrated thresholds with tracking on — the prototype as shipped.

    Both are scored over the span after the personal run's calibration, see
    the module docstring. `truths` maps a clip's file name to its annotation
    and falls back to the truth file next to the clip; a clip with neither is
    skipped, because there is nothing to compare against.
    """
    config = settings if settings is not None else Settings()
    fixed_config = replace(
        config, signal=replace(config.signal, track_baseline=False))
    given = dict(truths or {})
    rows: list[ComparisonRow] = []
    for item in clips:
        path = Path(item)
        truth = given.get(path.name) or load_truth(path)
        if truth is None or "Unscorable:" in truth.annotator_note:
            continue

        def detector() -> FaceLandmarkDetector | None:
            return None if detector_factory is None else detector_factory(path)

        if on_run is not None:
            on_run(path, MODE_PERSONAL)
        personal = evaluate_clip(
            path, config, tolerance_s=tolerance_s, calibrate=True,
            truth=truth, detector=detector())
        if on_run is not None:
            on_run(path, MODE_FIXED)
        fixed = evaluate_clip(
            path, fixed_config, tolerance_s=tolerance_s, calibrate=False,
            truth=truth, detector=detector(),
            evaluated_from=personal.measured_from)
        rows.append(_row(fixed, MODE_FIXED, truth.person))
        rows.append(_row(personal, MODE_PERSONAL, truth.person))

    persons = len({row.person for row in rows})
    return [replace(row, persons=persons) for row in rows]


def person_count(rows: Sequence[ComparisonRow]) -> int:
    """Distinct persons in a comparison — the number the README must state."""
    return len({row.person for row in rows})


@dataclass(frozen=True)
class ComparisonColumn:
    """One column of the comparison table — same shape as `MatrixColumn`."""

    key: str
    extract: Callable[[ComparisonRow, Translator], object]
    decimals: int = 3


COMPARISON_COLUMNS: Final[tuple[ComparisonColumn, ...]] = (
    ComparisonColumn("eval.clip", lambda r, t: r.clip),
    ComparisonColumn("eval.condition", lambda r, t: r.condition),
    ComparisonColumn("compare.person", lambda r, t: r.person),
    ComparisonColumn("compare.mode", lambda r, t: t(MODE_KEYS[r.mode])),
    ComparisonColumn("eval.duration", lambda r, t: r.evaluated_s, decimals=1),
    ComparisonColumn("eval.true_positives", lambda r, t: r.true_positives),
    ComparisonColumn("eval.false_positives", lambda r, t: r.false_positives),
    ComparisonColumn("eval.false_negatives", lambda r, t: r.false_negatives),
    ComparisonColumn("eval.precision", lambda r, t: r.precision),
    ComparisonColumn("eval.recall", lambda r, t: r.recall),
    ComparisonColumn("eval.f1", lambda r, t: r.f1),
    ComparisonColumn("compare.persons", lambda r, t: r.persons),
)
"""`data/threshold_comparison.csv`, in order. The score headers are the
protocol table's own keys, so the two tables name one thing one way."""


def comparison_rows(
    rows: Sequence[ComparisonRow], t: Translator, dialect: CsvDialect = EXCEL_DE
) -> list[list[str]]:
    """Header plus one formatted row per comparison row."""
    table = [[t(column.key) for column in COMPARISON_COLUMNS]]
    table.extend(
        [format_cell(column.extract(row, t), column.decimals, dialect, t)
         for column in COMPARISON_COLUMNS]
        for row in rows)
    return table


def write_comparison_csv(
    path: Path | str,
    rows: Sequence[ComparisonRow],
    t: Translator,
    dialect: CsvDialect = EXCEL_DE,
) -> Path:
    """Writes the comparison through `recorder.write_table`, so it opens in a
    German Excel exactly like every other table of this deliverable."""
    return write_table(Path(path), comparison_rows(rows, t, dialect), dialect)


def comparison_markdown(
    rows: Sequence[ComparisonRow], t: Translator, dialect: CsvDialect = EXCEL_DE
) -> str:
    """The same table as Markdown, for the README."""
    table = comparison_rows(rows, t, dialect)
    header, body = table[0], table[1:]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(cell if cell else "—" for cell in cells) + " |"
              for cells in body]
    return "\n".join(lines)


# Whole-system event evaluation (Aufgabe 13). Point truth has no true blink
# end; latency-after-end is deliberately absent for that event type.
EVENT_KEYS = {"blink": "eventeval.blink", "long_closure": "eventeval.long_closure",
              "yawn": "eventeval.yawn", "head_drop": "eventeval.head_drop"}


@dataclass(frozen=True)
class IntervalMatchResult:
    """Pairs contain input indices, so emission times survive duplicate intervals."""

    matches: tuple[tuple[int, int], ...]
    false_positives: tuple[int, ...]
    false_negatives: tuple[int, ...]

    @property
    def true_positives(self) -> int:
        return len(self.matches)


def match_intervals(truth: Sequence[tuple[float, float]],
                    detected: Sequence[tuple[float, float]],
                    tolerance_s: float = Settings().evaluation.interval_tolerance_s) -> IntervalMatchResult:
    """Greedy largest overlap with extended truth; exact tolerance contact matches."""
    if tolerance_s < 0 or not math.isfinite(tolerance_s):
        raise ValueError("tolerance_s")
    marks, hits = _truth_intervals(truth, ""), _truth_intervals(detected, "")
    # Validation must not reorder: returned indices refer to callers' lists.
    del marks, hits
    candidates = []
    for i, (start, end) in enumerate(truth):
        for j, (left, right) in enumerate(detected):
            overlap = min(end + tolerance_s, right) - max(start - tolerance_s, left)
            if overlap >= -_EPSILON_S:
                candidates.append((-max(0.0, overlap), i, j))
    used_truth, used_detected = set(), set()
    pairs = []
    for _, i, j in sorted(candidates):
        if i not in used_truth and j not in used_detected:
            pairs.append((i, j))
            used_truth.add(i)
            used_detected.add(j)
    return IntervalMatchResult(tuple(pairs),
                               tuple(j for j in range(len(detected)) if j not in used_detected),
                               tuple(i for i in range(len(truth)) if i not in used_truth))


@dataclass(frozen=True)
class DetectedInterval:
    start: float
    end: float
    reported: float


@dataclass(frozen=True)
class EventEvaluation:
    sequence: str
    clip: str
    event_type: str
    truth_count: int
    tp: int
    fn: int
    fp: int
    recall: float
    precision: float
    f1: float
    mean_latency_s: float | None
    median_latency_s: float | None
    latency_after_end_s: float | None
    warning_latency_s: float | None
    processing_fps: float
    recording_fps: float
    max_fatigue_index: float | None
    green_s: float
    yellow_s: float
    red_s: float
    unknown_s: float


def evaluate_event_stream(truth: GroundTruth, stream: Iterable["Metrics"],
                          wall_time_s: float, settings: Settings | None = None) -> list[EventEvaluation]:
    """Score one Metrics stream, preserving emission and first-warning timestamps.

    Calibration is excluded as in evaluate_clip. Repeated warnings are one
    warning onset, and level time uses timestamps, including UNKNOWN time.
    """
    from blinkdetect.fatigue import FatigueLevel

    cfg = settings or Settings()
    events: dict[str, list[DetectedInterval]] = {name: [] for name in EVENT_KEYS}
    warnings = []
    levels = {level.value: 0.0 for level in FatigueLevel}
    maximum = None
    previous = None
    warning_active = False
    frames = 0
    counted_from = None
    last_ts = 0.0
    for m in stream:
        frames += 1
        last_ts = m.timestamp
        if previous is not None:
            levels[previous.fatigue.level.value] += max(0.0, m.timestamp - previous.timestamp)
        previous = m
        if m.fatigue.index is not None:
            maximum = max(maximum or 0.0, m.fatigue.index)
        if m.calibrating:
            continue
        if counted_from is None:
            counted_from = m.timestamp
        if m.long_closure_warning and not warning_active:
            warnings.append(m.timestamp)
        warning_active = m.long_closure_warning
        blink = m.blink_event
        if blink is not None:
            name = "blink" if blink.is_blink else "long_closure"
            events[name].append(DetectedInterval(blink.start, blink.end, m.timestamp))
        for name, event in (("yawn", m.yawn_event), ("head_drop", m.head_drop_event)):
            if event is not None:
                events[name].append(DetectedInterval(event.start, event.end, m.timestamp))
    start = counted_from if counted_from is not None else math.inf
    rows = []
    for name in EVENT_KEYS:
        detections = events[name]
        latencies, after_end, warning_delays = [], [], []
        if name == "blink":
            marks = truth.within(start, last_ts)
            points = [(event.start + event.end) / 2.0 for event in detections]
            match = match_blinks(marks, points)
            # Existing matcher is retained verbatim; consume indices once for
            # duplicate equal midpoints rather than looking up a single index.
            unused = list(range(len(points)))
            for pair in match.matches:
                j = next(j for j in unused if points[j] == pair.detected)
                unused.remove(j)
                latencies.append(detections[j].reported - pair.truth)
            tp, fn, fp = match.true_positives, len(match.false_negatives), len(match.false_positives)
        else:
            attribute = {"long_closure": "long_closures", "yawn": "yawns", "head_drop": "head_drops"}[name]
            marks = tuple(pair for pair in getattr(truth, attribute) if pair[0] >= start and pair[0] <= last_ts)
            match = match_intervals(marks, [(e.start, e.end) for e in detections], cfg.evaluation.interval_tolerance_s)
            for i, j in match.matches:
                latencies.append(detections[j].reported - marks[i][0])
                after_end.append(detections[j].reported - marks[i][1])
            if name == "long_closure":
                for i, _ in match.matches:
                    onset = next((w for w in warnings if marks[i][0] <= w <= marks[i][1] + cfg.evaluation.interval_tolerance_s), None)
                    if onset is not None:
                        warning_delays.append(onset - marks[i][0])
            tp, fn, fp = match.true_positives, len(match.false_negatives), len(match.false_positives)
        recall = tp / (tp + fn) if tp + fn else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2.0 * recall * precision / (recall + precision) if recall + precision else 0.0
        rows.append(EventEvaluation(
            truth.sequence, truth.clip, name, len(marks), tp, fn, fp, recall, precision, f1,
            statistics.mean(latencies) if latencies else None,
            statistics.median(latencies) if latencies else None,
            statistics.mean(after_end) if after_end else None,
            statistics.mean(warning_delays) if warning_delays else None,
            frames / wall_time_s if wall_time_s > 0 else 0.0, truth.fps, maximum,
            levels["green"], levels["yellow"], levels["red"], levels["unknown"]))
    return rows


def run_event_evaluation(clips: Iterable[Path | str], settings: Settings | None = None) -> list[EventEvaluation]:
    """Decode as fast as possible; processing FPS includes decoding/inference/scoring."""
    cfg = settings or Settings()
    rows = []
    for clip in clips:
        truth = read_truth(truth_path(clip))
        stream = []
        with VideoFileSource.open(Path(clip)) as source, BlinkPipeline(cfg) as pipeline:
            if truth.clip != Path(clip).name or (truth.frame_count and truth.frame_count != source.frame_count):
                raise TruthError("eval.truth_invalid", path=str(truth_path(clip)), error="clip metadata")
            truth = replace(truth, fps=source.container_fps)
            pipeline.start_calibration()
            clock = frame_clock(source)
            started = time.perf_counter()
            while (raw := source.read()) is not None:
                stream.append(pipeline.process(stamp(raw, clock)))
            wall_time = time.perf_counter() - started
        rows.extend(evaluate_event_stream(truth, stream, wall_time, cfg))
    return rows


EVENT_COLUMNS = (
    ("sequence", "eventeval.sequence"), ("clip", "eventeval.clip"),
    ("event_type", "eventeval.event_type"), ("truth_count", "eventeval.truth_count"),
    ("tp", "eventeval.tp"), ("fn", "eventeval.fn"), ("fp", "eventeval.fp"),
    ("recall", "eventeval.recall"), ("precision", "eventeval.precision"), ("f1", "eventeval.f1"),
    ("mean_latency_s", "eventeval.mean_latency_s"), ("median_latency_s", "eventeval.median_latency_s"),
    ("latency_after_end_s", "eventeval.latency_after_end_s"), ("warning_latency_s", "eventeval.warning_latency_s"),
    ("processing_fps", "eventeval.processing_fps"), ("recording_fps", "eventeval.recording_fps"),
    ("max_fatigue_index", "eventeval.max_fatigue_index"), ("green_s", "eventeval.green_s"),
    ("yellow_s", "eventeval.yellow_s"), ("red_s", "eventeval.red_s"), ("unknown_s", "eventeval.unknown_s"),
)


def event_table(rows: Sequence[EventEvaluation], t: Translator,
                dialect: CsvDialect = EXCEL_DE) -> list[list[str]]:
    table = [[t(key) for _, key in EVENT_COLUMNS]]
    for row in rows:
        table.append([t(EVENT_KEYS[row.event_type]) if name == "event_type" else
                      format_cell(getattr(row, name), 3, dialect, t) for name, _ in EVENT_COLUMNS])
    return table


def write_evaluation_csv(rows: Sequence[EventEvaluation], path: Path | str,
                         t: Translator | None = None, dialect: CsvDialect = EXCEL_DE) -> Path:
    return write_table(path, event_table(rows, t or Translator(), dialect), dialect)


def markdown_summary(rows: Sequence[EventEvaluation], t: Translator | None = None,
                     dialect: CsvDialect = EXCEL_DE) -> str:
    table = event_table(rows, t or Translator(), dialect)
    return "\n".join(["| " + " | ".join(table[0]) + " |",
                      "|" + "|".join("---" for _ in table[0]) + "|"] +
                     ["| " + " | ".join(cell or "—" for cell in row) + " |" for row in table[1:]])


def render_summary_png(rows: Sequence[EventEvaluation], path: Path | str,
                       t: Translator | None = None) -> Path:
    """Grouped recall/precision by sequence and event type, rendered with Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    translator = t or Translator()
    groups: dict[tuple[str, str], list[EventEvaluation]] = {}
    for row in rows:
        groups.setdefault((row.sequence, row.event_type), []).append(row)
    width, height = 1000, max(220, 140 + len(groups) * 60)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    draw.text((20, 10), translator("eventeval.title"), fill="black", font=font)
    recall_color, precision_color = "#2775b6", "#df8226"
    draw.text((320, 42), translator("eventeval.recall"), fill=recall_color, font=font)
    draw.text((600, 42), translator("eventeval.precision"), fill=precision_color, font=font)
    for x in range(0, 101, 20):
        pixel = 320 + x * 6
        draw.line((pixel, 75, pixel, height - 20), fill="#dddddd")
        draw.text((pixel, 62), f"{x} %", fill="black", font=font)
    for i, ((sequence, name), items) in enumerate(sorted(groups.items())):
        tp, fn, fp = sum(r.tp for r in items), sum(r.fn for r in items), sum(r.fp for r in items)
        recall = tp / (tp + fn) if tp + fn else 0
        precision = tp / (tp + fp) if tp + fp else 0
        y = 95 + i * 60
        draw.text((20, y), sequence + " / " + translator(EVENT_KEYS[name]), fill="black", font=font)
        for offset, rate, color in ((0, recall, recall_color), (22, precision, precision_color)):
            right = 320 + 600 * rate
            draw.rectangle((320, y + offset, right, y + offset + 16), fill=color)
            draw.text((right + 5, y + offset), f"{rate * 100:.1f} %", fill="black", font=font)
    if not groups:
        draw.text((20, 110), translator("eventeval.empty"), fill="black", font=font)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target)
    return target


# PLAN-12's reporting bounds, not detector thresholds.
ROBUST_F1: Final[float] = 0.90
UNRELIABLE_F1: Final[float] = 0.75
OPEN_SPREAD_SHARE: Final[float] = 0.25
BLINK_OPEN_EXCLUSION_S: Final[float] = 0.25
"""Exclude the neighbourhood of point blink truth when measuring open spread.

Truth v1/v2 has no blink boundaries; +/-250 ms covers the maximum 500 ms
blink. Long-closure intervals are excluded exactly. This avoids selecting
open samples by the detector's own classification and hiding its mistakes.
"""

FATIGUE_CONDITIONS: Final[tuple[str, ...]] = (
    "slow_blink", "closures", "yawning", "seq_C_long_closures",
    "seq_D_yawns", "seq_E_combined")
"""Scripted fatigue cues; other planned conditions are alert controls."""

PLANNED_CONDITIONS: Final[tuple[str, ...]] = (
    "normal", "dim", "dark", "sidelight", "headmove", "headmove_strong",
    "distance_40", "distance_100", "distance_150", "glasses_on", "glasses_off",
    "slow_blink", "occlusion", "two_people", "gaze_lr", "gaze_ud", "gaze_down",
    "talking", "laughing", "yawning", "closures", "seq_A_alert",
    "seq_B_frequent_blinks", "seq_C_long_closures", "seq_D_yawns", "seq_E_combined",
    "person2_normal", "person3_normal")


@dataclass(frozen=True)
class RobustnessEvaluation:
    clip: str
    condition: str
    detection_rate: float
    bridged_share: float
    separation: float | None
    open_std: float | None
    eye_state_works: bool
    max_mar: float | None
    yawn_mar: float
    min_open_ear: float | None
    pitch_min: float | None
    pitch_max: float | None
    yaw_min: float | None
    yaw_max: float | None
    pose_invalid_share: float
    events: tuple[EventEvaluation, ...]
    note: str
    score_available: bool = True
    false_alarm_red: bool = False

    @property
    def verdict_key(self) -> str:
        blink, *other = self.events
        if not self.score_available:
            return "robust.unreliable"
        false_alarm = any(row.fp for row in other)
        if blink.f1 < UNRELIABLE_F1 or self.false_alarm_red:
            return "robust.unreliable"
        if blink.f1 >= ROBUST_F1 and not false_alarm and self.eye_state_works:
            return "robust.reliable"
        return "robust.limited"


def run_robustness(clips: Iterable[Path | str], settings: Settings | None = None,
                   on_clip: Callable[[Path], None] | None = None) -> list[RobustnessEvaluation]:
    """One pipeline pass per annotated clip, with truth-selected open samples.

    Signal extrema cover the post-eye-calibration span; detection, bridging
    and pose-invalid shares cover every decoded frame of the clip.
    MAR omits the guided mouth phases. Level times include calibration and
    warm-up, exactly as the whole-system evaluation does. Old truth remains
    valid; unmarked interval events are false positives against that reference.
    """
    from blinkdetect.thresholds import ThresholdName

    cfg = settings or Settings()
    rows = []
    for item in clips:
        path = Path(item)
        truth = read_truth(truth_path(path))
        if on_clip is not None:
            on_clip(path)
        stream = []
        with VideoFileSource.open(path) as source, BlinkPipeline(cfg) as pipeline:
            if truth.clip != path.name or (truth.frame_count and truth.frame_count != source.frame_count):
                raise TruthError("eval.truth_invalid", path=str(truth_path(path)), error="clip metadata")
            truth = replace(truth, fps=source.container_fps)
            pipeline.start_calibration()
            clock = frame_clock(source)
            started = time.perf_counter()
            while (raw := source.read()) is not None:
                stream.append(pipeline.process(stamp(raw, clock)))
            wall_time = time.perf_counter() - started
        events = tuple(evaluate_event_stream(truth, stream, wall_time, cfg))
        measured = [m for m in stream if not m.calibrating]
        # RED on an alert control is false; on scripted fatigue takes, only
        # an unmatched closure with an observed warning proves a false RED
        # override. An unrelated FP and a true RED episode are not causal.
        false_red = condition_of(path) not in FATIGUE_CONDITIONS and events[0].red_s > 0
        closures = [m.blink_event for m in measured
                    if m.blink_event is not None and not m.blink_event.is_blink]
        start = measured[0].timestamp if measured else math.inf
        closure_match = match_intervals(
            [pair for pair in truth.long_closures if pair[0] >= start],
            [(event.start, event.end) for event in closures], cfg.evaluation.interval_tolerance_s)
        false_red = false_red or any(
            m.long_closure_warning and closures[i].start <= m.timestamp <= closures[i].end
            for i in closure_match.false_positives for m in measured)
        open_ears = [m.ear_mean for m in measured
                     if m.face_detected and m.ear_mean is not None
                     and not any(abs(m.timestamp - point) <= BLINK_OPEN_EXCLUSION_S for point in truth.blinks)
                     and not any(a <= m.timestamp <= b for a, b in truth.long_closures)]
        poses = [m.pose for m in measured if m.face_detected and m.pose is not None]
        mars = [m.mar for m in measured if m.mar is not None and m.calibration_phase is None]
        separation = (pipeline.thresholds.ear_open - pipeline.thresholds.ear_closed
                      if pipeline.thresholds.calibrated else None)
        spread = float(np.std(open_ears)) if len(open_ears) > 1 else None
        count = len(stream)
        rows.append(RobustnessEvaluation(
            path.name, condition_of(path),
            sum(m.face_detected for m in stream) / count if count else 0.0,
            sum(m.bridged for m in stream) / count if count else 0.0,
            separation, spread,
            separation is not None and separation >= cfg.signal.min_separation
            and spread is not None and spread < OPEN_SPREAD_SHARE * separation,
            max(mars) if mars else None, pipeline.threshold_set.value(ThresholdName.YAWN_MAR),
            min(open_ears) if open_ears else None,
            min((p.pitch for p in poses), default=None), max((p.pitch for p in poses), default=None),
            min((p.yaw for p in poses), default=None), max((p.yaw for p in poses), default=None),
            sum(not m.pose_valid for m in stream if m.face_detected) / count if count else 0.0,
            events, truth.annotator_note.split("Finding: ")[-1] if "Finding: " in truth.annotator_note else truth.annotator_note,
            "Unscorable:" not in truth.annotator_note, false_red))
    return rows


def robustness_table(rows: Sequence[RobustnessEvaluation], t: Translator,
                     dialect: CsvDialect = EXCEL_DE) -> list[list[str]]:
    """One row per clip; all four event types and conspicuous values retained."""
    columns = (("clip", "eval.clip"), ("condition", "eval.condition"),
               ("detection_rate", "robust.detection_rate"), ("bridged_share", "robust.bridged_share"),
               ("separation", "robust.separation"), ("open_std", "eval.ear_stability"),
               ("eye_state_works", "robust.eye_state_works"), ("max_mar", "robust.max_mar"),
               ("yawn_mar", "threshold.yawn_mar"), ("min_open_ear", "robust.min_open_ear"),
               ("pitch_min", "robust.pitch_min"), ("pitch_max", "robust.pitch_max"),
               ("yaw_min", "robust.yaw_min"), ("yaw_max", "robust.yaw_max"),
               ("pose_invalid_share", "robust.pose_invalid_share"))
    scores = (("tp", "eventeval.tp"), ("fp", "eventeval.fp"), ("fn", "eventeval.fn"),
              ("recall", "eval.recall"), ("precision", "eval.precision"), ("f1", "eval.f1"))
    levels = (("max_fatigue_index", "eventeval.max_fatigue_index"), ("green_s", "eventeval.green_s"),
              ("yellow_s", "eventeval.yellow_s"), ("red_s", "eventeval.red_s"), ("unknown_s", "eventeval.unknown_s"))
    table = [[t(key) for _, key in columns] +
             [t(EVENT_KEYS[name]) + " / " + t(key) for name in EVENT_KEYS for _, key in scores] +
             [t(key) for _, key in levels] + [t("robust.verdict"), t("robust.note")]]
    for row in rows:
        values = [getattr(row, name) for name, _ in columns]
        # Shares are percentages in the file; ranges remain degrees.
        for i in (2, 3, 14):
            values[i] *= 100
        values += [getattr(event, name) if row.score_available else None for event in row.events for name, _ in scores]
        values += [getattr(row.events[0], name) for name, _ in levels]
        table.append([format_cell(value, 3, dialect, t) for value in values] + [t(row.verdict_key), row.note])
    return table


def write_robustness_csv(path: Path | str, rows: Sequence[RobustnessEvaluation],
                         t: Translator, dialect: CsvDialect = EXCEL_DE) -> Path:
    return write_table(path, robustness_table(rows, t, dialect), dialect)
