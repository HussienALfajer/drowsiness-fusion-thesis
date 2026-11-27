"""Writing the measurement to a file German Excel opens correctly, first try.

That sentence is the whole Aufgabe, and it hides all of the difficulty. Excel
in a German locale expects `;` between fields and `,` inside a number, and it
guesses a legacy code page unless the file begins with a UTF-8 BOM. Get any one
of the three wrong and the supervisor sees a single mangled column full of
`Ã¼` — which is the first thing anybody notices and the last thing anybody
forgives.

    with MetricsRecorder(Path("data/session.csv"), Translator("de")) as csvfile:
        for frame in source:
            csvfile.write(pipeline.process(frame))

Four decisions carry the module.

**Streaming, never buffered.** The file is opened and the header written in the
constructor, and rows are flushed every `FLUSH_EVERY_ROWS`. A ten-minute
session at 30 FPS is 18 000 rows; holding those in memory to lose all of them
when the camera is unplugged is the wrong trade in a prototype whose entire
purpose is to record what happened.

**The dialect is data, not branching.** `CsvDialect` carries the separator, the
decimal mark and the encoding together, because those three are one decision:
`;` with `.` is as broken as `,` with `,`. Floats are formatted explicitly and
the decimal mark is substituted afterwards — never through `locale`, which is
process-global, differs between the developer's machine and the supervisor's,
and would make the same code produce two different files.

**Sampling counts frames, not rows.** `sample_every_n` selects on
`Metrics.frame_index`, so a thinned export still shows where the gaps are, and
a frame carrying a `BlinkEvent` is written **regardless** of the sampling. A
CSV whose last row says 41 blinks while the file contains 40 completed closures
is not a smaller export, it is a wrong one.

**Metadata never goes in the CSV.** Comment rows, a title line or a trailing
summary all break Excel's column detection, which is why everything about the
session — calibration, settings, resolution, frame rate, totals — is written
next to it as `<name>_meta.json`. A CSV that a machine can read and a JSON file
a machine can read beat one file that neither can.

## The clock

`Metrics.timestamp` is deliberately monotonic: `perf_counter()` for a camera,
media time for a file (`camera.frame_clock()`). Neither is a date, so the two
timestamp columns are derived here by `WallClock`, which anchors the wall
clock read at construction to the first frame that is written and advances it
with the measurement's own clock. Anchoring rather than adding a fixed
`time.time() - perf_counter()` offset is what makes the column meaningful for a
recorded clip as well, whose timestamps start at zero.
"""
from __future__ import annotations

import csv
import json
import shutil
import time
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Final, Sequence, TextIO

from blinkdetect import __version__
from blinkdetect.calibration import PersonalCalibration, Thresholds
from blinkdetect.config import Settings
from blinkdetect.head_posture import HeadPosture
from blinkdetect.i18n import Translator
from blinkdetect.pipeline import Metrics
from blinkdetect.thresholds import ThresholdSet

# ---------------------------------------------------------------------------
# dialects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CsvDialect:
    """Separator, decimal mark and encoding — one decision, one object.

    They travel together because they are not independent: a file with `;`
    between the fields and `.` inside the numbers is just as unreadable in a
    German Excel as one with `,` for both. Keeping them in a dataclass makes
    "which dialect was this written in" a value the sidecar can record rather
    than three flags a caller has to keep in step.
    """

    name: str
    delimiter: str
    decimal: str
    encoding: str


EXCEL_DE: Final[CsvDialect] = CsvDialect("excel_de", ";", ",", "utf-8-sig")
"""What a German Excel opens without an import wizard.

`utf-8-sig` writes the byte-order mark `EF BB BF`. Excel does not sniff UTF-8;
without those three bytes it falls back to the system code page and every
umlaut in the header becomes two characters of noise."""

STANDARD: Final[CsvDialect] = CsvDialect("standard", ",", ".", "utf-8")
"""RFC 4180 with a decimal point — what pandas, R and every English-locale
tool expect, and what the evaluation scripts of Aufgabe 8 read."""

DIALECTS: Final[dict[str, CsvDialect]] = {
    d.name: d for d in (EXCEL_DE, STANDARD)}


def dialect_for(name: str | None) -> CsvDialect:
    """The dialect called `name`, falling back to Excel-DE.

    Falling back rather than raising: this reads `config/settings.json`, and a
    typo there must not stop a measurement — it produces a German-Excel file,
    which is the default the project ships with anyway.
    """
    if name is None:
        return EXCEL_DE
    return DIALECTS.get(str(name), EXCEL_DE)


LINE_TERMINATOR: Final[str] = "\r\n"
"""Stated explicitly, and paired with `newline=""` on every `open()`.

Those two are the classic Windows CSV defect: the `csv` module writes `\\r\\n`
itself, and a file opened in text mode then translates the `\\n` again into
`\\r\\n`, giving `\\r\\r\\n` — which Excel renders as a blank line between every
two rows. `tests/test_recorder.py` reads the bytes back and asserts it is
absent."""

FLUSH_EVERY_ROWS: Final[int] = 10
"""How often the buffer is pushed to disk — a third of a second at 30 FPS.

Small on purpose. The value of a streaming writer is that a session survives
whatever ends it, and a buffer holding thousands of rows would give that up to
save writes nobody is waiting on."""

DEFAULT_DECIMALS: Final[int] = 4
"""Digits after the decimal mark, unless a column asks for fewer.

Four is the resolution of the EAR values themselves — `0,2731` — and the plan
fixes it for them. Columns whose unit makes four digits meaningless (a frame
rate, an angle, a window length in seconds) override it; formatting stays
explicit either way, which is the point."""


# ---------------------------------------------------------------------------
# columns
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RowContext:
    """What a cell needs beyond the `Metrics` it comes from.

    The translator is handed in rather than owned, exactly as
    `worker.set_eye_labels()` hands in the eye captions: this module lives under
    `src/blinkdetect/` and therefore does not decide which language anybody
    reads. `wall` is the frame's local time, `sequence` the running number of a
    blink event, `source` what the frames came from (`FrameSource.name`: the
    clip's file name, or `camera:<index>`).
    """

    t: Translator
    wall: float
    sequence: int = 0
    source: str | None = None
    event: "EventRow | None" = None
    """The event a row of the event file describes; `None` in the big file."""
    start_wall: float | None = None
    """Local time the event began, for the event file's start column."""


@dataclass(frozen=True)
class EventRow:
    """One row of the event file, whatever kind of event it came from.

    The file was the blink file until PLAN-10 and keeps its name
    (`<name>_blinks.csv`) so nothing that reads it breaks; its `type` column
    now distinguishes four kinds. Fields a kind does not have are `None` and
    land as empty cells: a yawn has no minimum EAR, a blink no warning.
    """

    type_key: str
    start: float
    end: float
    duration_ms: float
    min_ear: float | None = None
    warning: bool | None = None
    peak: float | None = None


def events_of(metrics: Metrics) -> list[EventRow]:
    """Every event completed on this frame, in a fixed order.

    One frame can complete a blink, a yawn and a head drop at once; each is
    its own row, and the order is fixed so two runs over one clip write the
    same file.
    """
    rows: list[EventRow] = []
    blink = metrics.blink_event
    if blink is not None:
        rows.append(EventRow(
            type_key="csv.type_blink" if blink.is_blink else "csv.type_long_closure",
            start=blink.start, end=blink.end, duration_ms=blink.duration_ms,
            min_ear=blink.min_ear,
            warning=None if blink.is_blink else bool(blink.warning_reached)))
    yawn = metrics.yawn_event
    if yawn is not None:
        rows.append(EventRow(
            type_key="csv.type_yawn", start=yawn.start, end=yawn.end,
            duration_ms=yawn.duration_ms, peak=yawn.max_mar))
    drop = metrics.head_drop_event
    if drop is not None:
        rows.append(EventRow(
            type_key="csv.type_head_drop", start=drop.start, end=drop.end,
            duration_ms=drop.duration_ms, peak=drop.max_pitch_deg))
    return rows


@dataclass(frozen=True)
class Column:
    """One column: its header key, where its value comes from, how it is cut.

    Pairing the key with the extractor is deliberate. Two parallel lists — one
    of headers, one of values — drift the moment somebody inserts a column, and
    the result is a file in which every value is under the wrong heading and
    every number still looks plausible.
    """

    key: str
    extract: Callable[[Metrics, RowContext], object]
    decimals: int = DEFAULT_DECIMALS


def format_cell(
    value: object, decimals: int, dialect: CsvDialect, t: Translator
) -> str:
    """One value as the string that lands in a file of this project.

    `None` becomes an **empty cell**, never `None`, `nan` or `0`. That is the
    same rule the display follows with its em dash and it is the one that
    matters most in an export: `0` for "no face in this frame" is a
    measurement somebody will later average.

    Module-level rather than a method, because Aufgabe 8 writes a second table
    — the protocol table, through `evaluation.write_matrix_csv()` — and
    two tables in one deliverable that disagree about what an empty
    measurement or a decimal comma looks like would be worse than either
    convention on its own.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        # Before the `int` branch — `bool` is a subclass of it, and `True`
        # written as `1` would need a legend the file does not have.
        return t("bool.yes" if value else "bool.no")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            # NaN and infinity are not measurements. They reach here only
            # from a degenerate frame, and an empty cell says so honestly.
            return ""
        return f"{value:.{decimals}f}".replace(".", dialect.decimal)
    return str(value)


def write_table(
    path: Path | str, rows: Sequence[Sequence[str]], dialect: CsvDialect = EXCEL_DE
) -> Path:
    """Writes a complete, already-formatted table in one go.

    The counterpart of the streaming recorders, for the tables that are small
    and known in full before the first byte is written — the evaluation matrix
    of Aufgabe 8 is a dozen rows produced after every clip has been decoded.
    It exists so that those tables inherit the BOM, the separator and the
    `\\r\\n` terminator from the same place the session export does instead of
    from a second `open()` somewhere else in the project.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding=dialect.encoding) as handle:
        writer = csv.writer(handle, delimiter=dialect.delimiter,
                            lineterminator=LINE_TERMINATOR)
        writer.writerows(rows)
    return target


def _iso(wall: float) -> str:
    """Local time, ISO 8601, to the second — `2026-08-21T14:03:11`."""
    return datetime.fromtimestamp(wall).isoformat(timespec="seconds")


def _event(context: RowContext) -> EventRow:
    """The event of this row. Only called for rows of the event file."""
    event = context.event
    assert event is not None  # guarded by BlinkEventRecorder.write()
    return event


def _posture(metrics: Metrics, context: RowContext) -> str | None:
    """The posture class, or an empty cell for a frame without a pose."""
    if metrics.posture is HeadPosture.UNKNOWN:
        return None
    return context.t(metrics.posture.message_key)


def _component(metrics: Metrics, name: str) -> float | None:
    """Unavailable sub-scores remain empty in the export."""
    return next((c.sub_score for c in metrics.fatigue.components
                 if c.name == name and c.available), None)


COLUMNS: Final[tuple[Column, ...]] = (
    Column("csv.timestamp_iso", lambda m, c: _iso(c.wall)),
    Column("csv.timestamp_unix", lambda m, c: c.wall, decimals=3),
    Column("csv.frame", lambda m, c: int(m.frame_index)),
    Column("csv.fps", lambda m, c: float(m.fps), decimals=2),
    Column("csv.ear_left", lambda m, c: m.ear_left),
    Column("csv.ear_right", lambda m, c: m.ear_right),
    Column("csv.ear_mean", lambda m, c: m.ear_mean),
    Column("csv.openness", lambda m, c: m.openness),
    Column("csv.eye_state", lambda m, c: c.t(m.eye_state.message_key)),
    Column("csv.blink_count", lambda m, c: int(m.blink_count)),
    Column("csv.last_blink_ms", lambda m, c: m.last_blink_duration_ms,
           decimals=1),
    Column("csv.blinks_per_minute", lambda m, c: float(m.blinks_per_minute),
           decimals=2),
    Column("csv.long_closures", lambda m, c: int(m.long_closure_count)),
    Column("csv.perclos", lambda m, c: m.perclos.percent, decimals=2),
    Column("csv.perclos_window", lambda m, c: float(m.perclos.window_s),
           decimals=1),
    Column("csv.valid_frames", lambda m, c: int(m.perclos.valid_frames)),
    Column("csv.face_detected", lambda m, c: bool(m.face_detected)),
    Column("csv.face_count", lambda m, c: int(m.face_count)),
    Column("csv.pose_valid", lambda m, c: bool(m.pose_valid)),
    Column("csv.yaw", lambda m, c: None if m.pose is None else m.pose.yaw,
           decimals=2),
    Column("csv.pitch", lambda m, c: None if m.pose is None else m.pose.pitch,
           decimals=2),
    Column("csv.calibrated", lambda m, c: bool(m.calibrated)),
    Column("csv.status",
           lambda m, c: ("" if m.status_key is None
                         else c.t(m.status_key, **m.status_params))),
    Column("csv.mar", lambda m, c: m.mar),
    Column("csv.mouth_state",
           lambda m, c: None if m.mar is None else c.t(m.mouth_state.message_key)),
    Column("csv.yawn_count", lambda m, c: int(m.yawn_count)),
    Column("csv.last_yawn_ms", lambda m, c: m.last_yawn_duration_ms, decimals=0),
    Column("csv.source", lambda m, c: c.source),
    Column("csv.closure_ms", lambda m, c: float(m.closure_ms), decimals=0),
    Column("csv.long_closure_warning", lambda m, c: bool(m.long_closure_warning)),
    Column("csv.posture", _posture),
    Column("csv.dyaw", lambda m, c: m.dyaw, decimals=2),
    Column("csv.dpitch", lambda m, c: m.dpitch, decimals=2),
    Column("csv.head_drop_count", lambda m, c: int(m.head_drop_count)),
    Column("csv.fatigue_index", lambda m, c: m.fatigue.index, decimals=2),
    Column("csv.fatigue_level", lambda m, c: c.t(m.fatigue.level.message_key)),
    Column("csv.fatigue_override", lambda m, c: m.fatigue.override),
    Column("csv.fatigue_perclos", lambda m, c: _component(m, "perclos")),
    Column("csv.fatigue_long_closure", lambda m, c: _component(m, "long_closure")),
    Column("csv.fatigue_blink_duration", lambda m, c: _component(m, "blink_duration")),
    Column("csv.fatigue_yawn", lambda m, c: _component(m, "yawn")),
    Column("csv.fatigue_head_drop", lambda m, c: _component(m, "head_drop")),
    Column("csv.fatigue_blink_rate", lambda m, c: _component(m, "blink_rate")),
)
"""The 43 columns of the measurement file, in the order they are written.

Order is part of the specification: a supervisor comparing two exports, and
`tools/evaluate.py` in Aufgabe 8, both read by position. The header *text*
follows the session language; the columns themselves do not move — which is
why the five added with the yawn detector (MAR, mouth state, yawn count, last
yawn duration, source) and the six added with PLAN-10 (current closure,
warning, posture, yaw and pitch relative to neutral, head drops) were appended
after the original 23 rather than grouped with their neighbours: every
position an existing reader relies on is unchanged. PLAN-11 appends index,
level, override and the six sub-scores."""

BLINK_COLUMNS: Final[tuple[Column, ...]] = (
    Column("csv.blink_index", lambda m, c: int(c.sequence)),
    Column("csv.timestamp_iso", lambda m, c: _iso(c.wall)),
    Column("csv.frame", lambda m, c: int(m.frame_index)),
    Column("csv.blink_start", lambda m, c: _event(c).start, decimals=3),
    Column("csv.blink_end", lambda m, c: _event(c).end, decimals=3),
    Column("csv.blink_duration_ms", lambda m, c: _event(c).duration_ms,
           decimals=1),
    Column("csv.blink_min_ear", lambda m, c: _event(c).min_ear),
    Column("csv.blink_type", lambda m, c: c.t(_event(c).type_key)),
    Column("csv.event_start_iso",
           lambda m, c: None if c.start_wall is None else _iso(c.start_wall)),
    Column("csv.event_warning", lambda m, c: _event(c).warning),
    Column("csv.event_peak", lambda m, c: _event(c).peak, decimals=3),
)
"""The companion file: one row per completed event.

Deliberately a separate file rather than a flag column in the big one. A blink
is an event with a start, an end and a duration; a frame is a sample. Putting
both in one table means 18 000 rows of which 41 carry the interesting values,
and every later evaluation begins by filtering it back out. This is the file
`tools/evaluate.py` compares against hand-annotated ground truth in Aufgabe 8.

Since PLAN-10 it holds every kind of event through its `type` column —
`blink`, `long_closure`, `yawn`, `head_drop` — and keeps the file name and the
first eight columns. The three appended columns are the ISO start time, for a
long closure whether its warning was reached, and the peak of a yawn (MAR) or
of a head drop (degrees below neutral)."""


# ---------------------------------------------------------------------------
# the wall clock
# ---------------------------------------------------------------------------


class WallClock:
    """Turns the measurement's monotonic timestamps into local dates.

    `Metrics.timestamp` is `perf_counter()` for a camera and media time for a
    file — both monotonic, neither a date. Adding a fixed
    `time.time() - perf_counter()` offset would work for the camera and produce
    1970 for a clip whose timestamps start at zero, so the wall time read once
    at construction is instead *anchored* to the first frame written and
    advanced by the measurement's own clock.

    One instance is shared by the two CSV files of a session, so a blink row
    and the measurement row of the same frame carry the same date.
    """

    def __init__(self, now: Callable[[], float] = time.time) -> None:
        self._now = now
        self._wall_at_start = float(now())
        self._anchor: float | None = None

    @property
    def started(self) -> float:
        """Wall time when the recording was constructed."""
        return self._wall_at_start

    def wall(self, timestamp: float) -> float:
        """Local time of the frame stamped `timestamp`, as a Unix second."""
        if self._anchor is None:
            self._anchor = float(timestamp)
        return self._wall_at_start + (float(timestamp) - self._anchor)


# ---------------------------------------------------------------------------
# the writers
# ---------------------------------------------------------------------------


class _CsvFile:
    """The mechanics both recorders share: open, header, format, flush, close.

    Not part of the interface. It exists so that the two recorders differ in
    exactly one thing — which columns they hold — instead of in two copies of
    the BOM, the line terminator and the decimal substitution.
    """

    def __init__(
        self,
        path: Path | str,
        t: Translator,
        columns: Sequence[Column],
        dialect: CsvDialect = EXCEL_DE,
        clock: WallClock | None = None,
    ) -> None:
        self._path = Path(path)
        self._t = t
        self._columns = tuple(columns)
        self._dialect = dialect
        self._clock = clock if clock is not None else WallClock()
        self._rows = 0
        self._closed = False
        self._source: str | None = None

        self._path.parent.mkdir(parents=True, exist_ok=True)
        # `newline=""` is not optional: without it the `\r\n` the csv module
        # writes is translated a second time and Excel shows a blank line
        # between every two rows.
        self._handle: TextIO = self._path.open(
            "w", newline="", encoding=dialect.encoding)
        self._writer = csv.writer(
            self._handle, delimiter=dialect.delimiter,
            lineterminator=LINE_TERMINATOR)
        self._writer.writerow([t(column.key) for column in self._columns])
        self._handle.flush()

    # -- state ---------------------------------------------------------------

    @property
    def path(self) -> Path:
        return self._path

    @property
    def dialect(self) -> CsvDialect:
        return self._dialect

    @property
    def clock(self) -> WallClock:
        return self._clock

    @property
    def row_count(self) -> int:
        """Data rows written so far; the header is not one of them."""
        return self._rows

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def header(self) -> list[str]:
        """The translated header, for a caller that wants to echo it."""
        return [self._t(column.key) for column in self._columns]

    def set_source(self, source: str | None) -> None:
        """What every following row names in its source column."""
        self._source = None if source is None else str(source)

    # -- writing -------------------------------------------------------------

    def append(
        self, metrics: Metrics, sequence: int = 0, event: EventRow | None = None
    ) -> None:
        """Formats and writes one row. Silently does nothing once closed."""
        if self._closed:
            return
        wall = self._clock.wall(metrics.timestamp)
        context = RowContext(
            t=self._t, wall=wall, sequence=sequence, source=self._source,
            event=event,
            start_wall=(None if event is None
                        else wall - (metrics.timestamp - event.start)))
        self._writer.writerow([
            self._cell(column.extract(metrics, context), column.decimals)
            for column in self._columns
        ])
        self._rows += 1
        if self._rows % FLUSH_EVERY_ROWS == 0:
            self._handle.flush()

    def flush(self) -> None:
        """Pushes whatever is buffered to disk. Harmless after `close()`."""
        if not self._closed:
            self._handle.flush()

    def close(self) -> None:
        """Closes the file. Idempotent — the context manager and an explicit
        `close()` in the same `finally` must not fight over it."""
        if self._closed:
            return
        self._closed = True
        self._handle.flush()
        self._handle.close()

    # -- formatting ----------------------------------------------------------

    def _cell(self, value: object, decimals: int) -> str:
        return format_cell(value, decimals, self._dialect, self._t)


class MetricsRecorder:
    """The measurement file: one row per frame, 28 translated columns.

    Opens the file and writes the header immediately, so a session that is
    interrupted still leaves something readable behind.

        with MetricsRecorder(path, Translator("de")) as recorder:
            recorder.write(metrics)
    """

    def __init__(
        self,
        path: Path | str,
        t: Translator,
        dialect: CsvDialect = EXCEL_DE,
        sample_every_n: int = 1,
        clock: WallClock | None = None,
    ) -> None:
        self._file = _CsvFile(path, t, COLUMNS, dialect, clock)
        self._sample_every_n = max(1, int(sample_every_n))

    # -- state ---------------------------------------------------------------

    @property
    def path(self) -> Path:
        return self._file.path

    @property
    def dialect(self) -> CsvDialect:
        return self._file.dialect

    @property
    def clock(self) -> WallClock:
        return self._file.clock

    @property
    def sample_every_n(self) -> int:
        return self._sample_every_n

    def set_source(self, source: str | None) -> None:
        """Names the source in every row written from now on — the clip's
        file name, or `camera:<index>`. Set once the source is open, which on
        this machine is up to 3.5 s after the file was created."""
        self._file.set_source(source)

    @property
    def row_count(self) -> int:
        return self._file.row_count

    @property
    def closed(self) -> bool:
        return self._file.closed

    @property
    def header(self) -> list[str]:
        return self._file.header

    # -- writing -------------------------------------------------------------

    def wants(self, metrics: Metrics) -> bool:
        """Whether this frame belongs in the file under the current sampling.

        Selected on `Metrics.frame_index` rather than on a tally of its own, so
        a thinned export keeps the frame numbers it skipped visible — the gaps
        are the evidence that the file is a sample and not a complete run.

        A frame carrying a completed event is always kept: the counters of the
        last row have to be reproducible from the rows above it.
        """
        if (metrics.blink_event is not None or metrics.yawn_event is not None
                or metrics.head_drop_event is not None):
            return True
        return int(metrics.frame_index) % self._sample_every_n == 0

    def write(self, metrics: Metrics) -> None:
        """Writes one frame, if the sampling and the blink rule allow it."""
        if self.wants(metrics):
            self._file.append(metrics)

    def flush(self) -> None:
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "MetricsRecorder":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class BlinkEventRecorder:
    """The companion file: one row per completed event.

    Fed the same `Metrics` as `MetricsRecorder` and writes only the frames that
    carry an event — a blink or long closure, a yawn, a head drop. Taking the
    whole object rather than the event is what makes it impossible for the two
    files to disagree about which frame an event belongs to.
    """

    def __init__(
        self,
        path: Path | str,
        t: Translator,
        dialect: CsvDialect = EXCEL_DE,
        clock: WallClock | None = None,
    ) -> None:
        self._file = _CsvFile(path, t, BLINK_COLUMNS, dialect, clock)

    # -- state ---------------------------------------------------------------

    @property
    def path(self) -> Path:
        return self._file.path

    @property
    def dialect(self) -> CsvDialect:
        return self._file.dialect

    @property
    def row_count(self) -> int:
        return self._file.row_count

    @property
    def closed(self) -> bool:
        return self._file.closed

    @property
    def header(self) -> list[str]:
        return self._file.header

    # -- writing -------------------------------------------------------------

    def write(self, metrics: Metrics) -> None:
        """One row per event this frame completed, otherwise nothing."""
        for event in events_of(metrics):
            self._file.append(
                metrics, sequence=self._file.row_count + 1, event=event)

    def flush(self) -> None:
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "BlinkEventRecorder":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# the sidecar
# ---------------------------------------------------------------------------


def calibration_block(thresholds: Thresholds | None) -> dict[str, Any]:
    """The calibration as JSON, or an empty statement that there was none.

    Everything a later reader needs to re-derive any judgement in the CSV: the
    two measured modes, the separation between them and the three thresholds
    the session's decisions were made against. Without them a row saying
    `geschlossen` cannot be checked against the EAR next to it.
    """
    if thresholds is None:
        return {"calibrated": False}
    return {
        "calibrated": bool(thresholds.calibrated),
        "ear_open": float(thresholds.ear_open),
        "ear_closed": float(thresholds.ear_closed),
        "separation": float(thresholds.separation),
        "t_close": float(thresholds.auto_t_close),
        "t_open": float(thresholds.auto_t_open),
        "perclos_closed": float(thresholds.perclos_closed),
    }


def personal_block(personal: PersonalCalibration | None) -> dict[str, Any]:
    """What the guided calibration measured beyond the eyes, and what fell back.

    The eye values are in `calibration_block`; this adds the mouth, the
    neutral pose and the three fallback flags, so a row saying "gähnt" can be
    checked against the threshold it was judged by.
    """
    if personal is None:
        return {}
    mouth = personal.mouth
    return {
        "eyes_fallback": bool(personal.eyes_fallback),
        "mouth_fallback": bool(personal.mouth_fallback),
        "pose_fallback": bool(personal.pose_fallback),
        "mouth": None if mouth is None else {
            "mar_closed": float(mouth.mar_closed),
            "mar_open": float(mouth.mar_open),
            "yawn_threshold": float(mouth.yawn_threshold),
        },
        "neutral_pose": {
            "yaw": float(personal.neutral.yaw),
            "pitch": float(personal.neutral.pitch),
        },
    }


@dataclass(frozen=True)
class SessionMeta:
    """Everything about a session that is not a per-frame measurement.

    It lives in `<name>_meta.json` and not in the CSV, and that is the whole
    point: a comment row, a title line or a trailing summary all break Excel's
    column detection, and the resulting file is exactly the "everything in
    column A" failure this Aufgabe is graded on. JSON is read by a machine, the
    CSV is read by a machine, and neither has to tolerate the other's
    conventions.
    """

    app_version: str
    language: str
    dialect: str
    started_iso: str
    ended_iso: str
    duration_s: float
    total_frames: int
    rows_written: int
    blink_rows: int
    sample_every_n: int
    source: str | None
    camera_backend: str | None
    resolution: tuple[int, int] | None
    fps_mean: float | None
    fps_min: float | None
    fps_max: float | None
    calibration: dict[str, Any]
    blinks: int
    long_closures: int
    perclos_percent: float | None
    perclos_window_s: float
    validity: float
    settings: dict[str, Any]
    yawns: int = 0
    """Last, with a default: added after the sidecar format was first
    published, so a reader built against the earlier keys is unaffected."""
    head_drops: int = 0
    long_closure_warnings: int = 0
    """Long closures whose warning was reached — a subset of `long_closures`."""
    personal_calibration: dict[str, Any] = field(default_factory=dict)
    thresholds: dict[str, Any] = field(default_factory=dict)
    """Every editable threshold with its value, automatic value, manual value
    and source, as in force at the end of the session."""
    overrides: dict[str, Any] = field(default_factory=dict)
    fatigue_level_changes: list[dict[str, Any]] = field(default_factory=list)
    max_fatigue_index: float | None = None
    """The typed-in thresholds only, each with the automatic value it
    replaced. Recorded here and never written to `settings.json`: an override
    belongs to one person in one session."""

    def to_dict(self) -> dict[str, Any]:
        """A plain JSON-compatible mapping; tuples become lists.

        The conversion happens here rather than in `json.dumps` so that
        `json.loads(path.read_text()) == meta.to_dict()` holds exactly — a
        round trip that a test can assert instead of eyeballing.
        """
        return {field.name: _plain(getattr(self, field.name))
                for field in fields(self)}

    def write(self, path: Path | str) -> Path:
        """Writes the sidecar as indented UTF-8 JSON and returns its path."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        target.write_text(payload + "\n", encoding="utf-8")
        return target

    @classmethod
    def read(cls, path: Path | str) -> dict[str, Any]:
        """The sidecar as a dictionary. Used by Aufgabe 8's evaluation."""
        return json.loads(Path(path).read_text(encoding="utf-8"))


def _plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


# ---------------------------------------------------------------------------
# the three files of one session
# ---------------------------------------------------------------------------


def blink_path(base: Path | str) -> Path:
    """`data/session_x.csv` → `data/session_x_blinks.csv`."""
    target = Path(base)
    return target.with_name(f"{target.stem}_blinks{target.suffix or '.csv'}")


def meta_path(base: Path | str) -> Path:
    """`data/session_x.csv` → `data/session_x_meta.json`."""
    target = Path(base)
    return target.with_name(f"{target.stem}_meta.json")


def session_filename(moment: datetime | None = None) -> str:
    """`session_<YYYYMMDD_HHMMSS>.csv` — the name a GUI session records into."""
    stamp = (moment or datetime.now()).strftime("%Y%m%d_%H%M%S")
    return f"session_{stamp}.csv"


class SessionRecorder:
    """The three files of one session behind a single `write(metrics)`.

    Not in the plan's file list, and added for one reason: the GUI and
    `scripts/step7_export.py` both have to open three files, keep their dates
    in step, accumulate the same frame-rate statistics and write the same
    sidecar. Two copies of that would drift, and the drift would be invisible —
    a sidecar naming a frame count the CSV does not contain.

    The frame-rate and total-frame statistics are accumulated from the same
    `Metrics` the CSV is written from, so the sidecar cannot describe a
    different session from the one in the file next to it.
    """

    def __init__(
        self,
        path: Path | str,
        t: Translator,
        settings: Settings | None = None,
        dialect: CsvDialect | None = None,
        sample_every_n: int | None = None,
    ) -> None:
        self._settings = settings if settings is not None else Settings()
        self._t = t
        self._dialect = (dialect if dialect is not None
                         else dialect_for(self._settings.csv.dialect))
        sample = (self._settings.csv.sample_every_n
                  if sample_every_n is None else sample_every_n)

        self._clock = WallClock()
        self._metrics_file = MetricsRecorder(
            path, t, self._dialect, sample, clock=self._clock)
        self._blinks_file = BlinkEventRecorder(
            blink_path(path), t, self._dialect, clock=self._clock)
        self._meta_path = meta_path(path)

        self._thresholds: Thresholds | None = None
        self._threshold_set: ThresholdSet | None = None
        self._personal: PersonalCalibration | None = None
        self._warnings = 0
        self._fatigue_changes: list[dict[str, Any]] = []
        self._max_fatigue: float | None = None
        self._source: str | None = None
        self._backend: str | None = None
        self._resolution: tuple[int, int] | None = None

        self._total_frames = 0
        self._fps_sum = 0.0
        self._fps_count = 0
        self._fps_min: float | None = None
        self._fps_max: float | None = None
        self._last: Metrics | None = None
        self._ended: float | None = None
        self._closed = False

    # -- state ---------------------------------------------------------------

    @property
    def paths(self) -> tuple[Path, Path, Path]:
        """`(measurements, blink events, metadata)` — what an export copies."""
        return (self._metrics_file.path, self._blinks_file.path, self._meta_path)

    @property
    def path(self) -> Path:
        return self._metrics_file.path

    @property
    def dialect(self) -> CsvDialect:
        return self._dialect

    @property
    def row_count(self) -> int:
        return self._metrics_file.row_count

    @property
    def blink_row_count(self) -> int:
        return self._blinks_file.row_count

    @property
    def total_frames(self) -> int:
        """Frames offered, whether or not the sampling kept them."""
        return self._total_frames

    @property
    def closed(self) -> bool:
        return self._closed

    def describe_source(
        self,
        source: str | None = None,
        backend: str | None = None,
        resolution: tuple[int, int] | None = None,
    ) -> None:
        """Records what the frames came from, for the sidecar.

        Set by the caller after the source is open, because the recorder is
        constructed before it: on this machine `CAP_MSMF` takes ~3.5 s to hand
        over a first frame, and the file header must not wait for it.
        """
        if source is not None:
            self._source = str(source)
            self._metrics_file.set_source(self._source)
        if backend is not None:
            self._backend = str(backend)
        if resolution is not None:
            self._resolution = (int(resolution[0]), int(resolution[1]))

    def set_thresholds(self, thresholds: Thresholds | None) -> None:
        """The decision boundaries in force, for the calibration block."""
        self._thresholds = thresholds

    def set_threshold_set(self, thresholds: ThresholdSet | None) -> None:
        """Every editable threshold, automatic and manual, for the sidecar."""
        self._threshold_set = thresholds

    def set_personal(self, personal: PersonalCalibration | None) -> None:
        """The guided calibration's result, for the sidecar."""
        self._personal = personal

    def set_settings(self, settings: Settings) -> None:
        """Record weight changes in the sidecar settings."""
        self._settings = settings

    # -- writing -------------------------------------------------------------

    def write(self, metrics: Metrics) -> None:
        """One frame into both files, and into the session statistics."""
        if self._closed:
            return
        self._total_frames += 1
        if (self._last is None or self._last.fatigue.level != metrics.fatigue.level
                or self._last.fatigue.override != metrics.fatigue.override):
            self._fatigue_changes.append({"timestamp": metrics.timestamp,
                                          "level": metrics.fatigue.level.value,
                                          "index": metrics.fatigue.index,
                                          "override": metrics.fatigue.override})
        if metrics.fatigue.index is not None:
            self._max_fatigue = max(self._max_fatigue or 0.0, metrics.fatigue.index)
        self._last = metrics
        fps = float(metrics.fps)
        if fps > 0.0:
            self._fps_sum += fps
            self._fps_count += 1
            self._fps_min = fps if self._fps_min is None else min(self._fps_min, fps)
            self._fps_max = fps if self._fps_max is None else max(self._fps_max, fps)
        event = metrics.blink_event
        if event is not None and not event.is_blink and event.warning_reached:
            self._warnings += 1
        self._metrics_file.write(metrics)
        self._blinks_file.write(metrics)

    def flush(self) -> Path:
        """Pushes both files to disk and writes the sidecar as it stands now.

        Called before an export while the session is still running, so the
        three copied files describe the same moment. A sidecar written only at
        the end would be missing from every mid-session export.
        """
        self._metrics_file.flush()
        self._blinks_file.flush()
        return self.meta().write(self._meta_path)

    def close(self) -> None:
        """Flushes, writes the final sidecar and closes both files. Idempotent."""
        if self._closed:
            return
        self._ended = self._wall_of_last_frame()
        self.meta().write(self._meta_path)
        self._metrics_file.close()
        self._blinks_file.close()
        self._closed = True

    def __enter__(self) -> "SessionRecorder":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- the sidecar ---------------------------------------------------------

    def meta(self) -> SessionMeta:
        """The session as it stands, ready to be written."""
        last = self._last
        perclos = last.perclos if last is not None else None
        started = self._clock.started
        ended = self._ended if self._ended is not None else self._wall_of_last_frame()
        return SessionMeta(
            app_version=__version__,
            language=self._t.language,
            dialect=self._dialect.name,
            started_iso=_iso(started),
            ended_iso=_iso(ended),
            duration_s=round(max(0.0, ended - started), 3),
            total_frames=self._total_frames,
            rows_written=self._metrics_file.row_count,
            blink_rows=self._blinks_file.row_count,
            sample_every_n=self._metrics_file.sample_every_n,
            source=self._source,
            camera_backend=self._backend,
            resolution=self._resolution,
            fps_mean=(None if self._fps_count == 0
                      else round(self._fps_sum / self._fps_count, 2)),
            fps_min=None if self._fps_min is None else round(self._fps_min, 2),
            fps_max=None if self._fps_max is None else round(self._fps_max, 2),
            calibration=calibration_block(self._thresholds),
            blinks=0 if last is None else int(last.blink_count),
            long_closures=0 if last is None else int(last.long_closure_count),
            perclos_percent=None if perclos is None else perclos.percent,
            perclos_window_s=(float(self._settings.perclos.window_s)
                              if perclos is None else float(perclos.window_s)),
            validity=0.0 if perclos is None else round(perclos.validity, 4),
            settings=self._settings.to_dict(),
            yawns=0 if last is None else int(last.yawn_count),
            head_drops=0 if last is None else int(last.head_drop_count),
            long_closure_warnings=self._warnings,
            fatigue_level_changes=list(self._fatigue_changes),
            max_fatigue_index=self._max_fatigue,
            personal_calibration=personal_block(self._personal),
            thresholds=({} if self._threshold_set is None
                        else self._threshold_set.to_dict()),
            overrides=({} if self._threshold_set is None
                       else self._threshold_set.overrides()),
        )

    def _wall_of_last_frame(self) -> float:
        """Local time of the newest frame written, or of the start."""
        if self._last is None:
            return self._clock.started
        return self._clock.wall(self._last.timestamp)


def copy_session(base: Path | str, target: Path | str) -> list[Path]:
    """Copies a session's three files next to `target`, returning what landed.

    The companions are renamed after the chosen file, so an export called
    `blinzeln_2026-08-21.csv` is accompanied by `blinzeln_2026-08-21_blinks.csv`
    and `blinzeln_2026-08-21_meta.json` rather than by two files still named
    after the internal session.

    A missing companion is skipped rather than raising: a session interrupted
    before its first blink has no event rows, and refusing to export the
    measurements because of that would be the wrong trade. `PermissionError`
    from the classic "the file is still open in Excel" is deliberately *not*
    caught — the caller turns it into a translated sentence.
    """
    source_base, target_base = Path(base), Path(target)
    pairs = (
        (source_base, target_base),
        (blink_path(source_base), blink_path(target_base)),
        (meta_path(source_base), meta_path(target_base)),
    )
    copied: list[Path] = []
    for origin, destination in pairs:
        if not origin.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, destination)
        copied.append(destination)
    return copied
