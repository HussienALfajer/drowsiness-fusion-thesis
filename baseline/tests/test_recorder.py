"""The export, checked as bytes rather than as intentions.

This file is unusual in the suite: almost every assertion reads the file back
from disk, and several of them read it as `bytes`. That is deliberate. The
failure this Aufgabe is actually graded on is not a wrong number — it is a
correct number that Excel puts in the wrong column, or shows as text, or
renders as `Ã¼`. None of those is visible from inside Python, where the writer
looks flawless right up to the double-click.

So the four properties that decide it are each pinned by an assertion about the
actual file:

* the first three bytes are `EF BB BF`, or German Excel guesses a code page and
  every umlaut in the header becomes noise;
* the separator is `;`, or every row lands in column A;
* the decimal mark is `,`, or every number lands as text and cannot be charted;
* the line terminator is `\\r\\n` and not `\\r\\r\\n`, or Excel shows a blank
  line between every two rows.

The last test of the group is the "Excel import simulation": split the raw
first data line on the separator and count the fields. That is what a naive
importer does, and it is the one check that catches a separator hiding inside a
translated status sentence — a defect that survives every review because the
Python side is correct.

No test here opens a camera, and only the last one decodes the reference clip.
"""
from __future__ import annotations


def test_fatigue_export_and_sidecar_changes(tmp_path):
    from blinkdetect.fatigue import FatigueResult, FatigueLevel, FeatureScore
    path = tmp_path / 'fatigue.csv'
    result = FatigueResult(42.5, FatigueLevel.RED,
                           (FeatureScore('perclos', .15, 1.0, 30, True),), 'long_closure')
    with SessionRecorder(path, Translator('en')) as recorder:
        recorder.write(initial_metrics())
        recorder.write(replace(initial_metrics(), timestamp=2, fatigue=result))
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle, delimiter=';'))
    assert rows[-1]['Fatigue index'] == '42,50'
    assert rows[-1]['Fatigue override'] == 'long_closure'
    assert rows[-1]['PERCLOS (P80) sub-score'] == '1,0000'
    meta = json.loads(meta_path(path).read_text(encoding='utf-8'))
    assert meta['fatigue_level_changes'][-1]['level'] == 'red'
    assert meta['max_fatigue_index'] == 42.5

import csv
import json
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path

import pytest

from blinkdetect import __version__
from blinkdetect.blink import BlinkEvent, EyeState
from blinkdetect.calibration import Thresholds
from blinkdetect.config import REPO_ROOT, Settings
from blinkdetect.i18n import LANGUAGES, MESSAGES, Translator
from blinkdetect.perclos import PerclosResult
from blinkdetect.pipeline import STATUS_PRIORITY, Metrics, initial_metrics
from blinkdetect.pose import HeadPose
from blinkdetect.recorder import (
    BLINK_COLUMNS,
    COLUMNS,
    DIALECTS,
    EXCEL_DE,
    STANDARD,
    BlinkEventRecorder,
    CsvDialect,
    MetricsRecorder,
    SessionMeta,
    SessionRecorder,
    WallClock,
    blink_path,
    calibration_block,
    copy_session,
    dialect_for,
    meta_path,
    session_filename,
)

DE = Translator("de")
EN = Translator("en")

RECORDING = REPO_ROOT / "recordings" / "reference_normal.mp4"

FPS = 29.7
"""The reference user's measured frame rate. Used so the timestamps in the
synthetic frames advance the way real ones do."""


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------

def perclos_result(
    percent: float | None = 16.4,
    window_s: float = 60.0,
    valid_frames: int = 900,
    total_frames: int = 900,
) -> PerclosResult:
    return PerclosResult(
        percent=percent,
        window_s=window_s,
        valid_frames=valid_frames,
        total_frames=total_frames,
        closed_seconds=9.84,
        valid_seconds=60.0,
        reliable=True,
    )


def measured(index: int = 0, **overrides: object) -> Metrics:
    """A frame in which everything was measured.

    Values taken from the reference user's calibrated session rather than
    invented, so a failure reads as a change in the writer and not as a
    disagreement about what a plausible EAR looks like.
    """
    base: dict[str, object] = {
        "timestamp": index / FPS,
        "frame_index": index,
        "fps": FPS,
        "face_detected": True,
        "face_count": 1,
        "pose": HeadPose(yaw=1.25, pitch=-2.5, roll=0.5),
        "pose_valid": True,
        "frame_valid": True,
        "ear_left": 0.2731,
        "ear_right": 0.3024,
        "ear_mean": 0.2877,
        "openness": 0.918,
        "eye_state": EyeState.OPEN,
        "blink_count": 17,
        "long_closure_count": 1,
        "last_blink_duration_ms": 156.4,
        "blinks_per_minute": 18.25,
        "blinks_per_minute_extrapolated": False,
        "perclos": perclos_result(),
        "calibrated": True,
        "status_key": None,
        "status_params": {},
    }
    base.update(overrides)
    return replace(initial_metrics(), **base)  # type: ignore[arg-type]


def blink_event(
    start: float = 10.0, duration_ms: float = 168.7, is_blink: bool = True
) -> BlinkEvent:
    return BlinkEvent(
        start=start,
        end=start + duration_ms / 1000.0,
        duration_ms=duration_ms,
        min_ear=0.0684,
        is_blink=is_blink,
    )


def thresholds() -> Thresholds:
    """The reference clip's calibration, as PLAN-03 measured it."""
    return Thresholds(ear_open=0.2996, ear_closed=0.0801)


def raw_text(path: Path, dialect: CsvDialect) -> str:
    return path.read_text(encoding=dialect.encoding)


def data_lines(path: Path, dialect: CsvDialect) -> list[str]:
    """Every line after the header, with the terminators stripped."""
    return raw_text(path, dialect).splitlines()[1:]


def parsed(path: Path, dialect: CsvDialect) -> list[list[str]]:
    """The file as the `csv` module reads it back — header included."""
    with path.open("r", newline="", encoding=dialect.encoding) as handle:
        return list(csv.reader(handle, delimiter=dialect.delimiter))


# ---------------------------------------------------------------------------
# dialects
# ---------------------------------------------------------------------------

def test_the_two_dialects_are_registered_under_their_names() -> None:
    assert DIALECTS == {"excel_de": EXCEL_DE, "standard": STANDARD}
    assert all(name == dialect.name for name, dialect in DIALECTS.items())


def test_the_german_excel_dialect_is_the_documented_combination() -> None:
    """All three at once, because they are one decision: `;` with a decimal
    point is as unreadable in a German Excel as `,` with a decimal comma."""
    assert (EXCEL_DE.delimiter, EXCEL_DE.decimal, EXCEL_DE.encoding) == (
        ";", ",", "utf-8-sig")


def test_the_standard_dialect_is_rfc_4180_with_a_decimal_point() -> None:
    assert (STANDARD.delimiter, STANDARD.decimal, STANDARD.encoding) == (
        ",", ".", "utf-8")


@pytest.mark.parametrize("name", ["", "excel", "xlsx", "de_DE", None])
def test_an_unknown_dialect_name_falls_back_to_german_excel(name: str) -> None:
    """A typo in `config/settings.json` must not stop a measurement. It
    produces the default the project ships with, which is the safe answer."""
    assert dialect_for(name) is EXCEL_DE


def test_a_known_dialect_name_is_honoured() -> None:
    assert dialect_for("standard") is STANDARD


# ---------------------------------------------------------------------------
# the header
# ---------------------------------------------------------------------------

ORIGINAL_COLUMNS: list[str] = [
    "csv.timestamp_iso", "csv.timestamp_unix", "csv.frame", "csv.fps",
    "csv.ear_left", "csv.ear_right", "csv.ear_mean", "csv.openness",
    "csv.eye_state", "csv.blink_count", "csv.last_blink_ms",
    "csv.blinks_per_minute", "csv.long_closures", "csv.perclos",
    "csv.perclos_window", "csv.valid_frames", "csv.face_detected",
    "csv.face_count", "csv.pose_valid", "csv.yaw", "csv.pitch",
    "csv.calibrated", "csv.status",
]
"""The 23 columns the file was first specified with (Aufgabe 7)."""


def test_the_measurement_file_has_the_thirty_four_specified_columns() -> None:
    """Order is part of the specification: a supervisor comparing two exports
    and `tools/evaluate.py` in Aufgabe 8 both read by position. The mouth
    columns and then the PLAN-10 columns were appended, in that order."""
    assert [column.key for column in COLUMNS] == ORIGINAL_COLUMNS + [
        "csv.mar", "csv.mouth_state", "csv.yawn_count", "csv.last_yawn_ms",
        "csv.source",
        "csv.closure_ms", "csv.long_closure_warning", "csv.posture",
        "csv.dyaw", "csv.dpitch", "csv.head_drop_count",
        "csv.fatigue_index", "csv.fatigue_level", "csv.fatigue_override",
        "csv.fatigue_perclos", "csv.fatigue_long_closure", "csv.fatigue_blink_duration",
        "csv.fatigue_yawn", "csv.fatigue_head_drop", "csv.fatigue_blink_rate",
    ]


def test_the_original_columns_keep_their_positions() -> None:
    """The five later columns were appended, never inserted: a reader built
    against the first 23 positions must read the same values as before."""
    assert [column.key for column in COLUMNS][:len(ORIGINAL_COLUMNS)] == (
        ORIGINAL_COLUMNS)


@pytest.mark.parametrize(
    "column", COLUMNS + BLINK_COLUMNS, ids=lambda c: c.key)
def test_every_column_header_exists_in_both_languages(column: object) -> None:
    """A missing translation would paint `<csv.yaw>` into a deliverable."""
    entry = MESSAGES.get(column.key)  # type: ignore[attr-defined]
    assert entry is not None, f"{column.key} is not in the catalogue"  # type: ignore[attr-defined]
    assert all(entry.get(lang) for lang in LANGUAGES)


def test_the_header_is_written_in_the_session_language(tmp_path: Path) -> None:
    german, english = tmp_path / "de.csv", tmp_path / "en.csv"
    MetricsRecorder(german, DE).close()
    MetricsRecorder(english, EN).close()

    de_header, en_header = parsed(german, EXCEL_DE)[0], parsed(english, EXCEL_DE)[0]
    assert len(de_header) == len(en_header) == len(COLUMNS)
    assert de_header != en_header
    assert de_header[4] == DE("csv.ear_left")
    assert en_header[4] == EN("csv.ear_left")


def test_the_header_is_on_disk_before_a_single_row_is_written(
    tmp_path: Path
) -> None:
    """A session interrupted after two seconds still leaves something a person
    can open, which is the point of writing streamed rather than buffered."""
    path = tmp_path / "session.csv"
    recorder = MetricsRecorder(path, DE)
    try:
        assert path.exists()
        assert len(parsed(path, EXCEL_DE)) == 1
        assert recorder.row_count == 0
    finally:
        recorder.close()


# ---------------------------------------------------------------------------
# the four properties German Excel judges the file on
# ---------------------------------------------------------------------------

def test_the_excel_de_file_starts_with_the_utf8_byte_order_mark(
    tmp_path: Path
) -> None:
    """Excel does not sniff UTF-8. Without these three bytes it falls back to
    the system code page and every umlaut in the header becomes two characters
    of noise — the first thing a supervisor sees."""
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE) as recorder:
        recorder.write(measured())
    assert path.read_bytes()[:3] == b"\xef\xbb\xbf"


def test_the_standard_file_carries_no_byte_order_mark(tmp_path: Path) -> None:
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, EN, STANDARD) as recorder:
        recorder.write(measured())
    assert not path.read_bytes().startswith(b"\xef\xbb\xbf")


def test_the_excel_de_file_separates_its_fields_with_a_semicolon(
    tmp_path: Path
) -> None:
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE) as recorder:
        recorder.write(measured())
    first = data_lines(path, EXCEL_DE)[0]
    assert first.count(";") == len(COLUMNS) - 1


def test_a_measured_value_is_written_with_a_decimal_comma(
    tmp_path: Path
) -> None:
    """`0.2731` has to reach Excel as `0,2731`, or the whole EAR column arrives
    as text and cannot be summed, charted or thresholded."""
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE) as recorder:
        recorder.write(measured(ear_left=0.2731))
    row = parsed(path, EXCEL_DE)[1]
    assert row[4] == "0,2731"


def test_the_standard_dialect_writes_a_decimal_point(tmp_path: Path) -> None:
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, EN, STANDARD) as recorder:
        recorder.write(measured(ear_left=0.2731))
    assert parsed(path, STANDARD)[1][4] == "0.2731"


def test_there_is_no_blank_line_between_two_rows(tmp_path: Path) -> None:
    """The classic Windows CSV defect: the `csv` module writes `\\r\\n` and a
    file opened without `newline=""` translates the `\\n` a second time. Excel
    then shows an empty row between every two measurements."""
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE) as recorder:
        for index in range(5):
            recorder.write(measured(index))
    raw = path.read_bytes()
    assert b"\r\r\n" not in raw
    assert raw.count(b"\r\n") == 6  # header plus five rows


def test_the_german_umlauts_survive_the_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE) as recorder:
        recorder.write(measured())
    header = parsed(path, EXCEL_DE)[0]
    assert header[4] == "Augenöffnungswert links"
    assert any("ü" in cell or "ö" in cell or "ä" in cell for cell in header)


def test_an_excel_import_finds_the_same_number_of_fields_in_every_row(
    tmp_path: Path
) -> None:
    """Split the raw line on the separator and count — which is exactly what a
    naive importer does. It is the one check that catches a separator hidden
    inside a translated status sentence, a defect the Python side cannot see.
    """
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE) as recorder:
        recorder.write(measured(status_key="face.multiple",
                                status_params={"count": 2}))
        recorder.write(measured(1, status_key="perclos.unreliable",
                                status_params={"validity": 42}))
        recorder.write(measured(2, status_key="calibration.running",
                                status_params={"percent": 40}))
    lines = raw_text(path, EXCEL_DE).splitlines()
    counts = {len(line.split(";")) for line in lines if line}
    assert counts == {len(COLUMNS)}


def _writable_keys() -> set[str]:
    """Every catalogue key whose text the recorder can put inside a cell.

    The column headers, the two booleans, the two event types, the four eye
    states and every status the pipeline can report — including the
    calibration slot, which carries three different sentences at one priority.
    """
    keys = {column.key for column in COLUMNS + BLINK_COLUMNS}
    keys |= {"bool.yes", "bool.no", "csv.type_blink", "csv.type_long_closure"}
    keys |= {state.message_key for state in EyeState}
    keys |= {key for key in STATUS_PRIORITY if key != "calibration"}
    keys |= {"calibration.running", "calibration.skipped",
             "calibration.insufficient", "calibration.too_few"}
    # PLAN-10: two more event types, the posture classes, and everything the
    # calibration slot can now carry — the phase prompts and the mouth refusal.
    from blinkdetect.calibration import CalibrationPhase
    from blinkdetect.head_posture import HeadPosture

    keys |= {"csv.type_yawn", "csv.type_head_drop",
             "calibration.mouth_insufficient"}
    keys |= {posture.message_key for posture in HeadPosture}
    keys |= {phase.message_key for phase in CalibrationPhase}
    return keys


@pytest.mark.parametrize("key", sorted(_writable_keys()))
@pytest.mark.parametrize("lang", LANGUAGES)
def test_no_text_the_recorder_can_write_contains_a_field_separator(
    key: str, lang: str
) -> None:
    """The guard behind the import simulation above.

    A translation that acquires a `;` — "Kopf gedreht; Messung unsicher" is the
    obvious way it happens — would be quoted correctly by the `csv` module and
    still split a naive importer's row in two. Forbidding it in the catalogue
    is cheaper than teaching every reader about quoting.
    """
    text = MESSAGES[key][lang]
    assert EXCEL_DE.delimiter not in text
    assert '"' not in text


# ---------------------------------------------------------------------------
# what lands in a cell
# ---------------------------------------------------------------------------

def test_a_missing_measurement_is_an_empty_cell_and_not_a_zero(
    tmp_path: Path
) -> None:
    """The export's version of the display's em dash. An EAR of `0.0` is an eye
    that measured as fully collapsed; an EAR of `None` is a frame with no face
    in it, and a `0` there is a measurement somebody will later average."""
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE) as recorder:
        recorder.write(measured(
            ear_left=None, ear_right=None, ear_mean=None, openness=None,
            last_blink_duration_ms=None, pose=None, pose_valid=False,
            perclos=perclos_result(percent=None)))
    row = parsed(path, EXCEL_DE)[1]
    empty = {4, 5, 6, 7, 10, 13, 19, 20}  # ear x3, openness, last blink,
    for position in empty:                # perclos, yaw, pitch
        assert row[position] == "", f"column {position} is {row[position]!r}"
    assert "None" not in ";".join(row)
    assert "nan" not in ";".join(row)


def test_a_non_finite_value_is_written_as_an_empty_cell(tmp_path: Path) -> None:
    """NaN is not a measurement. It reaches here only from a degenerate frame,
    and `nan` in a column Excel is meant to sum is worse than nothing."""
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE) as recorder:
        recorder.write(measured(ear_left=float("nan"),
                                ear_right=float("inf")))
    row = parsed(path, EXCEL_DE)[1]
    assert row[4] == "" and row[5] == ""


def test_booleans_are_written_in_the_session_language(tmp_path: Path) -> None:
    """`True` in a German column called "Gesicht erkannt" would need a legend
    the file does not have; `1` would need two."""
    german, english = tmp_path / "de.csv", tmp_path / "en.csv"
    with MetricsRecorder(german, DE) as recorder:
        recorder.write(measured(face_detected=True, pose_valid=False))
    with MetricsRecorder(english, EN, STANDARD) as recorder:
        recorder.write(measured(face_detected=True, pose_valid=False))

    de_row = parsed(german, EXCEL_DE)[1]
    en_row = parsed(english, STANDARD)[1]
    assert (de_row[16], de_row[18]) == ("ja", "nein")
    assert (en_row[16], en_row[18]) == ("yes", "no")


def test_counts_are_written_as_plain_integers(tmp_path: Path) -> None:
    """A frame number is not a measurement with four decimals."""
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE) as recorder:
        recorder.write(measured(7, blink_count=17, face_count=2,
                                long_closure_count=1))
    row = parsed(path, EXCEL_DE)[1]
    assert (row[2], row[9], row[12], row[17]) == ("7", "17", "1", "2")


def test_the_eye_state_is_translated_and_not_an_enum_repr(
    tmp_path: Path
) -> None:
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE) as recorder:
        recorder.write(measured(eye_state=EyeState.CLOSED))
    assert parsed(path, EXCEL_DE)[1][8] == DE("state.closed")


def test_the_status_column_carries_the_translated_sentence(
    tmp_path: Path
) -> None:
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, EN, STANDARD) as recorder:
        recorder.write(measured(status_key="face.multiple",
                                status_params={"count": 3}))
        recorder.write(measured(1, status_key=None))
    rows = parsed(path, STANDARD)
    assert rows[1][22] == EN("face.multiple", count=3)
    assert rows[2][22] == ""


def test_the_timestamp_columns_describe_the_same_moment(tmp_path: Path) -> None:
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, EN, STANDARD) as recorder:
        recorder.write(measured())
    iso, unix = parsed(path, STANDARD)[1][:2]
    assert datetime.fromisoformat(iso) == datetime.fromtimestamp(
        float(unix)).replace(microsecond=0)


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def test_sampling_keeps_every_nth_frame(tmp_path: Path) -> None:
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE, sample_every_n=5) as recorder:
        for index in range(20):
            recorder.write(measured(index))
        assert recorder.row_count == 4
    assert [row[2] for row in parsed(path, EXCEL_DE)[1:]] == ["0", "5", "10", "15"]


def test_a_frame_carrying_a_blink_event_is_never_dropped_by_sampling(
    tmp_path: Path
) -> None:
    """A CSV whose last row says 41 blinks while the file holds 40 completed
    closures is not a smaller export, it is a wrong one."""
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE, sample_every_n=5) as recorder:
        for index in range(20):
            event = blink_event() if index == 7 else None
            recorder.write(measured(index, blink_event=event))
        assert recorder.row_count == 5
    assert "7" in [row[2] for row in parsed(path, EXCEL_DE)[1:]]


def test_sampling_selects_on_the_frame_index_and_not_on_a_tally(
    tmp_path: Path
) -> None:
    """The gaps are the evidence that a file is a sample. A counter of its own
    would renumber them away and make a thinned export indistinguishable from
    a complete one."""
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE, sample_every_n=3) as recorder:
        for index in (0, 1, 2, 30, 31, 33):  # a gap the camera really left
            recorder.write(measured(index))
    assert [row[2] for row in parsed(path, EXCEL_DE)[1:]] == ["0", "30", "33"]


@pytest.mark.parametrize("value", [0, -1, -10])
def test_a_sampling_below_one_records_every_frame(
    tmp_path: Path, value: int
) -> None:
    """`sample_every_n = 0` in a hand-edited settings file must not divide by
    zero in the middle of a measurement."""
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE, sample_every_n=value) as recorder:
        assert recorder.sample_every_n == 1
        for index in range(4):
            recorder.write(measured(index))
        assert recorder.row_count == 4


# ---------------------------------------------------------------------------
# streaming and lifecycle
# ---------------------------------------------------------------------------

def test_rows_are_on_disk_while_the_recorder_is_still_open(
    tmp_path: Path
) -> None:
    """The whole argument for streaming: a ten-minute session at 30 FPS is
    18 000 rows, and holding them in memory to lose all of them when the camera
    is unplugged is the wrong trade."""
    path = tmp_path / "session.csv"
    recorder = MetricsRecorder(path, DE)
    try:
        for index in range(10):
            recorder.write(measured(index))
        assert len(parsed(path, EXCEL_DE)) == 11  # header plus ten rows
    finally:
        recorder.close()


def test_close_is_idempotent(tmp_path: Path) -> None:
    recorder = MetricsRecorder(tmp_path / "session.csv", DE)
    recorder.write(measured())
    recorder.close()
    recorder.close()
    assert recorder.closed and recorder.row_count == 1


def test_the_context_manager_closes_on_an_exception(tmp_path: Path) -> None:
    path = tmp_path / "session.csv"
    recorder = MetricsRecorder(path, DE)
    with pytest.raises(RuntimeError):
        with recorder:
            recorder.write(measured())
            raise RuntimeError("the camera was unplugged")
    assert recorder.closed
    assert len(parsed(path, EXCEL_DE)) == 2


def test_writing_after_close_changes_nothing(tmp_path: Path) -> None:
    """A late frame from a thread that has not noticed the stop must not raise
    on a closed file handle."""
    path = tmp_path / "session.csv"
    recorder = MetricsRecorder(path, DE)
    recorder.write(measured())
    recorder.close()
    recorder.write(measured(1))
    assert recorder.row_count == 1


def test_the_file_reads_back_through_the_csv_module(tmp_path: Path) -> None:
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE) as recorder:
        for index in range(12):
            recorder.write(measured(index, blink_count=index))
    rows = parsed(path, EXCEL_DE)
    assert len(rows) == 13
    assert all(len(row) == len(COLUMNS) for row in rows)
    assert [row[9] for row in rows[1:]] == [str(index) for index in range(12)]


# ---------------------------------------------------------------------------
# the wall clock
# ---------------------------------------------------------------------------

def test_the_wall_clock_anchors_on_the_first_frame_it_is_asked_about() -> None:
    """`Metrics.timestamp` is monotonic by design — `perf_counter()` for a
    camera, media time for a file — and neither is a date. Adding a fixed
    `time.time() - perf_counter()` offset would put a clip whose timestamps
    start at zero somewhere near the machine's boot time."""
    clock = WallClock(now=lambda: 1_700_000_000.0)
    assert clock.wall(0.0) == 1_700_000_000.0
    assert clock.wall(2.5) == 1_700_000_002.5


def test_the_wall_clock_survives_a_media_timeline_starting_at_zero() -> None:
    clock = WallClock(now=lambda: 1_700_000_000.0)
    assert clock.wall(500_123.75) == 1_700_000_000.0
    assert clock.wall(500_124.75) == 1_700_000_001.0


def test_both_files_of_a_session_date_a_frame_identically(
    tmp_path: Path
) -> None:
    """One `WallClock` per session, shared. Two would drift by however long the
    second constructor took, and the blink file would date an event a
    millisecond away from the measurement row it came from."""
    recorder = SessionRecorder(tmp_path / "session.csv", DE)
    with recorder:
        recorder.write(measured(300, blink_event=blink_event()))
    measurements, blinks, _meta = recorder.paths
    assert parsed(measurements, EXCEL_DE)[1][0] == parsed(blinks, EXCEL_DE)[1][1]


# ---------------------------------------------------------------------------
# the blink event file
# ---------------------------------------------------------------------------

def test_the_blink_file_has_one_row_per_completed_closure(
    tmp_path: Path
) -> None:
    path = tmp_path / "blinks.csv"
    with BlinkEventRecorder(path, DE) as recorder:
        for index in range(10):
            event = blink_event(start=index) if index % 3 == 0 else None
            recorder.write(measured(index, blink_event=event))
        assert recorder.row_count == 4
    assert len(parsed(path, EXCEL_DE)) == 5


def test_a_frame_without_an_event_writes_nothing(tmp_path: Path) -> None:
    """Fed the same `Metrics` as the measurement file — which is what makes it
    impossible for the two to disagree about which frame an event belongs to."""
    path = tmp_path / "blinks.csv"
    with BlinkEventRecorder(path, DE) as recorder:
        for index in range(50):
            recorder.write(measured(index))
        assert recorder.row_count == 0
    assert len(parsed(path, EXCEL_DE)) == 1


def test_a_long_closure_is_flagged_differently_from_a_blink(
    tmp_path: Path
) -> None:
    """A drowsiness episode is data, not noise: it is still recorded, still
    carries its duration, and is still distinguishable at a glance."""
    path = tmp_path / "blinks.csv"
    with BlinkEventRecorder(path, DE) as recorder:
        recorder.write(measured(1, blink_event=blink_event(duration_ms=168.7)))
        recorder.write(measured(2, blink_event=blink_event(
            start=20.0, duration_ms=3000.0, is_blink=False)))
    rows = parsed(path, EXCEL_DE)[1:]
    assert [row[7] for row in rows] == [
        DE("csv.type_blink"), DE("csv.type_long_closure")]
    assert rows[1][5] == "3000,0"


def test_blink_rows_are_numbered_consecutively_from_one(
    tmp_path: Path
) -> None:
    path = tmp_path / "blinks.csv"
    with BlinkEventRecorder(path, DE) as recorder:
        for index in range(5):
            recorder.write(measured(index, blink_event=blink_event(start=index)))
    assert [row[0] for row in parsed(path, EXCEL_DE)[1:]] == list("12345")


def test_the_blink_file_carries_the_minimum_openness_of_the_event(
    tmp_path: Path
) -> None:
    """The evidence behind the classification. Without it a disputed count
    cannot be checked against the trace it came from."""
    path = tmp_path / "blinks.csv"
    with BlinkEventRecorder(path, EN, STANDARD) as recorder:
        recorder.write(measured(1, blink_event=blink_event()))
    row = parsed(path, STANDARD)[1]
    assert row[6] == "0.0684"
    assert row[5] == "168.7"
    # Start and end are written to the millisecond, which is three orders of
    # magnitude finer than the 33 ms this camera can resolve, so the two
    # columns still reproduce the duration.
    assert float(row[4]) - float(row[3]) == pytest.approx(0.1687, abs=1e-3)


# ---------------------------------------------------------------------------
# the JSON sidecar
# ---------------------------------------------------------------------------

def test_the_sidecar_is_valid_json_and_reloads_to_an_equal_dictionary(
    tmp_path: Path
) -> None:
    """Round-trip equality is what makes the sidecar usable by Aufgabe 8: a
    tuple that becomes a list somewhere in the middle would make every later
    comparison a special case."""
    recorder = SessionRecorder(tmp_path / "session.csv", DE)
    recorder.describe_source(source="reference_normal.mp4", backend="MSMF",
                             resolution=(640, 480))
    recorder.set_thresholds(thresholds())
    with recorder:
        for index in range(6):
            recorder.write(measured(index))
    _measurements, _blinks, meta = recorder.paths
    assert meta.exists()
    assert json.loads(meta.read_text(encoding="utf-8")) == recorder.meta().to_dict()


def test_the_sidecar_carries_the_calibration_it_was_measured_with(
    tmp_path: Path
) -> None:
    """Without these a row saying `geschlossen` cannot be checked against the
    EAR printed next to it."""
    recorder = SessionRecorder(tmp_path / "session.csv", DE)
    recorder.set_thresholds(thresholds())
    with recorder:
        recorder.write(measured())
    block = SessionMeta.read(recorder.paths[2])["calibration"]
    assert block["calibrated"] is True
    assert set(block) == {
        "calibrated", "ear_open", "ear_closed", "separation",
        "t_close", "t_open", "perclos_closed"}
    assert block["ear_closed"] < block["perclos_closed"] < block["t_close"]
    assert block["t_close"] < block["t_open"] < block["ear_open"]


def test_a_session_without_a_calibration_says_so(tmp_path: Path) -> None:
    assert calibration_block(None) == {"calibrated": False}
    fallback = Thresholds.fallback(Settings().signal)
    assert calibration_block(fallback)["calibrated"] is False


def test_the_sidecar_carries_the_settings_actually_in_force(
    tmp_path: Path
) -> None:
    """The thresholds are the specification (see `config.py`), so an export
    that does not record them cannot be reproduced."""
    settings = replace(Settings(), csv=replace(Settings().csv, sample_every_n=3))
    recorder = SessionRecorder(tmp_path / "session.csv", DE, settings)
    with recorder:
        recorder.write(measured())
    stored = SessionMeta.read(recorder.paths[2])["settings"]
    assert stored == settings.to_dict()
    assert stored["blink"]["min_closed_ms"] == 70.0
    assert stored["signal"]["perclos_closed_factor"] == 0.20


def test_the_sidecar_records_the_language_the_headers_were_written_in(
    tmp_path: Path
) -> None:
    recorder = SessionRecorder(tmp_path / "session.csv", EN, dialect=STANDARD)
    with recorder:
        recorder.write(measured())
    stored = SessionMeta.read(recorder.paths[2])
    assert stored["language"] == "en"
    assert stored["dialect"] == "standard"
    assert stored["app_version"] == __version__


def test_the_sidecar_summarises_the_session_from_the_frames_it_wrote(
    tmp_path: Path
) -> None:
    """Accumulated from the same `Metrics` the CSV is written from, so the
    sidecar cannot describe a different session from the file beside it."""
    recorder = SessionRecorder(tmp_path / "session.csv", DE)
    with recorder:
        for index, fps in enumerate((12.0, 30.0, 21.0)):
            recorder.write(measured(index, fps=fps, blink_count=index,
                                    long_closure_count=1))
    stored = SessionMeta.read(recorder.paths[2])
    assert (stored["fps_min"], stored["fps_max"], stored["fps_mean"]) == (
        12.0, 30.0, 21.0)
    assert stored["total_frames"] == 3
    assert stored["rows_written"] == 3
    assert stored["blinks"] == 2 and stored["long_closures"] == 1
    assert stored["perclos_percent"] == pytest.approx(16.4)
    assert stored["validity"] == 1.0


def test_a_sidecar_of_an_empty_session_is_still_written(tmp_path: Path) -> None:
    """A camera that never delivered a frame is exactly the case somebody wants
    the metadata for."""
    recorder = SessionRecorder(tmp_path / "session.csv", DE)
    recorder.close()
    stored = SessionMeta.read(recorder.paths[2])
    assert stored["total_frames"] == 0
    assert stored["fps_mean"] is None
    assert stored["blinks"] == 0


def test_session_meta_writes_indented_utf8(tmp_path: Path) -> None:
    meta = SessionRecorder(tmp_path / "s.csv", DE).meta()
    target = meta.write(tmp_path / "out.json")
    text = target.read_text(encoding="utf-8")
    assert text.startswith("{\n  ")
    assert text.endswith("\n")
    assert {field.name for field in fields(SessionMeta)} == set(meta.to_dict())


# ---------------------------------------------------------------------------
# the three files of a session
# ---------------------------------------------------------------------------

def test_the_companion_files_are_named_after_the_measurement_file() -> None:
    base = Path("data/session_20260821_143011.csv")
    assert blink_path(base).name == "session_20260821_143011_blinks.csv"
    assert meta_path(base).name == "session_20260821_143011_meta.json"


def test_a_session_filename_carries_a_sortable_timestamp() -> None:
    name = session_filename(datetime(2026, 8, 21, 14, 30, 11))
    assert name == "session_20260821_143011.csv"


def test_a_session_recorder_opens_all_three_paths(tmp_path: Path) -> None:
    recorder = SessionRecorder(tmp_path / "sub" / "session.csv", DE)
    with recorder:
        recorder.write(measured(0, blink_event=blink_event()))
    measurements, blinks, meta = recorder.paths
    assert measurements.exists() and blinks.exists() and meta.exists()
    assert recorder.row_count == 1 and recorder.blink_row_count == 1


def test_a_session_recorder_takes_its_dialect_from_the_settings(
    tmp_path: Path
) -> None:
    settings = replace(Settings(), csv=replace(Settings().csv, dialect="standard"))
    recorder = SessionRecorder(tmp_path / "session.csv", EN, settings)
    with recorder:
        recorder.write(measured())
    assert recorder.dialect is STANDARD
    assert not recorder.path.read_bytes().startswith(b"\xef\xbb\xbf")


def test_flush_writes_the_sidecar_before_the_session_ends(
    tmp_path: Path
) -> None:
    """An export taken while the measurement runs copies three files. Without
    this the third one would not exist yet."""
    recorder = SessionRecorder(tmp_path / "session.csv", DE)
    try:
        for index in range(3):
            recorder.write(measured(index))
        recorder.flush()
        assert SessionMeta.read(recorder.paths[2])["rows_written"] == 3
        assert len(parsed(recorder.path, EXCEL_DE)) == 4
    finally:
        recorder.close()


def test_closing_a_session_twice_is_harmless(tmp_path: Path) -> None:
    recorder = SessionRecorder(tmp_path / "session.csv", DE)
    recorder.write(measured())
    recorder.close()
    recorder.close()
    recorder.write(measured(1))
    assert recorder.closed and recorder.row_count == 1


def test_copy_session_copies_all_three_files(tmp_path: Path) -> None:
    recorder = SessionRecorder(tmp_path / "session.csv", DE)
    with recorder:
        recorder.write(measured(0, blink_event=blink_event()))

    target = tmp_path / "out" / "blinzeln_20260821.csv"
    copied = copy_session(recorder.path, target)
    assert [path.name for path in copied] == [
        "blinzeln_20260821.csv",
        "blinzeln_20260821_blinks.csv",
        "blinzeln_20260821_meta.json",
    ]
    assert target.read_bytes() == recorder.path.read_bytes()


def test_copy_session_skips_a_companion_that_does_not_exist(
    tmp_path: Path
) -> None:
    """A session interrupted before its first blink still has measurements
    worth exporting."""
    lonely = tmp_path / "session.csv"
    lonely.write_text("x", encoding="utf-8")
    copied = copy_session(lonely, tmp_path / "out.csv")
    assert [path.name for path in copied] == ["out.csv"]


def test_copy_session_reports_a_locked_target_as_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The classic "the file is still open in Excel". `copy_session` lets it
    through deliberately, so the interface can turn it into a sentence the user
    can act on rather than a traceback."""
    source = tmp_path / "session.csv"
    source.write_text("x", encoding="utf-8")

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("blinkdetect.recorder.shutil.copyfile", refuse)
    with pytest.raises(PermissionError):
        copy_session(source, tmp_path / "out.csv")


# ---------------------------------------------------------------------------
# the real chain, on the recorded clip
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.skipif(
    not RECORDING.exists(),
    reason="needs recordings/reference_normal.mp4 and the model file")
def test_the_reference_clip_exports_a_session_that_agrees_with_itself(
    tmp_path: Path
) -> None:
    """End to end: real frames, real model, real pipeline, real files.

    The assertion that matters is not a number but a *consistency*: the blink
    count in the last row of the measurement file, the number of rows in the
    blink file and the count in the sidecar are three independent paths to the
    same fact, and PLAN-05 exists so that they cannot disagree.
    """
    from blinkdetect.camera import frame_clock, open_source, stamp
    from blinkdetect.landmarks import DEFAULT_MODEL_PATH
    from blinkdetect.pipeline import BlinkPipeline

    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("model file missing")

    settings = Settings()
    source = open_source(str(RECORDING), settings.camera)
    clock = frame_clock(source)
    pipeline = BlinkPipeline(settings)
    pipeline.start_calibration()
    recorder = SessionRecorder(tmp_path / "session.csv", DE, settings)
    recorder.describe_source(source=source.name,
                             resolution=(source.width, source.height))

    last: Metrics | None = None
    with source, pipeline, recorder:
        while (raw := source.read()) is not None:
            last = pipeline.process(stamp(raw, clock))
            recorder.set_thresholds(pipeline.thresholds)
            recorder.write(last)

    assert last is not None
    measurements, blinks, meta = recorder.paths
    rows = parsed(measurements, EXCEL_DE)
    events = parsed(blinks, EXCEL_DE)
    stored = SessionMeta.read(meta)

    assert len(rows) - 1 == recorder.row_count == last.frame_index + 1
    assert all(len(row) == len(COLUMNS) for row in rows)
    # The three independent statements of the same count.
    assert int(rows[-1][9]) == last.blink_count
    assert len(events) - 1 == last.blink_count + last.long_closure_count
    assert stored["blinks"] == last.blink_count

    # And the file is still a German Excel file after 1300 rows.
    assert measurements.read_bytes()[:3] == b"\xef\xbb\xbf"
    assert b"\r\r\n" not in measurements.read_bytes()
    assert stored["calibration"]["calibrated"] is True
    assert stored["fps_mean"] is not None and stored["fps_mean"] > 20.0


# ---------------------------------------------------------------------------
# the source column and the mouth columns
# ---------------------------------------------------------------------------

def _last_row(path: Path) -> dict[str, str]:
    rows = parsed(path, EXCEL_DE)
    return dict(zip(rows[0], rows[-1]))


def test_every_row_names_its_source(tmp_path: Path) -> None:
    """Set once the source is open — which on this machine is seconds after
    the file was created — and in every row from then on."""
    recorder = SessionRecorder(tmp_path / "session.csv", DE)
    recorder.describe_source(source="reference_normal.mp4")
    recorder.write(measured(0))
    recorder.write(measured(1))
    recorder.close()
    rows = parsed(tmp_path / "session.csv", EXCEL_DE)
    column = rows[0].index(DE("csv.source"))
    assert [row[column] for row in rows[1:]] == ["reference_normal.mp4"] * 2


def test_a_row_before_the_source_is_known_leaves_the_cell_empty(
    tmp_path: Path
) -> None:
    recorder = SessionRecorder(tmp_path / "session.csv", DE)
    recorder.write(measured(0))
    recorder.close()
    assert _last_row(tmp_path / "session.csv")[DE("csv.source")] == ""


def test_the_mouth_columns_are_written(tmp_path: Path) -> None:
    from blinkdetect.yawn import MouthState

    recorder = SessionRecorder(tmp_path / "session.csv", DE)
    recorder.write(measured(0, mar=0.4125, mouth_state=MouthState.OPEN,
                            yawn_count=2, last_yawn_duration_ms=2345.6))
    recorder.close()
    row = _last_row(tmp_path / "session.csv")
    assert row[DE("csv.mar")] == "0,4125"
    assert row[DE("csv.mouth_state")] == DE("mouth.open")
    assert row[DE("csv.yawn_count")] == "2"
    assert row[DE("csv.last_yawn_ms")] == "2346"


def test_a_frame_without_a_mouth_leaves_the_mouth_cells_empty(
    tmp_path: Path
) -> None:
    """`None` is an empty cell, never `0` — a mouth nobody saw is not closed."""
    recorder = SessionRecorder(tmp_path / "session.csv", DE)
    recorder.write(measured(0, mar=None))
    recorder.close()
    row = _last_row(tmp_path / "session.csv")
    assert row[DE("csv.mar")] == ""
    assert row[DE("csv.mouth_state")] == ""


def test_the_sidecar_counts_the_yawns(tmp_path: Path) -> None:
    recorder = SessionRecorder(tmp_path / "session.csv", DE)
    recorder.write(measured(0, yawn_count=3))
    recorder.close()
    meta = SessionMeta.read(tmp_path / "session_meta.json")
    assert meta["yawns"] == 3


# ---------------------------------------------------------------------------
# PLAN-10: long closures, posture, the event file, the threshold overrides
# ---------------------------------------------------------------------------

from blinkdetect.calibration import (  # noqa: E402 - grouped with its tests
    MouthThresholds,
    NeutralPose,
    PersonalCalibration,
)
from blinkdetect.head_posture import HeadDropEvent, HeadPosture  # noqa: E402
from blinkdetect.thresholds import ThresholdName, ThresholdSet  # noqa: E402
from blinkdetect.yawn import YawnEvent  # noqa: E402

NEW_COLUMNS = ["csv.closure_ms", "csv.long_closure_warning", "csv.posture",
               "csv.dyaw", "csv.dpitch", "csv.head_drop_count"]


def _column(header: list[str], t: Translator, key: str) -> int:
    return header.index(t(key))


@pytest.mark.parametrize("t", [DE, EN], ids=["de", "en"])
def test_the_new_columns_are_in_the_header_in_both_languages(
    tmp_path: Path, t: Translator
) -> None:
    path = tmp_path / f"{t.language}.csv"
    MetricsRecorder(path, t).close()
    header = parsed(path, EXCEL_DE)[0]
    for key in NEW_COLUMNS:
        assert t(key) in header
    assert header[len(ORIGINAL_COLUMNS) + 5:len(ORIGINAL_COLUMNS) + 5 + len(NEW_COLUMNS)] == [t(key) for key in NEW_COLUMNS]


def test_the_new_columns_carry_posture_closure_and_head_drops(
    tmp_path: Path
) -> None:
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE) as recorder:
        recorder.write(measured(
            0, closure_ms=1234.4, long_closure_warning=True,
            posture=HeadPosture.TILTED_DOWN, dyaw=-2.5, dpitch=-17.25,
            head_drop_count=2))
    header, row = parsed(path, EXCEL_DE)[:2]
    assert row[_column(header, DE, "csv.closure_ms")] == "1234"
    assert row[_column(header, DE, "csv.long_closure_warning")] == "ja"
    assert row[_column(header, DE, "csv.posture")] == DE("posture.tilted_down")
    assert row[_column(header, DE, "csv.dyaw")] == "-2,50"
    assert row[_column(header, DE, "csv.dpitch")] == "-17,25"
    assert row[_column(header, DE, "csv.head_drop_count")] == "2"


def test_a_frame_without_a_pose_leaves_the_posture_cells_empty(
    tmp_path: Path
) -> None:
    path = tmp_path / "session.csv"
    with MetricsRecorder(path, DE) as recorder:
        recorder.write(measured(0, posture=HeadPosture.UNKNOWN, dyaw=None,
                                dpitch=None))
    header, row = parsed(path, EXCEL_DE)[:2]
    for key in ("csv.posture", "csv.dyaw", "csv.dpitch"):
        assert row[_column(header, DE, key)] == ""


def _events(path: Path) -> list[list[str]]:
    return parsed(blink_path(path), EXCEL_DE)


def test_yawns_and_head_drops_are_rows_of_the_event_file(tmp_path: Path) -> None:
    """One file, four kinds of event, told apart by the type column."""
    path = tmp_path / "session.csv"
    yawn = YawnEvent(start=20.0, end=22.0, duration_ms=2000.0, max_mar=0.61)
    drop = HeadDropEvent(start=30.0, end=33.0, duration_ms=3000.0,
                         max_pitch_deg=21.5)
    with SessionRecorder(path, DE) as recorder:
        recorder.write(measured(10, blink_event=blink_event()))
        recorder.write(measured(700, yawn_event=yawn))
        recorder.write(measured(1000, head_drop_event=drop))
    header, *rows = _events(path)
    kinds = [row[header.index(DE("csv.blink_type"))] for row in rows]
    assert kinds == [DE("csv.type_blink"), DE("csv.type_yawn"),
                     DE("csv.type_head_drop")]
    peak = header.index(DE("csv.event_peak"))
    assert rows[1][peak] == "0,610"
    assert rows[2][peak] == "21,500"
    # A yawn has no minimum EAR; the cell is empty rather than zero.
    assert rows[1][header.index(DE("csv.blink_min_ear"))] == ""
    assert [row[0] for row in rows] == ["1", "2", "3"]


def test_one_frame_completing_two_events_writes_two_rows(tmp_path: Path) -> None:
    path = tmp_path / "session.csv"
    yawn = YawnEvent(start=8.0, end=10.3, duration_ms=2300.0, max_mar=0.5)
    with SessionRecorder(path, EN) as recorder:
        recorder.write(measured(310, blink_event=blink_event(), yawn_event=yawn))
    assert len(_events(path)) == 3


def test_a_long_closure_row_says_whether_the_warning_was_reached(
    tmp_path: Path
) -> None:
    path = tmp_path / "session.csv"
    warned = replace(blink_event(duration_ms=3000.0, is_blink=False),
                     warning_reached=True)
    quiet = replace(blink_event(start=40.0, duration_ms=700.0, is_blink=False),
                    warning_reached=False)
    with SessionRecorder(path, DE) as recorder:
        recorder.write(measured(300, blink_event=warned))
        recorder.write(measured(1300, blink_event=quiet))
        recorder.write(measured(1400, blink_event=blink_event(start=47.0)))
    header, *rows = _events(path)
    warning = header.index(DE("csv.event_warning"))
    assert [row[warning] for row in rows] == ["ja", "nein", ""]
    meta = SessionMeta.read(meta_path(path))
    assert meta["long_closure_warnings"] == 1


def test_the_event_start_is_an_iso_time_before_the_row_time(
    tmp_path: Path
) -> None:
    path = tmp_path / "session.csv"
    long_one = blink_event(start=0.0, duration_ms=3000.0, is_blink=False)
    with SessionRecorder(path, EN) as recorder:
        recorder.write(measured(0))
        recorder.write(measured(int(3.1 * FPS), blink_event=long_one))
    header, row = _events(path)[:2]
    start = datetime.fromisoformat(row[header.index(EN("csv.event_start_iso"))])
    end = datetime.fromisoformat(row[header.index(EN("csv.timestamp_iso"))])
    assert 2.0 <= (end - start).total_seconds() <= 4.0


def test_sampling_never_drops_a_frame_with_a_yawn_or_a_head_drop(
    tmp_path: Path
) -> None:
    path = tmp_path / "session.csv"
    yawn = YawnEvent(start=1.0, end=3.0, duration_ms=2000.0, max_mar=0.6)
    drop = HeadDropEvent(start=1.0, end=4.0, duration_ms=3000.0,
                         max_pitch_deg=20.0)
    with MetricsRecorder(path, DE, sample_every_n=10) as recorder:
        recorder.write(measured(3, yawn_event=yawn))
        recorder.write(measured(7, head_drop_event=drop))
        recorder.write(measured(8))
    assert recorder.row_count == 2


def test_the_sidecar_records_the_overrides_next_to_their_automatic_values(
    tmp_path: Path
) -> None:
    autos = {ThresholdName.T_CLOSE: 0.157, ThresholdName.T_OPEN: 0.201,
             ThresholdName.PERCLOS_CLOSED: 0.124, ThresholdName.YAWN_MAR: 0.32,
             ThresholdName.LONG_CLOSURE_WARN_MS: 1000.0,
             ThresholdName.HEAD_DROP_DEG: 15.0}
    edited = ThresholdSet.from_auto(autos, {ThresholdName.YAWN_MAR: True})
    edited = edited.with_override(ThresholdName.T_CLOSE, 0.15)
    path = tmp_path / "session.csv"
    with SessionRecorder(path, DE) as recorder:
        recorder.set_threshold_set(edited)
        recorder.write(measured(0))
    meta = SessionMeta.read(meta_path(path))
    assert meta["overrides"] == {"t_close": {"auto": 0.157, "manual": 0.15}}
    assert meta["thresholds"]["t_close"]["source"] == "manual"
    assert meta["thresholds"]["yawn_mar"]["source"] == "fallback"
    assert set(meta["thresholds"]) == {name.value for name in ThresholdName}


def test_overrides_are_not_written_to_the_settings(tmp_path: Path) -> None:
    """They belong to one person in one session — the `settings` block of
    the sidecar holds no threshold value from the panel."""
    path = tmp_path / "session.csv"
    edited = ThresholdSet.from_auto({name: 1.0 for name in ThresholdName})
    with SessionRecorder(path, DE) as recorder:
        recorder.set_threshold_set(
            edited.with_override(ThresholdName.HEAD_DROP_DEG, 33.0))
        recorder.write(measured(0))
    meta = SessionMeta.read(meta_path(path))
    assert meta["settings"]["posture"]["head_drop_deg"] == 15.0
    assert "33" not in json.dumps(meta["settings"])


def test_the_sidecar_records_the_guided_calibration(tmp_path: Path) -> None:
    personal = PersonalCalibration(
        eyes=thresholds(),
        mouth=MouthThresholds(mar_closed=0.02, mar_open=0.62),
        neutral=NeutralPose(yaw=3.9, pitch=-2.2, fallback=False),
        eyes_fallback=False, mouth_fallback=False, pose_fallback=False)
    path = tmp_path / "session.csv"
    with SessionRecorder(path, DE) as recorder:
        recorder.set_personal(personal)
        recorder.write(measured(0, head_drop_count=3))
    meta = SessionMeta.read(meta_path(path))
    block = meta["personal_calibration"]
    assert block["mouth"]["yawn_threshold"] == pytest.approx(0.02 + 0.6 * 0.60)
    assert block["neutral_pose"] == {"yaw": 3.9, "pitch": -2.2}
    assert block["mouth_fallback"] is False
    assert meta["head_drops"] == 3


def test_a_sidecar_of_a_fallback_mouth_says_so(tmp_path: Path) -> None:
    personal = PersonalCalibration(
        eyes=thresholds(), mouth=None, neutral=NeutralPose(),
        eyes_fallback=False, mouth_fallback=True, pose_fallback=True)
    path = tmp_path / "session.csv"
    with SessionRecorder(path, DE) as recorder:
        recorder.set_personal(personal)
        recorder.write(measured(0))
    block = SessionMeta.read(meta_path(path))["personal_calibration"]
    assert block["mouth"] is None and block["mouth_fallback"] is True
    assert block["pose_fallback"] is True
