"""The matcher, checked on lists of numbers and nothing else.

Aufgabe 8 turns "detection was stable" into a number, and every number in the
protocol comes out of `evaluation.match_blinks()`. It is fifty lines, it has no
dependencies, and it is exactly the kind of code that looks obviously right and
counts one blink twice on the third Tuesday. So it is tested here on synthetic
lists — no video, no model, no clock — where the expected answer can be written
down by hand.

The two tests that matter most are the double-count pair:

* two detections inside one mark's tolerance must be **one TP and one FP**, not
  two TPs. A detector that fires twice per blink is the failure mode the whole
  hysteresis in `blink.py` exists to prevent, and a matcher that rewards it
  would hide the very defect the evaluation is there to find;
* two marks inside one detection's tolerance must be **one TP and one FN**.

Everything below them is the arithmetic around those pairs, the ground-truth
file format, and the one integration test that decodes the reference clip.
"""
from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from blinkdetect.calibration import Thresholds
from blinkdetect.config import REPO_ROOT, Settings
from blinkdetect.evaluation import (
    CONDITION_PREFIX,
    DEFAULT_TOLERANCE_S,
    MATRIX_COLUMNS,
    SUMMARY_KEYS,
    TRUTH_SUFFIX,
    ClipEvaluation,
    GroundTruth,
    MatchResult,
    MatrixSummary,
    TruthError,
    condition_of,
    evaluate_clip,
    find_clips,
    load_truth,
    markdown_table,
    match_blinks,
    matrix_header,
    now_iso,
    read_truth,
    run_matrix,
    truth_path,
    write_matrix_csv,
    write_truth,
)
from blinkdetect.i18n import LANGUAGES, MESSAGES, Translator
from blinkdetect.landmarks import DEFAULT_MODEL_PATH
from blinkdetect.recorder import EXCEL_DE, STANDARD

DE = Translator("de")
EN = Translator("en")

RECORDING = REPO_ROOT / "recordings" / "reference_normal.mp4"
BASELINE_TRUTH = truth_path(RECORDING)

TOLERANCE = DEFAULT_TOLERANCE_S


# ---------------------------------------------------------------------------
# the ten scenarios the plan names
# ---------------------------------------------------------------------------

def test_identical_lists_score_perfectly() -> None:
    marks = [1.0, 3.0, 5.5, 9.25]
    result = match_blinks(marks, marks, TOLERANCE)

    assert result.true_positives == len(marks)
    assert result.false_positives == ()
    assert result.false_negatives == ()
    assert result.precision == result.recall == result.f1 == 1.0
    assert result.count_error == 0


def test_a_hundred_millisecond_lag_is_still_a_match() -> None:
    """The lag a human annotator produces. It is what the tolerance is for —
    a matcher that punished it would measure reaction time, not detection."""
    marks = [1.0, 3.0, 5.0]
    result = match_blinks(marks, [value + 0.1 for value in marks], TOLERANCE)

    assert result.true_positives == 3
    assert result.recall == result.precision == 1.0
    assert result.mean_offset_ms == pytest.approx(100.0)


def test_half_a_second_of_lag_matches_nothing() -> None:
    """Outside +/-300 ms every detection is a phantom and every mark is
    missed, and both counts are reported — not one of them silently."""
    marks = [1.0, 3.0, 5.0]
    result = match_blinks(marks, [value + 0.5 for value in marks], TOLERANCE)

    assert result.true_positives == 0
    assert len(result.false_positives) == 3
    assert len(result.false_negatives) == 3
    assert result.precision == result.recall == result.f1 == 0.0


def test_one_extra_detection_costs_precision_and_leaves_recall_intact() -> None:
    result = match_blinks([1.0, 3.0], [1.0, 2.0, 3.0], TOLERANCE)

    assert result.true_positives == 2
    assert result.false_positives == (2.0,)
    assert result.false_negatives == ()
    assert result.recall == 1.0
    assert result.precision == pytest.approx(2 / 3)
    assert result.count_error == 1


def test_one_missed_blink_costs_recall_and_leaves_precision_intact() -> None:
    result = match_blinks([1.0, 2.0, 3.0], [1.0, 3.0], TOLERANCE)

    assert result.true_positives == 2
    assert result.false_positives == ()
    assert result.false_negatives == (2.0,)
    assert result.precision == 1.0
    assert result.recall == pytest.approx(2 / 3)
    assert result.count_error == -1


def test_two_detections_inside_one_tolerance_are_one_hit_and_one_phantom() -> None:
    """The double-count case, and the most important test in this file.

    A detector that emits two events for one blink must lose precision for it.
    Counting both as true positives would make the chatter that `blink.py`'s
    hysteresis exists to prevent invisible to the evaluation that is supposed
    to find it.
    """
    result = match_blinks([5.0], [4.95, 5.10], TOLERANCE)

    assert result.true_positives == 1
    assert len(result.false_positives) == 1
    assert result.false_negatives == ()
    assert result.matches[0].detected == pytest.approx(4.95)  # the nearer one
    assert result.precision == 0.5
    assert result.recall == 1.0


def test_two_marks_inside_one_tolerance_are_one_hit_and_one_miss() -> None:
    """The mirror image: one detection cannot satisfy two annotated blinks."""
    result = match_blinks([5.0, 5.2], [5.05], TOLERANCE)

    assert result.true_positives == 1
    assert result.false_positives == ()
    assert len(result.false_negatives) == 1
    assert result.precision == 1.0
    assert result.recall == 0.5


def test_two_empty_lists_produce_defined_metrics() -> None:
    """Zero over zero is a decision, not an accident.

    `precision` and `recall` are **0.0** when their denominator is 0. The other
    defensible convention — 1.0, "it made no mistakes" — would hand a perfect
    score to a detector that reported nothing at all, and this project's
    protocol is read by somebody scanning a column for the low numbers.
    """
    result = match_blinks([], [], TOLERANCE)

    assert result.true_positives == 0
    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.f1 == 0.0
    assert result.count_error == 0
    assert result.count_error_percent is None
    assert result.mean_offset_ms is None
    assert result.std_offset_ms is None


def test_shuffled_input_gives_the_same_result_as_sorted_input() -> None:
    marks = [9.0, 1.0, 5.0, 3.0]
    hits = [3.05, 8.9, 1.02, 5.2]
    shuffled = match_blinks(marks, hits, TOLERANCE)
    ordered = match_blinks(sorted(marks), sorted(hits), TOLERANCE)

    assert shuffled.true_positives == ordered.true_positives == 4
    assert shuffled.matches == ordered.matches


@pytest.mark.parametrize(
    "offset, expected_hits",
    [(TOLERANCE - 0.001, 1), (TOLERANCE, 1), (TOLERANCE + 0.001, 0)],
)
def test_the_tolerance_boundary_is_inclusive(
    offset: float, expected_hits: int
) -> None:
    """Exactly at the tolerance counts; one millisecond beyond does not.

    Inclusive by specification, and it needs the nanosecond epsilon in the
    module: `4.7 - 4.4` is `0.30000000000000027` in binary floating point, so
    an exact `<=` would reject the boundary case roughly half the time
    depending on where the clip happened to start.
    """
    result = match_blinks([4.4], [4.4 + offset], TOLERANCE)
    assert result.true_positives == expected_hits


# ---------------------------------------------------------------------------
# the arithmetic around the matcher
# ---------------------------------------------------------------------------

def test_f1_is_the_harmonic_mean_and_not_the_arithmetic_one() -> None:
    """The difference is the whole reason F1 is the headline number: a
    detector with recall 1.0 and precision 0.2 averages 0.6 arithmetically
    and 0.33 harmonically, and only the second reflects how it feels to use."""
    result = match_blinks([1.0], [1.0, 2.0, 3.0, 4.0, 5.0], 0.3)

    assert result.recall == 1.0
    assert result.precision == pytest.approx(0.2)
    assert result.f1 == pytest.approx(2 * 1.0 * 0.2 / 1.2)


def test_the_count_error_is_reported_next_to_precision_for_a_reason() -> None:
    """Two phantoms and two misses cancel in the counter and not in F1.

    A supervisor reading only "41 blinks" would see a perfect result here.
    That is exactly the failure this column exists to expose.
    """
    result = match_blinks([1.0, 2.0, 8.0, 9.0], [1.0, 2.0, 20.0, 21.0], 0.3)

    assert result.count_error == 0
    assert result.count_error_percent == pytest.approx(0.0)
    assert result.true_positives == 2
    assert len(result.false_positives) == len(result.false_negatives) == 2
    assert result.f1 == pytest.approx(0.5)


def test_the_timing_offset_carries_its_sign_and_its_spread() -> None:
    """Positive means the detector was late. The spread matters as much as the
    mean: a constant lag is a calibration, a scattered one is noise."""
    result = match_blinks([1.0, 2.0, 3.0], [1.1, 2.2, 3.0], TOLERANCE)

    assert result.mean_offset_ms == pytest.approx(100.0)
    assert result.std_offset_ms == pytest.approx(81.6496, abs=1e-3)
    assert result.offsets_ms == pytest.approx((100.0, 200.0, 0.0))


def test_every_detection_and_every_mark_is_used_at_most_once() -> None:
    """The one-to-one invariant, asserted as bookkeeping rather than by
    example: whatever the matcher does, the parts have to add up."""
    marks = [1.0, 1.2, 4.0, 9.0, 9.1, 9.2]
    hits = [1.1, 1.15, 4.05, 6.0, 9.05]
    result = match_blinks(marks, hits, TOLERANCE)

    assert result.truth_count == len(marks)
    assert result.detected_count == len(hits)
    paired_hits = [match.detected for match in result.matches]
    assert len(set(paired_hits)) == len(paired_hits)
    assert sorted(paired_hits + list(result.false_positives)) == sorted(hits)
    paired_marks = [match.truth for match in result.matches]
    assert sorted(paired_marks + list(result.false_negatives)) == sorted(marks)


def test_a_tie_goes_to_the_earlier_detection() -> None:
    """Arbitrary but fixed, so two runs over the same clip agree."""
    result = match_blinks([5.0], [4.9, 5.1], TOLERANCE)
    assert result.matches[0].detected == pytest.approx(4.9)


def test_a_match_reports_the_offset_in_both_units() -> None:
    result = match_blinks([2.0], [2.25], TOLERANCE)
    match = result.matches[0]

    assert match.offset_s == pytest.approx(0.25)
    assert match.offset_ms == pytest.approx(250.0)
    with pytest.raises(FrozenInstanceError):
        match.truth = 0.0  # type: ignore[misc]


def test_a_wider_tolerance_can_only_help() -> None:
    """Monotonic by construction, and worth pinning: a tolerance sweep is how
    the +/-300 ms choice is defended in the protocol."""
    marks = [1.0, 3.0, 5.0]
    hits = [1.35, 3.1, 5.5]
    narrow = match_blinks(marks, hits, 0.1)
    wide = match_blinks(marks, hits, 0.6)

    assert narrow.true_positives == 1
    assert wide.true_positives == 3


# ---------------------------------------------------------------------------
# the ground-truth file
# ---------------------------------------------------------------------------

def test_the_truth_file_sits_next_to_the_clip() -> None:
    assert truth_path("recordings/normal.mp4") == Path(
        "recordings/normal" + TRUTH_SUFFIX)
    assert truth_path(Path("a/b/dim.avi")).name == "dim" + TRUTH_SUFFIX


def test_the_writer_and_the_reader_round_trip(tmp_path: Path) -> None:
    """The schema check the plan asks for: what `annotate.py` writes is
    exactly what `evaluate.py` reads back, including the note."""
    truth = GroundTruth(
        clip="normal.mp4", fps=29.646, frame_count=1351,
        blinks=(1.25, 3.5, 9.875), annotated_at=now_iso(),
        annotator_note="marked at half speed")
    target = write_truth(truth, tmp_path / ("normal" + TRUTH_SUFFIX))
    back = read_truth(target)

    assert back == truth
    assert back.count == 3
    assert json.loads(target.read_text(encoding="utf-8"))["version"] == 1


def test_the_written_file_is_readable_json_with_the_specified_keys(
    tmp_path: Path
) -> None:
    target = write_truth(
        GroundTruth(clip="dim.mp4", fps=19.9, frame_count=1000,
                    blinks=(2.0,), annotated_at="2026-08-21T10:00:00",
                    annotator_note="note"),
        tmp_path / ("dim" + TRUTH_SUFFIX))
    data = json.loads(target.read_text(encoding="utf-8"))

    assert set(data) == {"version", "clip", "fps", "frame_count", "blinks",
                         "annotated_at", "annotator_note"}
    assert data["blinks"] == [2.0]
    assert not list(tmp_path.glob("*.part"))  # the temporary file is gone


def test_marks_are_stored_sorted_however_they_were_pressed(
    tmp_path: Path
) -> None:
    """An operator who steps backwards to fix a mark produces an unsorted
    list. Sorting on read means no consumer has to remember to."""
    target = tmp_path / ("x" + TRUTH_SUFFIX)
    target.write_text(json.dumps({"clip": "x.mp4", "fps": 30.0,
                                  "frame_count": 10, "blinks": [3.0, 1.0, 2.0]}),
                      encoding="utf-8")
    assert read_truth(target).blinks == (1.0, 2.0, 3.0)


def test_a_missing_truth_file_raises_a_localized_error(tmp_path: Path) -> None:
    with pytest.raises(TruthError) as caught:
        read_truth(tmp_path / "nothing.truth.json")
    assert caught.value.key == "eval.truth_missing"
    assert caught.value.localize(DE) != caught.value.localize(EN)


@pytest.mark.parametrize("payload", ["{not json", '{"clip": "a.mp4"}',
                                     '{"blinks": "many"}',
                                     '{"blinks": ["x"]}',
                                     '[1, 2, 3]'])
def test_a_broken_truth_file_is_rejected_rather_than_half_read(
    tmp_path: Path, payload: str
) -> None:
    """A truth file is edited by hand often enough that "the JSON parsed" is
    not the same as "this is an annotation"."""
    target = tmp_path / ("broken" + TRUTH_SUFFIX)
    target.write_text(payload, encoding="utf-8")
    with pytest.raises(TruthError):
        read_truth(target)


def test_load_truth_returns_none_when_a_clip_was_never_annotated(
    tmp_path: Path
) -> None:
    """Not an error: most recordings are not annotated yet, and an evaluation
    without ground truth still reports everything that needs none."""
    clip = tmp_path / "unmarked.mp4"
    clip.write_bytes(b"not really a video")
    assert load_truth(clip) is None


def test_within_cuts_the_annotation_to_the_evaluated_interval() -> None:
    """The calibration window is not a detection failure. Marks inside it are
    dropped from the comparison instead of counted as misses."""
    truth = GroundTruth(clip="c.mp4", fps=30.0, frame_count=900,
                        blinks=(1.0, 5.0, 11.0, 20.0))
    assert truth.within(10.0) == (11.0, 20.0)
    assert truth.within(10.0, 15.0) == (11.0,)
    assert truth.within(0.0) == truth.blinks


# ---------------------------------------------------------------------------
# clips and conditions
# ---------------------------------------------------------------------------

def test_the_reference_clip_labels_itself_normal() -> None:
    """`reference_normal.mp4` predates the matrix and is its baseline row."""
    assert condition_of("recordings/reference_normal.mp4") == "normal"
    assert condition_of("recordings/dim.mp4") == "dim"
    assert condition_of(Path("recordings/distance_150.mp4")) == "distance_150"
    assert CONDITION_PREFIX == "reference_"


def test_only_annotated_clips_are_found_and_they_come_out_in_a_fixed_order(
    tmp_path: Path
) -> None:
    """A table whose rows move between two runs cannot be diffed, and diffing
    two runs is how a regression in this project becomes visible."""
    for name in ("dim.mp4", "reference_normal.mp4", "occlusion.mp4"):
        (tmp_path / name).write_bytes(b"x")
        if name != "occlusion.mp4":
            write_truth(GroundTruth(clip=name, fps=30.0, frame_count=1,
                                    blinks=()), truth_path(tmp_path / name))
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")

    annotated = find_clips(tmp_path)
    assert [path.name for path in annotated] == ["dim.mp4",
                                                 "reference_normal.mp4"]
    assert len(find_clips(tmp_path, annotated_only=False)) == 3
    assert find_clips(tmp_path / "does-not-exist") == []


def test_an_empty_folder_yields_an_empty_matrix(tmp_path: Path) -> None:
    summary = run_matrix(tmp_path)
    assert summary.evaluations == ()
    assert summary.mean_f1 is None
    assert summary.worst is None


# ---------------------------------------------------------------------------
# the protocol table
# ---------------------------------------------------------------------------

def fake_evaluation(
    condition: str = "normal",
    match: MatchResult | None = None,
    perclos: float | None = 16.4,
) -> ClipEvaluation:
    """A `ClipEvaluation` built by hand, so the table can be tested without a
    video, a model or a camera anywhere in the process."""
    return ClipEvaluation(
        clip=Path(f"recordings/{condition}.mp4"),
        condition=condition,
        frames=1351,
        face_frames=1351,
        duration_s=45.5,
        evaluated_s=35.4,
        measured_from=10.1,
        fps=29.646,
        ear_open_std=0.0182,
        perclos_percent=perclos,
        perclos_window_s=60.0,
        perclos_validity=1.0,
        long_closures=0,
        detections=(11.0, 12.0),
        thresholds=Thresholds(ear_open=0.296, ear_closed=0.074),
        calibrated=True,
        truth=None if match is None else GroundTruth(
            clip=f"{condition}.mp4", fps=29.646, frame_count=1351, blinks=()),
        match=match,
    )


@pytest.mark.parametrize("column", MATRIX_COLUMNS, ids=lambda c: c.key)
def test_every_matrix_header_exists_in_both_languages(column: object) -> None:
    """A missing translation would paint `<eval.f1>` into a deliverable."""
    entry = MESSAGES.get(column.key)  # type: ignore[attr-defined]
    assert entry is not None, f"{column.key} is not in the catalogue"  # type: ignore[attr-defined]
    assert all(entry.get(lang) for lang in LANGUAGES)


@pytest.mark.parametrize("column", MATRIX_COLUMNS, ids=lambda c: c.key)
@pytest.mark.parametrize("lang", LANGUAGES)
def test_no_matrix_header_contains_a_field_separator(
    column: object, lang: str
) -> None:
    """The same guard `recorder.py` carries, for the second table this
    deliverable ships. A header that acquires a `;` splits a naive importer's
    row in two and still looks correct from inside Python.
    """
    text = MESSAGES[column.key][lang]  # type: ignore[attr-defined]
    assert EXCEL_DE.delimiter not in text
    assert '"' not in text


def test_the_summary_table_is_a_subset_of_the_written_one() -> None:
    """The CSV carries everything; the Markdown table carries what a reader
    can hold in their head. Both are cut from the same column list."""
    keys = {column.key for column in MATRIX_COLUMNS}
    assert set(SUMMARY_KEYS) <= keys
    assert "eval.f1" in SUMMARY_KEYS


def test_the_header_follows_the_selected_language() -> None:
    german, english = matrix_header(DE), matrix_header(EN)
    assert len(german) == len(english) == len(MATRIX_COLUMNS)
    assert german != english
    assert german[0] == DE("eval.condition")


def test_the_table_opens_in_a_german_excel(tmp_path: Path) -> None:
    """The four properties of every CSV in this project, on the second one:
    the BOM, the separator, the decimal comma and no doubled line break."""
    result = match_blinks([1.0, 2.0], [1.0, 2.0], TOLERANCE)
    target = write_matrix_csv(
        tmp_path / "testprotokoll.csv", [fake_evaluation(match=result)], DE)
    raw = target.read_bytes()

    assert raw[:3] == b"\xef\xbb\xbf"
    assert b"\r\r\n" not in raw
    text = raw.decode("utf-8-sig")
    header, first = text.splitlines()[0], text.splitlines()[1]
    assert header.split(";")[0] == DE("eval.condition")
    assert len(first.split(";")) == len(MATRIX_COLUMNS)
    assert "29,6" in first  # decimal comma, not a point


def test_the_standard_dialect_writes_points_and_commas(tmp_path: Path) -> None:
    result = match_blinks([1.0], [1.0], TOLERANCE)
    target = write_matrix_csv(
        tmp_path / "matrix.csv", [fake_evaluation(match=result)], EN, STANDARD)
    first = target.read_text(encoding="utf-8").splitlines()[1]

    assert "29.6" in first
    assert len(first.split(",")) == len(MATRIX_COLUMNS)


def test_a_row_without_ground_truth_leaves_its_score_cells_empty(
    tmp_path: Path
) -> None:
    """A `0` in the F1 column of a row nobody annotated is the single most
    misleading thing this table could contain."""
    target = write_matrix_csv(
        tmp_path / "matrix.csv", [fake_evaluation(match=None)], DE)
    header, row = target.read_text(encoding="utf-8-sig").splitlines()[:2]
    cells = dict(zip(header.split(";"), row.split(";")))

    assert cells[DE("eval.f1")] == ""
    assert cells[DE("eval.precision")] == ""
    assert cells[DE("eval.truth_blinks")] == ""
    assert cells[DE("eval.detected_blinks")] == "2"  # measured, so it is there


def test_a_missing_perclos_is_an_empty_cell_and_not_a_zero(
    tmp_path: Path
) -> None:
    target = write_matrix_csv(
        tmp_path / "matrix.csv", [fake_evaluation(perclos=None)], DE)
    header, row = target.read_text(encoding="utf-8-sig").splitlines()[:2]
    cells = dict(zip(header.split(";"), row.split(";")))
    assert cells[DE("eval.perclos")] == ""


def test_the_markdown_table_has_one_row_per_clip_and_a_rule() -> None:
    result = match_blinks([1.0, 2.0], [1.0], TOLERANCE)
    table = markdown_table(
        [fake_evaluation("normal", result), fake_evaluation("dim", result)], DE)
    lines = table.splitlines()

    assert len(lines) == 4                      # header, rule, two rows
    assert set(lines[1]) <= set("|-")
    assert lines[0].count("|") == len(SUMMARY_KEYS) + 1
    assert lines[2].startswith("| normal |")
    assert lines[3].startswith("| dim |")


def test_the_markdown_table_shows_an_em_dash_where_there_is_no_number() -> None:
    """An empty Markdown cell reads as an oversight; an em dash reads as a
    measurement that does not exist, which is what it is."""
    table = markdown_table([fake_evaluation(match=None)], DE)
    assert "| — |" in table.splitlines()[2]


def test_the_summary_names_the_row_to_look_at_first() -> None:
    good = fake_evaluation("normal", match_blinks([1.0, 2.0], [1.0, 2.0], 0.3))
    bad = fake_evaluation("dim", match_blinks([1.0, 2.0], [1.0, 9.0], 0.3))
    summary = MatrixSummary((good, bad))

    assert summary.mean_f1 == pytest.approx((1.0 + 0.5) / 2)
    assert summary.worst is not None and summary.worst.condition == "dim"
    assert len(summary.scored) == 2


def test_an_unscored_row_is_kept_out_of_the_average() -> None:
    scored = fake_evaluation("normal", match_blinks([1.0], [1.0], 0.3))
    unscored = fake_evaluation("dim", match=None)
    summary = MatrixSummary((scored, unscored))

    assert len(summary.evaluations) == 2
    assert len(summary.scored) == 1
    assert summary.mean_f1 == 1.0


def test_the_evaluation_reports_its_own_rates_without_a_ground_truth() -> None:
    evaluation = fake_evaluation(match=None)
    assert evaluation.detection_rate == 1.0
    assert evaluation.detected_count == 2
    assert evaluation.blinks_per_minute == pytest.approx(60.0 * 2 / 35.4)
    assert evaluation.has_truth is False


# ---------------------------------------------------------------------------
# architecture
# ---------------------------------------------------------------------------

def test_the_evaluation_module_stays_ui_free_and_silent() -> None:
    """`src/blinkdetect/` knows nothing about Tkinter and formats no sentence
    for a human — the table's headers are keys, and the caller brings the
    `Translator`."""
    source = (REPO_ROOT / "src" / "blinkdetect" / "evaluation.py").read_text(
        encoding="utf-8")
    assert "tkinter" not in source
    assert "print(" not in source


def test_both_entry_points_of_aufgabe_8_contain_no_logic_of_their_own() -> None:
    """`scripts/step8_eval.py` and `tools/run_matrix.py` must produce the same
    numbers, and they do so by calling the same function rather than by being
    kept in step by hand."""
    for name in (REPO_ROOT / "scripts" / "step8_eval.py",
                 REPO_ROOT / "tools" / "run_matrix.py"):
        source = name.read_text(encoding="utf-8")
        assert "from blinkdetect.evaluation import" in source
        assert "evaluate_clip" in source or "run_matrix" in source
        assert "write_matrix_csv" in source
        # No second matcher and no second arithmetic: both may *read*
        # `match.precision`, neither may compute one.
        assert "def match" not in source
        assert "f1 =" not in source
        assert "true_positives =" not in source


# ---------------------------------------------------------------------------
# integration — the real pipeline on the reference clip
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.skipif(
    not RECORDING.exists() or not DEFAULT_MODEL_PATH.exists(),
    reason="needs recordings/reference_normal.mp4 and the model file")
def test_the_reference_clip_scores_against_its_annotation() -> None:
    """The end-to-end claim of Aufgabe 8, on the one clip that is committed.

    The thresholds asserted here are the ones the protocol quotes. They are
    deliberately loose around the measured value: the point of the test is that
    the tooling still produces a defensible score after a later change, not
    that a float stays bit-identical.
    """
    evaluation = evaluate_clip(RECORDING, Settings())

    assert evaluation.frames == 1351
    assert evaluation.fps == pytest.approx(29.65, abs=0.1)
    assert evaluation.detection_rate == 1.0
    assert evaluation.evaluated_s == pytest.approx(35.4, abs=1.0)

    if not BASELINE_TRUTH.exists():
        pytest.skip("reference clip is not annotated on this checkout")

    match = evaluation.match
    assert match is not None
    assert match.f1 >= 0.90
    assert match.precision >= 0.90
    assert match.recall >= 0.90
    assert abs(match.count_error) <= 3
    assert match.mean_offset_ms is not None
    assert abs(match.mean_offset_ms) < 300.0


# ---------------------------------------------------------------------------
# fixed against personal thresholds (Aufgabe 9)
# ---------------------------------------------------------------------------

import shutil  # noqa: E402 - grouped with the tests that use it
from dataclasses import replace  # noqa: E402

import numpy as np  # noqa: E402

from blinkdetect.evaluation import (  # noqa: E402
    COMPARISON_COLUMNS,
    DEFAULT_PERSON,
    MODE_FIXED,
    MODE_PERSONAL,
    ComparisonRow,
    compare_thresholds,
    comparison_markdown,
    person_count,
    write_comparison_csv,
)
from tests.test_pipeline import ScriptedDetector  # noqa: E402

SYNTHETIC_FPS = 30.0
SYNTHETIC_SECONDS = 42.0
CLOSED_SHARE = 0.3
"""Every synthetic person closes the eye to 30 % of their own open EAR — the
same closed *shape* on three differently wide eyes."""
REOPEN_TAU_S = 0.15
"""The lid comes back up exponentially with this time constant. A real blink
reopens more slowly than it closes, and that slow tail is where a threshold
placed near the open eye loses the blink."""
CALIBRATION_GAP: tuple[float, float] = (9.0, 11.0)
"""No blink starts in here — around the end of the ten-second calibration."""
PERSONS: dict[str, float] = {"narrow": 0.22, "normal": 0.30, "wide": 0.36}
"""Open EAR of the three simulated persons."""


def blink_values(open_ear: float) -> list[float]:
    """One blink, frame by frame: three frames down, two shut, the reopen."""
    closed = CLOSED_SHARE * open_ear
    down = [open_ear - (open_ear - closed) * step / 3.0 for step in (1, 2, 3)]
    shut = [closed, closed]
    up = [closed + (open_ear - closed)
          * (1.0 - float(np.exp(-(step / SYNTHETIC_FPS) / REOPEN_TAU_S)))
          for step in range(1, 25)]
    return down + shut + up


def synthetic_person(
    open_ear: float, seed: int
) -> tuple[list[float], list[float]]:
    """`(EAR per frame, truth marks)` for one person over the whole clip.

    Blinks every ~1.3 s during the ten-second calibration, every ~2.5 s after
    it; the truth mark is the middle of the shut frames, where a person
    marking the video would press the key.
    """
    rng = np.random.default_rng(seed)
    frames = int(SYNTHETIC_SECONDS * SYNTHETIC_FPS)
    values = list(open_ear + rng.normal(0.0, 0.004, frames))
    marks: list[float] = []
    moment = 0.6
    while moment < SYNTHETIC_SECONDS - 2.0:
        first = int(round(moment * SYNTHETIC_FPS))
        for offset, value in enumerate(blink_values(open_ear)):
            if first + offset < frames:
                values[first + offset] = value + float(rng.normal(0.0, 0.002))
        marks.append((first + 3.5) / SYNTHETIC_FPS)
        moment += (1.3 if moment < 10.0 else 2.5) + float(rng.uniform(-0.2, 0.2))
        if CALIBRATION_GAP[0] <= moment < CALIBRATION_GAP[1]:
            # No blink straddles the end of the calibration: its mark would
            # be cut on one side and its detection kept on the other.
            moment = CALIBRATION_GAP[1]
    return [float(value) for value in values], marks


@pytest.fixture(scope="module")
def three_persons(
    tmp_path_factory: pytest.TempPathFactory
) -> list[ComparisonRow]:
    """`compare_thresholds` over three simulated eyes, on real clip files.

    The clip content is blank — the face comes from a scripted detector keyed
    on the frame index — but the files are real videos, so the comparison
    runs through exactly the `VideoFileSource` and media clock it runs through
    on a recording.
    """
    cv2 = pytest.importorskip("cv2")
    folder = tmp_path_factory.mktemp("persons")
    blank = folder / "blank.avi"
    writer = cv2.VideoWriter(str(blank), cv2.VideoWriter_fourcc(*"MJPG"),
                             SYNTHETIC_FPS, (640, 480))
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(int(SYNTHETIC_SECONDS * SYNTHETIC_FPS)):
        writer.write(frame)
    writer.release()

    plans: dict[str, list[float]] = {}
    truths: dict[str, GroundTruth] = {}
    clips: list[Path] = []
    for seed, (name, open_ear) in enumerate(PERSONS.items()):
        clip = folder / f"person_{name}.avi"
        shutil.copyfile(blank, clip)
        values, marks = synthetic_person(open_ear, seed)
        plans[clip.name] = values
        truths[clip.name] = GroundTruth(
            clip=clip.name, fps=SYNTHETIC_FPS, frame_count=len(values),
            blinks=tuple(marks), person=name)
        clips.append(clip)

    return compare_thresholds(
        clips, truths=truths,
        detector_factory=lambda path: ScriptedDetector(plans[path.name]))  # type: ignore[arg-type,return-value]


def _row(rows: list[ComparisonRow], person: str, mode: str) -> ComparisonRow:
    return next(row for row in rows if row.person == person and row.mode == mode)


@pytest.mark.slow
def test_the_comparison_has_a_fixed_and_a_personal_row_per_clip(
    three_persons: list[ComparisonRow]
) -> None:
    assert [(row.person, row.mode) for row in three_persons] == [
        (person, mode) for person in PERSONS
        for mode in (MODE_FIXED, MODE_PERSONAL)]
    assert all(row.persons == 3 for row in three_persons)
    assert person_count(three_persons) == 3


@pytest.mark.slow
def test_both_modes_are_scored_over_the_same_span(
    three_persons: list[ComparisonRow]
) -> None:
    """Cut the calibration window out of *both* runs, or the comparison
    favours the fixed one, which would otherwise score ten more seconds."""
    for person in PERSONS:
        fixed = _row(three_persons, person, MODE_FIXED)
        personal = _row(three_persons, person, MODE_PERSONAL)
        assert fixed.evaluated_s == pytest.approx(personal.evaluated_s)
        assert fixed.true_positives + fixed.false_negatives == (
            personal.true_positives + personal.false_negatives)


@pytest.mark.slow
def test_the_fixed_threshold_fails_the_narrow_eye_and_the_personal_one_does_not(
    three_persons: list[ComparisonRow]
) -> None:
    """The direction, not a magic number: the literature `t_open` (0.21) sits
    next to the narrow eye's open EAR (0.22), so its slow reopen crosses it so
    late that blinks are classified as long closures — recall drops. The
    personal pair sits at the same *fraction* of every person's own range."""
    narrow_fixed = _row(three_persons, "narrow", MODE_FIXED)
    narrow_personal = _row(three_persons, "narrow", MODE_PERSONAL)
    wide_fixed = _row(three_persons, "wide", MODE_FIXED)
    wide_personal = _row(three_persons, "wide", MODE_PERSONAL)
    assert (narrow_fixed.recall < narrow_personal.recall
            or wide_fixed.false_positives > wide_personal.false_positives)
    assert narrow_fixed.recall < narrow_personal.recall


@pytest.mark.slow
def test_the_personal_thresholds_work_for_every_simulated_person(
    three_persons: list[ComparisonRow]
) -> None:
    for person in PERSONS:
        personal = _row(three_persons, person, MODE_PERSONAL)
        assert personal.recall >= 0.9, person
        assert personal.false_positives == 0, person


def test_a_truth_file_without_a_person_is_the_default_person() -> None:
    truth = GroundTruth.from_dict({"blinks": [1.0]})
    assert truth.person == DEFAULT_PERSON == "P1"
    assert "person" not in truth.to_dict()
    named = GroundTruth.from_dict({"blinks": [1.0], "person": "P2"})
    assert named.person == "P2" and named.to_dict()["person"] == "P2"


def test_a_clip_without_an_annotation_is_not_compared(tmp_path: Path) -> None:
    assert compare_thresholds([tmp_path / "nothing.mp4"]) == []


def _fake_rows() -> list[ComparisonRow]:
    base = ComparisonRow(clip="normal.mp4", condition="normal", person="P1",
                         mode=MODE_FIXED, true_positives=40, false_positives=1,
                         false_negatives=2, precision=0.976, recall=0.952,
                         f1=0.964, evaluated_s=35.5, persons=1)
    return [base, replace(base, mode=MODE_PERSONAL, false_negatives=1,
                          recall=0.976, f1=0.976)]


@pytest.mark.parametrize("t", [Translator("de"), Translator("en")],
                         ids=["de", "en"])
def test_the_comparison_table_is_written_in_the_session_language(
    tmp_path: Path, t: Translator
) -> None:
    target = write_comparison_csv(tmp_path / "comparison.csv", _fake_rows(), t)
    raw = target.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    lines = raw.decode("utf-8-sig").splitlines()
    assert lines[0].split(";") == [t(column.key) for column in COMPARISON_COLUMNS]
    assert t("compare.mode_fixed") in lines[1]
    assert t("compare.mode_personal") in lines[2]
    assert all(len(line.split(";")) == len(COMPARISON_COLUMNS) for line in lines)


def test_the_comparison_carries_its_person_count() -> None:
    table = comparison_markdown(_fake_rows(), Translator("en"))
    assert "| Persons |" in table.splitlines()[0]
    assert table.splitlines()[2].endswith("| 1 |")


@pytest.mark.parametrize("key", sorted({column.key for column in COMPARISON_COLUMNS}
                                       | {"compare.mode_fixed",
                                          "compare.mode_personal"}))
@pytest.mark.parametrize("lang", LANGUAGES)
def test_no_comparison_cell_text_contains_a_field_separator(
    key: str, lang: str
) -> None:
    assert ";" not in MESSAGES[key][lang] and '"' not in MESSAGES[key][lang]
