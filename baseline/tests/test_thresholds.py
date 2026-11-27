"""The threshold set: automatic values, manual overrides, and the four rules.

Pure tests on `ThresholdSet` first — precedence, refusal, recalibration — then
the same rules observed through the pipeline, which is where a rule that
holds on the value object could still be broken by whoever applies it: the
baseline tracker must stop moving an overridden pair, the blink machine must
decide on the typed value, and a recalibration must not wipe what was typed.
The pipeline tests drive the scripted face of `tests/test_pipeline.py`.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from blinkdetect.errors import LocalizedError
from blinkdetect.i18n import LANGUAGES, MESSAGES
from blinkdetect.thresholds import (
    ThresholdError,
    ThresholdName,
    ThresholdSet,
    ThresholdSource,
    ThresholdValue,
)
from tests.test_pipeline import (
    CLOSED_EAR,
    FPS,
    OPEN_EAR,
    build,
    calibration_plan,
    drive,
    segments,
)
from blinkdetect.calibration import Thresholds

AUTO = {
    ThresholdName.T_CLOSE: 0.170,
    ThresholdName.T_OPEN: 0.210,
    ThresholdName.PERCLOS_CLOSED: 0.140,
    ThresholdName.YAWN_MAR: 0.320,
    ThresholdName.LONG_CLOSURE_WARN_MS: 1000.0,
    ThresholdName.HEAD_DROP_DEG: 15.0,
}


@pytest.fixture()
def thresholds() -> ThresholdSet:
    return ThresholdSet.from_auto(AUTO)


# ---------------------------------------------------------------------------
# precedence
# ---------------------------------------------------------------------------

def test_every_name_is_present_once_and_in_panel_order(
    thresholds: ThresholdSet
) -> None:
    assert list(thresholds) == list(ThresholdName)
    assert len(list(ThresholdName)) == 6


def test_without_an_override_the_automatic_value_is_in_force(
    thresholds: ThresholdSet
) -> None:
    for name, value in AUTO.items():
        assert thresholds.value(name) == value
        assert thresholds.manual(name) is None
        assert thresholds.source(name) is ThresholdSource.AUTO


def test_an_override_wins(thresholds: ThresholdSet) -> None:
    edited = thresholds.with_override(ThresholdName.T_CLOSE, 0.150)
    assert edited.value(ThresholdName.T_CLOSE) == 0.150
    assert edited.auto(ThresholdName.T_CLOSE) == AUTO[ThresholdName.T_CLOSE]
    assert edited.source(ThresholdName.T_CLOSE) is ThresholdSource.MANUAL
    # Nothing else moved.
    for name in ThresholdName:
        if name is not ThresholdName.T_CLOSE:
            assert edited.value(name) == AUTO[name]


def test_clearing_an_override_restores_the_automatic_value(
    thresholds: ThresholdSet
) -> None:
    edited = thresholds.with_override(ThresholdName.YAWN_MAR, 0.4)
    restored = edited.without_override(ThresholdName.YAWN_MAR)
    assert restored.value(ThresholdName.YAWN_MAR) == AUTO[ThresholdName.YAWN_MAR]
    assert restored.source(ThresholdName.YAWN_MAR) is ThresholdSource.AUTO
    assert restored == thresholds


def test_a_fallback_is_tagged_as_such_until_it_is_overridden() -> None:
    flagged = ThresholdSet.from_auto(AUTO, {ThresholdName.YAWN_MAR: True})
    assert flagged.source(ThresholdName.YAWN_MAR) is ThresholdSource.FALLBACK
    edited = flagged.with_override(ThresholdName.YAWN_MAR, 0.4)
    assert edited.source(ThresholdName.YAWN_MAR) is ThresholdSource.MANUAL


@pytest.mark.parametrize('edits,clear', [
    ([(ThresholdName.T_OPEN, .5), (ThresholdName.T_CLOSE, .4)], ThresholdName.T_OPEN),
    ([(ThresholdName.T_CLOSE, .05), (ThresholdName.T_OPEN, .1)], ThresholdName.T_CLOSE),
])
def test_auto_restore_cannot_invert_the_other_manual_eye_value(thresholds, edits, clear):
    edited = thresholds
    for name, value in edits:
        edited = edited.with_override(name, value)
    before = edited
    with pytest.raises(ThresholdError) as caught:
        edited.without_override(clear)
    assert caught.value.key == 'threshold.hysteresis'
    assert edited == before


def test_the_set_is_immutable(thresholds: ThresholdSet) -> None:
    with pytest.raises(FrozenInstanceError):
        thresholds.entries = ()  # type: ignore[misc]
    entry = thresholds[ThresholdName.T_OPEN]
    with pytest.raises(FrozenInstanceError):
        entry.manual = 0.3  # type: ignore[misc]
    thresholds.with_override(ThresholdName.T_OPEN, 0.3)
    assert thresholds.manual(ThresholdName.T_OPEN) is None


def test_a_set_missing_a_name_is_rejected() -> None:
    with pytest.raises(ValueError):
        ThresholdSet(((ThresholdName.T_CLOSE, ThresholdValue(0.1)),))


# ---------------------------------------------------------------------------
# refusal
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("name", "value"), [
    (ThresholdName.T_OPEN, 0.170),     # equal to T_CLOSE
    (ThresholdName.T_OPEN, 0.100),     # below it
    (ThresholdName.T_CLOSE, 0.210),    # equal to T_OPEN
    (ThresholdName.T_CLOSE, 0.300),    # above it
])
def test_an_override_that_breaks_the_hysteresis_is_refused(
    thresholds: ThresholdSet, name: ThresholdName, value: float
) -> None:
    """Refused with a translatable key — not clamped to something nobody typed."""
    with pytest.raises(ThresholdError) as caught:
        thresholds.with_override(name, value)
    assert caught.value.key == "threshold.hysteresis"
    assert isinstance(caught.value, LocalizedError)


def test_the_refusal_names_both_values(thresholds: ThresholdSet) -> None:
    with pytest.raises(ThresholdError) as caught:
        thresholds.with_override(ThresholdName.T_OPEN, 0.1)
    assert caught.value.params == {"t_close": "0.170", "t_open": "0.100"}


def test_the_refusal_judges_against_the_partners_manual_value(
    thresholds: ThresholdSet
) -> None:
    """With `T_OPEN` typed in at 0.19, a `T_CLOSE` of 0.20 is refused even
    though it lies below the automatic `T_OPEN` of 0.21."""
    edited = thresholds.with_override(ThresholdName.T_OPEN, 0.19)
    with pytest.raises(ThresholdError):
        edited.with_override(ThresholdName.T_CLOSE, 0.20)


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), "abc"])
def test_a_value_that_is_not_a_positive_number_is_refused(
    thresholds: ThresholdSet, value: object
) -> None:
    with pytest.raises(ThresholdError) as caught:
        thresholds.with_override(ThresholdName.YAWN_MAR, value)  # type: ignore[arg-type]
    assert caught.value.key == "threshold.invalid"


# ---------------------------------------------------------------------------
# recalibration
# ---------------------------------------------------------------------------

def test_new_automatic_values_keep_the_manual_ones(thresholds: ThresholdSet) -> None:
    edited = thresholds.with_override(ThresholdName.T_CLOSE, 0.150)
    recalibrated = edited.with_auto({ThresholdName.T_CLOSE: 0.160,
                                     ThresholdName.T_OPEN: 0.230})
    assert recalibrated.manual(ThresholdName.T_CLOSE) == 0.150
    assert recalibrated.auto(ThresholdName.T_CLOSE) == 0.160
    assert recalibrated.value(ThresholdName.T_CLOSE) == 0.150
    assert recalibrated.auto(ThresholdName.T_OPEN) == 0.230


@pytest.mark.parametrize('manual,value,auto', [
    (ThresholdName.T_CLOSE, .2, {ThresholdName.T_CLOSE: .14, ThresholdName.T_OPEN: .18}),
    (ThresholdName.T_OPEN, .18, {ThresholdName.T_CLOSE: .2, ThresholdName.T_OPEN: .25}),
])
def test_new_automatic_values_that_would_invert_the_pair_drop_its_manual_half(
    thresholds: ThresholdSet, manual, value, auto
) -> None:
    """The one case a manual value is not kept: a manual `T_CLOSE` of 0.20
    against a new automatic `T_OPEN` of 0.18 would leave the blink machine
    without hysteresis."""
    edited = thresholds.with_override(manual, value)
    recalibrated = edited.with_auto(auto)
    assert recalibrated.manual(manual) is None
    assert recalibrated.value(ThresholdName.T_OPEN) > recalibrated.value(
        ThresholdName.T_CLOSE)


def test_the_eye_pair_is_frozen_while_either_half_is_manual(
    thresholds: ThresholdSet
) -> None:
    assert not thresholds.eyes_frozen
    assert thresholds.with_override(ThresholdName.T_OPEN, 0.25).eyes_frozen
    assert thresholds.with_override(ThresholdName.T_CLOSE, 0.15).eyes_frozen
    assert not thresholds.with_override(ThresholdName.YAWN_MAR, 0.4).eyes_frozen


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------

def test_only_typed_in_values_are_listed_as_overrides(
    thresholds: ThresholdSet
) -> None:
    edited = thresholds.with_override(ThresholdName.HEAD_DROP_DEG, 20.0)
    assert edited.overrides() == {"head_drop_deg": {"auto": 15.0, "manual": 20.0}}
    assert thresholds.overrides() == {}


def test_the_full_export_names_value_auto_manual_and_source(
    thresholds: ThresholdSet
) -> None:
    exported = thresholds.with_override(ThresholdName.T_CLOSE, 0.15).to_dict()
    assert set(exported) == {name.value for name in ThresholdName}
    assert exported["t_close"] == {
        "value": 0.15, "auto": 0.17, "manual": 0.15, "source": "manual"}


@pytest.mark.parametrize("name", list(ThresholdName))
def test_every_threshold_has_a_label_in_both_languages(name: ThresholdName) -> None:
    assert all(MESSAGES[name.label_key].get(lang) for lang in LANGUAGES)


@pytest.mark.parametrize("source", list(ThresholdSource))
def test_every_source_tag_exists_in_both_languages(source: ThresholdSource) -> None:
    assert all(MESSAGES[source.message_key].get(lang) for lang in LANGUAGES)


def test_ratios_have_three_decimals_and_ms_and_degrees_none() -> None:
    assert ThresholdName.T_CLOSE.decimals == 3
    assert ThresholdName.YAWN_MAR.decimals == 3
    assert ThresholdName.LONG_CLOSURE_WARN_MS.decimals == 0
    assert ThresholdName.HEAD_DROP_DEG.decimals == 0


# ---------------------------------------------------------------------------
# the same rules, through the pipeline
# ---------------------------------------------------------------------------

CALIBRATED = Thresholds(ear_open=OPEN_EAR, ear_closed=CLOSED_EAR)
DRIFTED_EAR = 0.24


def test_the_pipeline_decides_on_an_overridden_t_close() -> None:
    """A dip to 0.17 is not a closure under the automatic `t_close` (0.1635)
    of these modes… and is one under a typed-in 0.18 with `t_open` at 0.2."""
    dip = segments([(OPEN_EAR, 1000.0), (0.17, 200.0), (OPEN_EAR, 1000.0)])
    plain = build(dip, thresholds=CALIBRATED)
    assert drive(plain, dip)[-1].blink_count == 0

    edited = build(dip, thresholds=CALIBRATED)
    edited.set_override(ThresholdName.T_OPEN, 0.20)
    edited.set_override(ThresholdName.T_CLOSE, 0.18)
    assert edited.blink_thresholds.t_close == 0.18
    assert drive(edited, dip)[-1].blink_count == 1


def test_an_override_freezes_the_baseline_tracker() -> None:
    """Twenty seconds of a narrowed eye move an automatic pair (see
    `test_pipeline.py`) and must not move a typed-in one."""
    pipeline = build([DRIFTED_EAR], thresholds=CALIBRATED)
    pipeline.set_override(ThresholdName.T_CLOSE, 0.15)
    drive(pipeline, [DRIFTED_EAR] * int(20 * FPS))
    assert pipeline.blink_thresholds.ear_open == CALIBRATED.ear_open
    assert pipeline.blink_thresholds.t_close == 0.15
    assert pipeline.blink_thresholds.t_open == CALIBRATED.t_open


def test_clearing_the_override_lets_the_tracker_move_again() -> None:
    pipeline = build([DRIFTED_EAR], thresholds=CALIBRATED)
    pipeline.set_override(ThresholdName.T_CLOSE, 0.15)
    drive(pipeline, [DRIFTED_EAR] * int(5 * FPS))
    pipeline.clear_override(ThresholdName.T_CLOSE)
    drive(pipeline, [DRIFTED_EAR] * int(20 * FPS), start=5.0)
    assert pipeline.blink_thresholds.ear_open == pytest.approx(DRIFTED_EAR, abs=1e-3)
    assert pipeline.threshold_set.source(ThresholdName.T_CLOSE) is (
        ThresholdSource.AUTO)


def test_a_refused_override_changes_nothing_in_the_pipeline() -> None:
    pipeline = build([OPEN_EAR], thresholds=CALIBRATED)
    before = pipeline.threshold_set
    with pytest.raises(ThresholdError):
        pipeline.set_override(ThresholdName.T_OPEN, 0.05)
    assert pipeline.threshold_set is before


def test_a_refused_auto_restore_changes_nothing_in_the_pipeline() -> None:
    pipeline = build([OPEN_EAR], thresholds=CALIBRATED)
    pipeline.set_override(ThresholdName.T_OPEN, .5)
    pipeline.set_override(ThresholdName.T_CLOSE, .4)
    before = pipeline.threshold_set
    with pytest.raises(ThresholdError):
        pipeline.clear_override(ThresholdName.T_OPEN)
    assert pipeline.threshold_set is before
    assert pipeline.blink_thresholds.t_close == .4
    assert pipeline.blink_thresholds.t_open == .5


def test_a_recalibration_keeps_the_manual_value_and_replaces_the_automatic_one(
) -> None:
    plan = calibration_plan(seconds=19.0)
    pipeline = build(plan)
    pipeline.set_override(ThresholdName.YAWN_MAR, 0.45)
    pipeline.set_override(ThresholdName.T_OPEN, 0.26)
    automatic_before = pipeline.threshold_set.auto(ThresholdName.T_OPEN)
    pipeline.start_calibration()
    drive(pipeline, plan)
    after = pipeline.threshold_set
    assert pipeline.thresholds.calibrated
    assert after.manual(ThresholdName.YAWN_MAR) == 0.45
    assert after.manual(ThresholdName.T_OPEN) == 0.26
    assert after.auto(ThresholdName.T_OPEN) != automatic_before
    assert pipeline.blink_thresholds.t_open == 0.26


def test_the_warning_limit_and_the_head_drop_angle_reach_their_machines() -> None:
    pipeline = build([OPEN_EAR])
    pipeline.set_override(ThresholdName.LONG_CLOSURE_WARN_MS, 600.0)
    pipeline.set_override(ThresholdName.HEAD_DROP_DEG, 22.0)
    closure = segments([(OPEN_EAR, 500.0), (CLOSED_EAR, 800.0), (OPEN_EAR, 500.0)])
    pipeline = build(closure, thresholds=CALIBRATED)
    pipeline.set_override(ThresholdName.LONG_CLOSURE_WARN_MS, 600.0)
    metrics = drive(pipeline, closure)
    assert any(item.long_closure_warning for item in metrics)
    assert pipeline._drops.threshold_deg == 15.0  # noqa: SLF001 - untouched here
    pipeline.set_override(ThresholdName.HEAD_DROP_DEG, 22.0)
    assert pipeline._drops.threshold_deg == 22.0  # noqa: SLF001


def test_a_perclos_override_is_the_criterion_for_perclos() -> None:
    """An eye held at 0.14 is open for P80 on these modes (openness 0.24 >
    0.20) and closed under a typed-in `PERCLOS_CLOSED` of 0.15."""
    plan = [0.14] * int(5 * FPS)
    plain = build(plan, thresholds=CALIBRATED)
    assert drive(plain, plan)[-1].perclos.percent == pytest.approx(0.0)
    edited = build(plan, thresholds=CALIBRATED)
    edited.set_override(ThresholdName.PERCLOS_CLOSED, 0.15)
    assert drive(edited, plan)[-1].perclos.percent == pytest.approx(100.0)
