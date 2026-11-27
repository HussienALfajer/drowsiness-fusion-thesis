"""PLAN-11 interval truth, emission latency and bilingual evaluation artifacts."""
import importlib.util
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from blinkdetect.blink import BlinkEvent
from blinkdetect.evaluation import (
    GroundTruth, TruthError, evaluate_event_stream, match_intervals, read_truth,
    render_summary_png, write_evaluation_csv, write_truth, run_event_evaluation,
)
from blinkdetect.fatigue import FatigueLevel, FatigueResult
from blinkdetect.i18n import Translator
from blinkdetect.pipeline import initial_metrics
from blinkdetect.recorder import EXCEL_DE, STANDARD
from blinkdetect.yawn import YawnEvent


def test_robustness_verdict_bounds_and_unscorable_cells():
    from blinkdetect.evaluation import RobustnessEvaluation, robustness_table

    events = tuple(synthetic_rows())
    events = tuple(replace(row, fp=0, f1=0.9) for row in events)
    row = RobustnessEvaluation("x.mp4", "normal", .944, .02, .22, .02, True,
                               .4, .3, .1, -25, 10, -30, 30, .15, events, "observed")
    assert row.verdict_key == "robust.reliable"
    assert replace(row, events=(replace(events[0], f1=.749),) + events[1:]).verdict_key == "robust.unreliable"
    assert replace(row, eye_state_works=False).verdict_key == "robust.limited"
    false_yawn = events[:2] + (replace(events[2], fp=1),) + events[3:]
    assert replace(row, events=false_yawn).verdict_key == "robust.limited"
    assert replace(row, events=false_yawn, false_alarm_red=True).verdict_key == "robust.unreliable"
    unscorable = replace(row, score_available=False)
    table = robustness_table([row, unscorable], Translator("en"), STANDARD)
    assert table[1][2] == "94.400"
    assert len(table[0]) == len(table[1]) == len(table[2])
    assert all(cell == "" for cell in table[2][15:39])


@pytest.mark.parametrize('calibrated', [True, False])
def test_robustness_frame_shares_include_calibration(tmp_path, monkeypatch, calibrated):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import blinkdetect.evaluation as evaluation

    clip = tmp_path / 'normal.mp4'
    write_truth(GroundTruth(clip.name, 30, 4, (), version=2), clip.with_suffix('.truth.json'))
    base = initial_metrics()
    metrics = iter([
        replace(base, timestamp=0, calibrating=True, bridged=True),
        replace(base, timestamp=1, calibrating=True, face_detected=True, pose_valid=True),
        replace(base, timestamp=2, face_detected=True, pose_valid=True, ear_mean=.3),
        replace(base, timestamp=3, face_detected=True, pose_valid=False, ear_mean=.28),
    ])
    frames = iter(range(4))
    source = SimpleNamespace(frame_count=4, container_fps=30, read=lambda: next(frames, None))
    pipeline = SimpleNamespace(start_calibration=lambda: None, process=lambda _: next(metrics),
                               thresholds=SimpleNamespace(ear_open=.3, ear_closed=.1, calibrated=calibrated),
                               threshold_set=SimpleNamespace(value=lambda _: .32))
    monkeypatch.setattr(evaluation, 'VideoFileSource', SimpleNamespace(open=lambda _: nullcontext(source)))
    monkeypatch.setattr(evaluation, 'BlinkPipeline', lambda _: nullcontext(pipeline))
    monkeypatch.setattr(evaluation, 'frame_clock', lambda _: None)
    monkeypatch.setattr(evaluation, 'stamp', lambda raw, _: raw)
    row, = evaluation.run_robustness([clip])
    assert row.detection_rate == .75
    assert row.bridged_share == .25
    assert row.pose_invalid_share == .25
    assert row.open_std == pytest.approx(.01)
    assert row.separation == (pytest.approx(.2) if calibrated else None)
    assert row.eye_state_works == calibrated


def test_v1_unchanged_and_v2_roundtrip(tmp_path):
    v1 = GroundTruth("x.mp4", 30, 120, (1.2,))
    assert "yawns" not in v1.to_dict()
    assert GroundTruth.from_dict(v1.to_dict()) == v1
    v2 = replace(v1, version=2, sequence="A", person="P2", long_closures=((2.0, 3.0),),
                 yawns=((4.0, 5.0),), head_drops=((6.0, 9.0),))
    assert read_truth(write_truth(v2, tmp_path / "truth.json")) == v2


@pytest.mark.parametrize("interval", [[[2]], [[3, 2]], [[0, float('nan')]], [[-1, 2]]])
def test_invalid_intervals(interval):
    with pytest.raises(TruthError):
        GroundTruth.from_dict({"blinks": [], "version": 2, "yawns": interval})


@pytest.mark.parametrize("truth,hits,tp,fp,fn", [
    ([(1, 3)], [(2, 4)], 1, 0, 0), ([(1, 2)], [(2.5, 3)], 1, 0, 0),
    ([(1, 2)], [(2.5001, 3)], 0, 1, 1),
    ([(1, 3)], [(1, 2), (2, 3)], 1, 1, 0),
    ([(1, 2), (3, 4)], [(1, 4)], 1, 0, 1),
])
def test_interval_matching(truth, hits, tp, fp, fn):
    result = match_intervals(truth, hits)
    assert (result.true_positives, len(result.false_positives), len(result.false_negatives)) == (tp, fp, fn)


def synthetic_rows():
    truth = GroundTruth("seq_C.mp4", 30, 8, (1.2,), version=2, sequence="C",
                        long_closures=((3, 5),), yawns=((6, 8),))
    base = initial_metrics()
    metrics = [replace(base, timestamp=0),
               replace(base, timestamp=1.5, blink_event=BlinkEvent(1, 1.4, 400, 0.05, True)),
               replace(base, timestamp=4, long_closure_warning=True),
               replace(base, timestamp=4.5, long_closure_warning=True),
               replace(base, timestamp=5.1, blink_event=BlinkEvent(3, 5, 2000, 0.05, False)),
               replace(base, timestamp=8.3, yawn_event=YawnEvent(6, 8, 2000, 0.5),
                       fatigue=FatigueResult(75, FatigueLevel.RED)),
               replace(base, timestamp=9, fatigue=FatigueResult(75, FatigueLevel.RED))]
    return evaluate_event_stream(truth, metrics, 0.5)


def test_latency_after_end_warning_throughput_and_level_time():
    rows = {r.event_type: r for r in synthetic_rows()}
    blink, closure, yawn = rows['blink'], rows['long_closure'], rows['yawn']
    assert blink.mean_latency_s == pytest.approx(0.3)
    assert blink.latency_after_end_s is None  # point truth contains no true end
    assert closure.mean_latency_s == pytest.approx(2.1)
    assert closure.latency_after_end_s == pytest.approx(0.1)
    assert closure.warning_latency_s == 1
    assert yawn.mean_latency_s == pytest.approx(2.3)
    assert yawn.latency_after_end_s == pytest.approx(0.3)
    assert yawn.processing_fps == 14 and yawn.recording_fps == 30
    assert yawn.max_fatigue_index == 75
    assert yawn.red_s == pytest.approx(0.7)
    assert sum([yawn.red_s, yawn.green_s, yawn.yellow_s, yawn.unknown_s]) == 9


@pytest.mark.parametrize('lang', ['de', 'en'])
@pytest.mark.parametrize('dialect', [EXCEL_DE, STANDARD], ids=lambda d: d.name)
def test_csv_and_png(tmp_path, lang, dialect):
    rows = synthetic_rows()
    t = Translator(lang)
    csv = write_evaluation_csv(rows, tmp_path / 'evaluation.csv', t, dialect)
    text = csv.read_text(encoding=dialect.encoding)
    assert t('eventeval.processing_fps') in text
    assert t('eventeval.recording_fps') in text
    assert ('2,100' if dialect == EXCEL_DE else '2.100') in text
    png = render_summary_png(rows, tmp_path / 'evaluation.png', t)
    with Image.open(png) as image:
        assert image.width == 1000 and image.height > 200
        assert len(image.getcolors(image.width * image.height)) > 4


def test_step13_empty_directory(tmp_path):
    result = subprocess.run([sys.executable, 'scripts/step13_evaluation.py', '--dir', str(tmp_path), '--lang', 'en'],
                            capture_output=True, text=True, encoding='utf-8', timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'A, B, C, D, E' in result.stdout
    assert Translator('en')('eventeval.empty') in result.stdout


def test_real_event_runner_decodes_short_clip(tmp_path):
    import cv2
    import numpy as np
    clip = tmp_path / 'seq_A.mp4'
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*'mp4v'), 30, (64, 48))
    for _ in range(4):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    write_truth(GroundTruth(clip.name, 30, 4, (), version=2, sequence='A'), clip.with_suffix('.truth.json'))
    rows = run_event_evaluation([clip])
    assert len(rows) == 4
    assert all(r.processing_fps > 0 and r.recording_fps == 30 for r in rows)
