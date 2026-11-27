"""Synthetic evidence streams exercise availability, timing and level rules."""
from dataclasses import replace

import pytest

from blinkdetect.blink import BlinkEvent
from blinkdetect.config import FatigueSettings
from blinkdetect.errors import LocalizedError
from blinkdetect.fatigue import FEATURES, FatigueLevel, FatigueScorer, FeatureScore, FeatureWindow
from blinkdetect.perclos import PerclosResult
from blinkdetect.pipeline import initial_metrics
from blinkdetect.pose import HeadPose


def components(severe=(), unavailable=(), cfg=None):
    cfg = cfg or FatigueSettings()
    return tuple(FeatureScore(name, getattr(cfg, name + ("_severe" if name in severe else "_normal")),
                              float(name in severe), getattr(cfg, name + "_weight"),
                              name not in unavailable and getattr(cfg, name + "_weight") > 0)
                 for name in FEATURES)


@pytest.mark.parametrize("severe,index,level", [
    ((), 0, FatigueLevel.GREEN), (FEATURES, 100, FatigueLevel.RED),
    (("perclos",), 30, FatigueLevel.GREEN),
    (("perclos", "long_closure"), 50, FatigueLevel.YELLOW),
])
def test_anchors_and_shares(severe, index, level):
    result = FatigueScorer().score(components(severe))
    assert result.index == index
    assert result.level is level


def test_missing_features_leave_both_sums():
    scorer = FatigueScorer()
    result = scorer.score(components(("perclos",), ("long_closure",)))
    assert result.index == 37.5
    result = scorer.score(components(FEATURES, ("perclos", "long_closure", "blink_duration")))
    assert result.index is None and result.level is FatigueLevel.UNKNOWN
    assert scorer.score(components(), warmed_up=False).index is None


@pytest.mark.parametrize('name', FEATURES)
def test_each_single_severe_feature_is_its_default_share(name):
    result = FatigueScorer().score(components((name,)))
    assert result.index == getattr(FatigueSettings(), name + '_weight')


@pytest.mark.parametrize('severe,expected', [(False, 0), (True, 100)])
def test_complete_stream_at_all_anchors(severe, expected):
    from blinkdetect.head_posture import HeadDropEvent
    from blinkdetect.yawn import YawnEvent
    scorer = FatigueScorer()
    base = replace(initial_metrics(), frame_valid=True, face_detected=True, calibrated=True,
                   mar=.01, pose=HeadPose(0, 0, 0, True), blinks_per_minute=35 if severe else 20,
                   perclos=PerclosResult(15 if severe else 7.5, 60, 1, 1, 1, 1, True))
    for now in range(41):
        duration = 400 if severe else 150
        blink = BlinkEvent(now - duration / 1000, now, duration, .05, True) if now in (1, 2, 3) else None
        if severe and now in (10, 15, 20):
            blink = BlinkEvent(now - 1, now, 1000, .05, False)
        yawn = YawnEvent(now - 2, now, 2000, .5) if severe and now in (10, 15, 20) else None
        drop = HeadDropEvent(now - 2, now, 2000, 20) if severe and now in (10, 20) else None
        result = scorer.update(replace(base, timestamp=now, blink_event=blink, yawn_event=yawn, head_drop_event=drop))
    assert result.index == expected
    assert result.level is (FatigueLevel.RED if severe else FatigueLevel.GREEN)


def test_override_is_immediate_even_without_coverage_and_transient():
    scorer = FatigueScorer()
    result = scorer.score(components(), warmed_up=False, long_closure_warning=True)
    assert result.level is FatigueLevel.RED
    assert result.index is None and result.override == "long_closure"
    assert scorer.score(components()).level is FatigueLevel.GREEN


def test_downward_hysteresis_and_immediate_escalation():
    scorer = FatigueScorer()
    def at(index):
        return scorer.score(tuple(replace(c, sub_score=index / 100) for c in components()))
    assert at(29).level is FatigueLevel.GREEN
    assert at(32).level is FatigueLevel.YELLOW
    assert all(at(i).level is FatigueLevel.YELLOW for i in [29, 32, 29, 32])
    assert at(26).level is FatigueLevel.GREEN
    assert at(61).level is FatigueLevel.RED
    assert at(58).level is FatigueLevel.RED
    assert at(56).level is FatigueLevel.YELLOW


def test_zero_weights_and_invalid_weights():
    with pytest.raises(LocalizedError):
        FatigueScorer(replace(FatigueSettings(), **{n + "_weight": 0 for n in FEATURES}))
    with pytest.raises(LocalizedError):
        FatigueScorer(replace(FatigueSettings(), perclos_weight=-1))
    cfg = replace(FatigueSettings(), perclos_weight=0)
    result = FatigueScorer(cfg).score(components(("perclos",), cfg=cfg))
    assert result.index == 0


def stream(fps, seconds=60, valid=lambda t: True):
    base = replace(initial_metrics(), calibrated=True, calibrating=False,
                   face_detected=True, mar=0.01, pose=HeadPose(0, 0, 0, True),
                   perclos=PerclosResult(15, 60, 1, 1, 1, 1, True), blinks_per_minute=35)
    event_frames = {fps, fps * 2, fps * 3}
    for i in range(fps * seconds + 1):
        now = i / fps
        event = BlinkEvent(now - 0.4, now, 400, 0.05, True) if i in event_frames else None
        yield replace(base, timestamp=now, frame_valid=valid(now), blink_event=event)


def test_timestamp_windows_agree_at_12_and_30_fps():
    results = []
    for fps in [12, 30]:
        scorer = FatigueScorer()
        for m in stream(fps):
            result = scorer.update(m)
            if m.timestamp < 30:
                assert result.index is None
        results.append(result)
    assert results[0].index == pytest.approx(results[1].index)
    assert results[0].index == 55


def test_time_coverage_excludes_eye_features_but_keeps_mouth_and_pose():
    scorer = FatigueScorer(replace(FatigueSettings(), warmup_s=0))
    for m in stream(12, valid=lambda t: t < 20):
        result = scorer.update(m)
    available = {c.name for c in result.components if c.available}
    assert available == {"yawn", "head_drop"}
    assert result.index is None


def test_weight_rebuild_retains_event_windows():
    scorer = FatigueScorer()
    for m in stream(12, seconds=40):
        scorer.update(m)
    rebuilt = FatigueScorer(replace(scorer.settings, perclos_weight=0), scorer.window)
    assert rebuilt.window is scorer.window
    assert len(rebuilt.window.events["blink"]) == 3
    assert rebuilt.update(replace(m, timestamp=41, blink_event=None)).index == pytest.approx(100 * 25 / 70)


def test_clipped_window_coverage_uses_previous_validity():
    window = FeatureWindow()
    base = initial_metrics()
    for t, valid in [(0, True), (10, False), (30, True), (40, True)]:
        window.add(replace(base, timestamp=t, frame_valid=valid), 60)
    assert window.coverage(40, 30) == pytest.approx(1 / 3)
