"""Interval annotation key toggles, preservation and unfinished EOF errors."""
import importlib.util
from pathlib import Path

import pytest

from blinkdetect.evaluation import GroundTruth

spec = importlib.util.spec_from_file_location('annotate', Path(__file__).parents[1] / 'tools/annotate.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize('key,name', [('l', 'long_closures'), ('y', 'yawns'), ('h', 'head_drops')])
def test_interval_keys_and_open_interval_error(key, name):
    marks = module.IntervalAnnotation()
    assert marks.key(ord(key), 1)
    with pytest.raises(ValueError, match='Unfinished'):
        marks.finish()
    assert marks.key(ord(key), 3)
    assert marks.finish()[name] == ((1, 3),)
    marks.undo()
    with pytest.raises(ValueError):
        marks.finish()
    marks.undo()
    assert marks.finish()[name] == ()


def test_existing_v2_intervals_preserved():
    truth = GroundTruth('x.mp4', 30, 120, (), version=2, yawns=((1, 3),))
    assert module.IntervalAnnotation(truth).finish()['yawns'] == ((1, 3),)
