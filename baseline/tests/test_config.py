"""Settings tree: defaults, JSON round trip, and tolerance for bad files.

The defaults are asserted literally. That looks redundant next to `config.py`
until someone "cleans up" a threshold — this file is what turns that into a
failing test instead of a prototype that quietly stops matching its own
documentation.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from blinkdetect.config import (
    DEFAULT_SETTINGS_PATH,
    BlinkSettings,
    CameraSettings,
    CsvSettings,
    PerclosSettings,
    PoseSettings,
    Settings,
    SignalSettings,
    UiSettings,
)
from blinkdetect.errors import ConfigError, LocalizedError
from blinkdetect.i18n import Translator


def test_camera_defaults() -> None:
    camera = CameraSettings()
    assert (camera.index, camera.width, camera.height) == (0, 640, 480)
    assert camera.backends == ("MSMF", "DSHOW")


def test_msmf_is_preferred_over_dshow() -> None:
    """Measured: MSMF 29.7 FPS, DSHOW 19.9 FPS (CLAUDE.md, Measured facts). The
    order is the decision, so the order is what gets asserted."""
    assert CameraSettings().backends[0] == "MSMF"


def test_signal_defaults() -> None:
    signal = SignalSettings()
    assert signal.median_window == 3
    assert signal.calibration_seconds == 10.0
    assert signal.min_separation == 0.08
    assert signal.t_close_factor == 0.35
    assert signal.t_open_factor == 0.55
    assert signal.perclos_closed_factor == 0.20


def test_hysteresis_thresholds_are_ordered() -> None:
    """T_open above T_close is what stops the counter chattering; a swap would
    make the state machine oscillate at the threshold."""
    signal = SignalSettings()
    assert signal.t_open_factor > signal.t_close_factor


def test_median_window_stays_at_three() -> None:
    """Anything longer eats the short blinks this prototype has to catch."""
    assert SignalSettings().median_window == 3


def test_blink_defaults() -> None:
    blink = BlinkSettings()
    assert blink.min_closed_ms == 70.0
    assert blink.max_blink_ms == 500.0
    assert blink.reopen_ms == 40.0
    assert blink.gap_bridge_ms == 300.0
    assert blink.min_closed_ms < blink.max_blink_ms


def test_perclos_pose_csv_ui_defaults() -> None:
    assert (PerclosSettings().window_s, PerclosSettings().min_validity) == (60.0, 0.5)
    assert (PoseSettings().max_yaw_deg, PoseSettings().max_pitch_deg) == (25.0, 20.0)
    assert (CsvSettings().dialect, CsvSettings().sample_every_n) == ("excel_de", 1)
    assert (UiSettings().language, UiSettings().graph_seconds) == ("de", 10.0)


def test_nested_defaults_are_independent_instances() -> None:
    """`field(default_factory=...)`, not a shared mutable default."""
    assert Settings().camera is not Settings().camera
    assert Settings().camera == Settings().camera


def test_settings_are_frozen() -> None:
    with pytest.raises(Exception):
        Settings().camera.index = 3  # type: ignore[misc]


def test_default_settings_path_points_into_the_repository() -> None:
    assert DEFAULT_SETTINGS_PATH.name == "settings.json"
    assert DEFAULT_SETTINGS_PATH.parent.name == "config"


def test_save_then_load_round_trips_every_field(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    original = replace(
        Settings(),
        camera=CameraSettings(index=2, width=1280, height=720,
                              backends=("DSHOW", "MSMF")),
        blink=BlinkSettings(min_closed_ms=80.0, max_blink_ms=450.0,
                            reopen_ms=35.0, gap_bridge_ms=250.0),
        ui=UiSettings(language="en", graph_seconds=15.0),
    )
    original.save(target)

    assert Settings.load(target) == original


def test_backends_survive_the_json_round_trip_as_a_tuple(tmp_path: Path) -> None:
    """JSON has no tuples. Without the coercion this comes back as a list and
    every downstream `replace()` silently changes the type."""
    target = tmp_path / "settings.json"
    Settings().save(target)

    assert json.loads(target.read_text(encoding="utf-8"))["camera"]["backends"] == [
        "MSMF", "DSHOW"]
    assert Settings.load(target).camera.backends == ("MSMF", "DSHOW")


def test_saved_file_is_valid_indented_json(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    Settings().save(target)
    text = target.read_text(encoding="utf-8")

    assert text.endswith("\n")
    assert "\n  " in text  # indented, so a human can edit it
    assert json.loads(text)["signal"]["median_window"] == 3


def test_save_creates_the_directory(tmp_path: Path) -> None:
    target = tmp_path / "deep" / "nested" / "settings.json"
    Settings().save(target)
    assert target.exists()


def test_save_leaves_no_temporary_file_behind(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    Settings().save(target)
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


def test_missing_file_yields_defaults_and_is_not_created(tmp_path: Path) -> None:
    """Reading must never write: a diagnostic run is not a configuration
    change, and creating the file would freeze today's defaults for ever."""
    target = tmp_path / "absent.json"

    assert Settings.load(target) == Settings()
    assert not target.exists()


def test_partial_file_fills_the_rest_from_defaults(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    target.write_text(json.dumps({"camera": {"index": 3}}), encoding="utf-8")

    loaded = Settings.load(target)
    assert loaded.camera.index == 3
    assert loaded.camera.width == 640
    assert loaded.camera.backends == ("MSMF", "DSHOW")
    assert loaded.blink == BlinkSettings()


def test_unknown_keys_are_ignored(tmp_path: Path) -> None:
    """Forward compatibility: a file from a later version still loads."""
    target = tmp_path / "settings.json"
    target.write_text(json.dumps({
        "camera": {"index": 1, "exposure": -7},
        "future_section": {"whatever": True},
    }), encoding="utf-8")

    loaded = Settings.load(target)
    assert loaded.camera.index == 1
    assert loaded == replace(Settings(), camera=replace(
        Settings().camera, index=1))


def test_malformed_json_raises_config_error(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    target.write_text("{ this is not json", encoding="utf-8")

    with pytest.raises(ConfigError) as info:
        Settings.load(target)
    assert info.value.key == "config.invalid"
    assert str(target) in str(info.value.params["path"])


def test_config_error_is_translated_in_both_languages(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    target.write_text("[]", encoding="utf-8")  # valid JSON, wrong shape

    with pytest.raises(ConfigError) as info:
        Settings.load(target)
    error = info.value
    assert isinstance(error, LocalizedError)
    assert "fehlerhaft" in error.localize(Translator("de"))
    assert "invalid" in error.localize(Translator("en"))


def test_wrong_value_type_raises_instead_of_being_ignored(tmp_path: Path) -> None:
    """A typo the user believes is in effect must not be swallowed."""
    target = tmp_path / "settings.json"
    target.write_text(json.dumps({"camera": {"index": "zero"}}), encoding="utf-8")

    with pytest.raises(ConfigError):
        Settings.load(target)


def test_nested_section_of_the_wrong_shape_raises(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    target.write_text(json.dumps({"blink": 12}), encoding="utf-8")

    with pytest.raises(ConfigError):
        Settings.load(target)


def test_numbers_are_coerced_to_the_declared_type(tmp_path: Path) -> None:
    """`640.0` in the file must not turn `width` into a float that then
    reaches OpenCV as one."""
    target = tmp_path / "settings.json"
    target.write_text(json.dumps({
        "camera": {"width": 320.0},
        "blink": {"min_closed_ms": 60},
    }), encoding="utf-8")

    loaded = Settings.load(target)
    assert isinstance(loaded.camera.width, int) and loaded.camera.width == 320
    assert isinstance(loaded.blink.min_closed_ms, float)


def test_committed_settings_file_matches_the_defaults() -> None:
    """`config/settings.json` is a materialised copy of the defaults, and the
    documentation quotes it. If they drift, one of them is lying."""
    if not DEFAULT_SETTINGS_PATH.exists():
        pytest.skip("config/settings.json has not been written yet")
    assert Settings.load(DEFAULT_SETTINGS_PATH) == Settings()


def test_a_settings_file_written_before_plan_10_still_loads(tmp_path: Path) -> None:
    """The new groups and fields are appended with defaults: a file without
    `calibration`, `posture`, `blink.long_closure_warn_ms` or
    `ui.calibrate_on_start` loads, and gets the documented values."""
    target = tmp_path / "settings.json"
    old = Settings().to_dict()
    del old["calibration"], old["posture"]
    del old["blink"]["long_closure_warn_ms"], old["ui"]["calibrate_on_start"]
    target.write_text(json.dumps(old), encoding="utf-8")
    loaded = Settings.load(target)
    assert loaded == Settings()
    assert loaded.calibration.yawn_factor == 0.6
    assert loaded.calibration.min_mouth_separation == 0.15
    assert loaded.posture.head_drop_min_ms == 2000.0
    assert loaded.blink.long_closure_warn_ms == 1000.0
    assert loaded.ui.calibrate_on_start is True


def test_the_plan_10_defaults_are_the_documented_ones() -> None:
    settings = Settings()
    assert (settings.calibration.mouth_closed_s, settings.calibration.mouth_open_s,
            settings.calibration.phase_gap_s) == (3.0, 3.0, 1.0)
    posture = settings.posture
    assert (posture.turn_deg, posture.tilt_deg, posture.hysteresis_deg) == (
        15.0, 12.0, 3.0)
    assert (posture.head_drop_deg, posture.head_drop_release_ms) == (15.0, 300.0)
