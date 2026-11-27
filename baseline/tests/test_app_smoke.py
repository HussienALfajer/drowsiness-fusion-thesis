"""The window, built once and torn down without a camera behind it.

Widget rendering is not unit-tested — that is what `ui/presenter.py` exists to
make unnecessary. What *is* tested here is the class of failure a formatting
test structurally cannot reach: a caption registered under a key that does not
exist, a panel row naming a `DisplayValues` field that was renamed, a layout
call that raises the first time the window is realised, a language switch that
misses half the toolbar, and an `after()` callback still pointing at a window
that has been destroyed.

**Exactly one window is created for the whole module, and it is destroyed
once, at the end.** That is not a style choice. On this machine `import cv2`
makes repeated `tkinter.Tk()` creation unreliable — measured while writing this
file: with OpenCV imported, the second, third or sixth interpreter in a process
fails with `Can't find a usable init.tcl` or `invalid command name
tcl_findLibrary`, while the first always succeeds. OpenCV's Windows wheel puts
its own DLL directory on the search path and Tcl loses track of its library.
The application itself is unaffected — it creates one root and exits — but a
test file that built a fresh window per test would be flaky for a reason that
has nothing to do with the code under test. So: one window, and the tests that
mutate its state either restore it or compare against a snapshot taken before
any of them ran.

None of these tests starts the worker. Constructing `BlinkApp` opens no camera,
no model and no thread, which is the property that makes this file possible.
"""
from __future__ import annotations

import threading
import time
from dataclasses import fields, replace
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest

from blinkdetect.camera import CameraInfo, Frame
from blinkdetect.config import Settings
from blinkdetect.i18n import MESSAGES, Translator
from blinkdetect.pipeline import Metrics, initial_metrics
from blinkdetect.recorder import SessionRecorder, blink_path, meta_path
from blinkdetect.ui.presenter import DisplayValues, format_metrics
from blinkdetect.worker import CaptureWorker
from blinkdetect.ui.widgets import STATUS_COLORS

pytest.importorskip("tkinter")

from blinkdetect.ui import camera_picker as camera_picker_module  # noqa: E402
from blinkdetect.ui.app import (  # noqa: E402 - after the toolkit skip guard
    DIALECT_KEYS,
    MEASUREMENT_ROWS,
    SESSION_ROWS,
    BlinkApp,
    registered_keys,
)
from blinkdetect.ui.camera_picker import CameraPickerDialog  # noqa: E402
from blinkdetect.ui.fatigue import WeightsDialog

_PREVIEW_TIMEOUT_S: float = 2.0
"""Ceiling for the picker's background scan thread to publish its result — the
monkeypatched scan below does no real camera I/O, so this is generous."""


def test_weights_dialog_saves_once_and_requests_once(app: BlinkApp, tmp_path: Path) -> None:
    before_worker, before_settings = app._worker, app._settings
    class Worker:
        def __init__(self):
            self.requests = []
        def set_fatigue_settings(self, settings):
            self.requests.append(settings)
    worker = Worker()
    app._worker = worker
    dialog = WeightsDialog(app, before_settings, Translator('en'), app._save_weights,
                           tmp_path / 'settings.json')
    try:
        dialog.variables['perclos'].set('0')
        dialog.save()
        assert len(worker.requests) == 1
        assert worker.requests[0].perclos_weight == 0
        assert Settings.load(tmp_path / 'settings.json').fatigue.perclos_weight == 0
        assert not dialog.winfo_exists()
    finally:
        if dialog.winfo_exists():
            dialog.destroy()
        app._worker, app._settings = before_worker, before_settings


def test_weights_dialog_refuses_all_zero_and_defaults_reset(app: BlinkApp, tmp_path: Path) -> None:
    requests = []
    dialog = WeightsDialog(app, Settings(), Translator('de'), requests.append,
                           tmp_path / 'settings.json')
    try:
        for var in dialog.variables.values():
            var.set('0')
        dialog.save()
        assert requests == []
        assert not (tmp_path / 'settings.json').exists()
        dialog.defaults()
        assert dialog.variables['perclos'].get() == '30'
        dialog.variables['yawn'].set('not-a-number')
        dialog.save()
        assert requests == []
    finally:
        dialog.destroy()


@pytest.fixture(scope="module")
def app() -> Iterator[BlinkApp]:
    """The one window this module gets.

    A machine without a display skips every test that asks for it, rather than
    the module deciding up front with a throwaway root — that throwaway would
    consume the one interpreter this process can reliably create.
    """
    try:
        window = BlinkApp(Settings(), source_spec="recordings/reference_normal.mp4")
    except Exception as exc:  # noqa: BLE001 - any toolkit failure means "no display"
        pytest.skip(f"no display available for the interface: {exc}")
    try:
        for _ in range(3):
            window.update_idletasks()
        yield window
    finally:
        window.on_close()


@pytest.fixture(scope="module")
def initial(app: BlinkApp) -> dict[str, object]:
    """The window's state before any test has touched it.

    Snapshotted rather than asserted in place, so the tests that check the
    freshly built window do not depend on running before the ones that press
    its buttons.
    """
    return {
        "status_text": app._status.text,  # noqa: SLF001
        "status_level": app._status.level,  # noqa: SLF001
        "toggle": str(app._toggle_button.cget("text")),  # noqa: SLF001
        "calibrate_state": str(app._calibrate_button.cget("state")),  # noqa: SLF001
        "reset_state": str(app._reset_button.cget("state")),  # noqa: SLF001
        "export_state": str(app._export_button.cget("state")),  # noqa: SLF001
        "export_text": str(app._export_button.cget("text")),  # noqa: SLF001
        "worker": app._worker,  # noqa: SLF001
        "measuring": app._measuring,  # noqa: SLF001
        "tick": app._tick_id,  # noqa: SLF001
        "mirror": app._mirror_var.get(),  # noqa: SLF001
        "window_s": app._window_var.get(),  # noqa: SLF001
        "language": app._t.language,  # noqa: SLF001
    }


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------

def test_the_window_builds(app: BlinkApp) -> None:
    """The whole layout is realised, which is what catches a bad grid or pack
    call — those raise on the first idle pass and never before it."""
    for _ in range(5):
        app.update_idletasks()
    assert app.winfo_exists()


def test_construction_starts_nothing(initial: dict[str, object]) -> None:
    """No camera, no model, no thread until Start is pressed. That is why the
    window appears instantly and why this file can run without a webcam."""
    assert initial["worker"] is None
    assert initial["measuring"] is False
    assert initial["tick"] is not None


def test_the_first_render_is_the_unmeasured_state(
    app: BlinkApp, initial: dict[str, object]
) -> None:
    """`format_metrics(None, t)` has to be renderable, because it is what the
    window shows for the 3.5 s the camera takes to open."""
    assert initial["status_text"] == app._t("ui.ready")  # noqa: SLF001
    assert initial["status_level"] == "ok"
    assert initial["toggle"] == app._t("ui.start")  # noqa: SLF001


# ---------------------------------------------------------------------------
# the controls the Aufgabe asks for
# ---------------------------------------------------------------------------

def test_the_csv_button_exists_and_is_disabled(
    app: BlinkApp, initial: dict[str, object]
) -> None:
    """Enabled by PLAN-07 on the first recorded row, not on Start.

    The session file is created by the capture thread, so a button offered the
    instant Start is pressed would produce a "file not found" from a control
    that looked ready."""
    assert initial["export_state"] == "disabled"
    assert initial["export_text"] == app._t("ui.export_csv")  # noqa: SLF001


def test_the_action_buttons_are_disabled_until_something_is_running(
    initial: dict[str, object]
) -> None:
    """Calibrating needs frames and resetting needs counters. Offering either
    before a worker exists would be a control that silently does nothing when
    pressed — which is worse than one that says so before it is pressed."""
    assert initial["calibrate_state"] == "disabled"
    assert initial["reset_state"] == "disabled"


def test_controls_without_a_worker_do_nothing_rather_than_raise(
    app: BlinkApp
) -> None:
    app.start_calibration()
    app.reset_measurement()
    app._on_window_changed()  # noqa: SLF001
    app._on_mirror_changed()  # noqa: SLF001
    app.update_idletasks()
    assert app._worker is None  # noqa: SLF001


def test_the_perclos_window_offers_thirty_and_sixty(
    app: BlinkApp, initial: dict[str, object]
) -> None:
    assert initial["window_s"] in (30, 60)
    try:
        for seconds in (30, 60):
            app._window_var.set(seconds)  # noqa: SLF001
            app._on_window_changed()  # noqa: SLF001
            assert app._window_var.get() == seconds  # noqa: SLF001
    finally:
        app._window_var.set(int(initial["window_s"]))  # type: ignore[arg-type]  # noqa: SLF001


def test_mirroring_is_on_by_default(initial: dict[str, object]) -> None:
    """A preview that is not mirrored feels inverted to the person in it; the
    measurement is unaffected either way, because only the display is flipped."""
    assert initial["mirror"] is True


# ---------------------------------------------------------------------------
# camera selection
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def no_device_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test here asks DirectShow for names: the answer depends on the
    machine, and the tests that need names hand them in explicitly."""
    monkeypatch.setattr(camera_picker_module, "list_camera_names", lambda: [])


def test_both_source_controls_are_offered_while_idle(app: BlinkApp) -> None:
    """The shared fixture plays a fixed clip, and both controls still offer
    themselves: picking a camera switches the window back to the live
    picture, opening a file replaces the clip. Both change the source, so
    both are greyed out only while a session holds it."""
    assert app._is_camera_source is False  # noqa: SLF001
    assert str(app._camera_button.cget("state")) == "normal"  # noqa: SLF001
    assert str(app._video_button.cget("state")) == "normal"  # noqa: SLF001


def test_camera_picker_reports_when_nothing_was_found(
    app: BlinkApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never touches a real camera: the dialog's constructor always starts a
    background scan of its own regardless of what the test does afterwards,
    and `tests/` here follow the same rule `camera.py` states for itself —
    real hardware, and the OS-level stderr redirect that comes with it, has no
    place in a test."""
    monkeypatch.setattr(camera_picker_module, "enumerate_cameras", lambda: [])
    dialog = CameraPickerDialog(app, app._t, on_selected=lambda _index: None)  # noqa: SLF001
    try:
        dialog._show_results([])  # noqa: SLF001
        assert dialog._status_label.cget("text") == app._t(  # noqa: SLF001
            "camera.picker_none_found")
    finally:
        dialog.destroy()


def test_camera_picker_shows_a_thumbnail_per_camera_and_reports_the_pick(
    app: BlinkApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A placeholder frame (`None`) must render as harmlessly as a real one —
    the probe between `enumerate_cameras()` and the preview can still fail on
    a device that only just proved itself."""
    monkeypatch.setattr(camera_picker_module, "enumerate_cameras", lambda: [])
    picked: list[int] = []
    dialog = CameraPickerDialog(app, app._t, on_selected=picked.append)
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    previews = [
        (CameraInfo(0, 64, 48, "MSMF"), Frame(image=image, timestamp=0.0, index=0)),
        (CameraInfo(1, 64, 48, "MSMF"), None),
    ]
    try:
        dialog._show_results(previews)  # noqa: SLF001
        assert len(dialog._photos) == 2  # noqa: SLF001

        dialog._pick(1)  # noqa: SLF001
        assert picked == [1]
        assert not dialog.winfo_exists()
    finally:
        if dialog.winfo_exists():
            dialog.destroy()


def test_camera_picker_scan_runs_off_the_main_thread(
    app: BlinkApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end through the real background thread and `after()` poll, not
    just the rendering methods — this is what proves the scan cannot freeze
    the window the way opening the camera on the main thread used to."""
    found = [CameraInfo(0, 64, 48, "MSMF")]
    monkeypatch.setattr(camera_picker_module, "enumerate_cameras", lambda: found)
    monkeypatch.setattr(
        camera_picker_module, "capture_preview_frame", lambda index, backend: None)

    dialog = CameraPickerDialog(app, app._t, on_selected=lambda _index: None)
    try:
        deadline = time.perf_counter() + _PREVIEW_TIMEOUT_S
        while time.perf_counter() < deadline and not dialog._photos:  # noqa: SLF001
            app.update()
            time.sleep(0.01)
        assert len(dialog._photos) == 1  # noqa: SLF001
    finally:
        dialog.destroy()


def _pump_until(app: BlinkApp, condition, timeout_s: float = _PREVIEW_TIMEOUT_S) -> bool:
    """Runs the event loop until `condition()` holds or the time is up."""
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        app.update()
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def test_cancelling_mid_scan_waits_for_the_scan_before_reporting_closed(
    app: BlinkApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scan thread holds a device while it probes. Cancel hides the dialog
    at once, but `on_closed` — the caller's signal that Start may open a
    camera again — must wait until the thread has actually let go."""
    release = threading.Event()

    def slow_scan() -> list[CameraInfo]:
        release.wait(_PREVIEW_TIMEOUT_S)
        return []

    monkeypatch.setattr(camera_picker_module, "enumerate_cameras", slow_scan)
    closed: list[bool] = []
    dialog = CameraPickerDialog(
        app, app._t, on_selected=lambda _index: None,  # noqa: SLF001
        on_closed=lambda: closed.append(True))
    try:
        dialog.close()
        app.update()
        assert dialog.winfo_exists()
        assert not dialog.winfo_viewable()
        assert closed == []

        release.set()
        assert _pump_until(app, lambda: bool(closed))
        assert not dialog.winfo_exists()
    finally:
        release.set()
        if dialog.winfo_exists():
            dialog.destroy()


def test_a_scan_that_raises_still_reports_and_can_be_closed(
    app: BlinkApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A driver that throws must not leave the dialog polling forever — Start
    stays locked until the scan delivers, so a silent thread death would lock
    it for the rest of the session."""
    def broken_scan() -> list[CameraInfo]:
        raise RuntimeError("driver exploded")

    monkeypatch.setattr(camera_picker_module, "enumerate_cameras", broken_scan)
    closed: list[bool] = []
    dialog = CameraPickerDialog(
        app, app._t, on_selected=lambda _index: None,  # noqa: SLF001
        on_closed=lambda: closed.append(True))
    try:
        assert _pump_until(app, lambda: dialog.scan_done)
        assert dialog._status_label.cget("text") == app._t(  # noqa: SLF001
            "camera.picker_none_found")
        dialog.close()
        assert closed == [True]
        assert not dialog.winfo_exists()
    finally:
        if dialog.winfo_exists():
            dialog.destroy()


def test_start_stays_locked_while_the_picker_is_open(
    app: BlinkApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opening the picker disables Start; it comes back only when the dialog
    reports that its scan has released the devices."""
    monkeypatch.setattr(camera_picker_module, "enumerate_cameras", lambda: [])
    assert str(app._toggle_button.cget("state")) == "normal"  # noqa: SLF001
    app._open_camera_picker()  # noqa: SLF001
    dialogs = [child for child in app.winfo_children()
               if isinstance(child, CameraPickerDialog)]
    try:
        assert len(dialogs) == 1
        assert str(app._toggle_button.cget("state")) == "disabled"  # noqa: SLF001
        assert _pump_until(app, lambda: dialogs[0].scan_done)
        dialogs[0].close()
        assert str(app._toggle_button.cget("state")) == "normal"  # noqa: SLF001
        assert str(app._camera_button.cget("state")) == "normal"  # noqa: SLF001
        assert str(app._video_button.cget("state")) == "normal"  # noqa: SLF001
    finally:
        for dialog in dialogs:
            if dialog.winfo_exists():
                dialog.destroy()
        app._toggle_button.configure(state="normal")  # noqa: SLF001


def test_the_picker_labels_every_camera_with_its_device_name(
    app: BlinkApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The name beside the thumbnail, where DirectShow knows one; a bare
    number where it does not — including an index beyond the name list."""
    monkeypatch.setattr(camera_picker_module, "enumerate_cameras", lambda: [])
    dialog = CameraPickerDialog(
        app, app._t, on_selected=lambda _index: None,  # noqa: SLF001
        names_provider=lambda: ["Surface Camera Rear", "Surface Camera Front"])
    try:
        assert _pump_until(app, lambda: dialog.scan_done)
        assert dialog.label_for(1) == app._t(  # noqa: SLF001
            "camera.picker_label_named", index=1, name="Surface Camera Front")
        assert dialog.label_for(2) == app._t("camera.picker_label", index=2)  # noqa: SLF001
    finally:
        dialog.destroy()


def test_a_failing_name_query_still_shows_the_cameras(
    app: BlinkApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Names are a convenience; the pictures are the point."""
    def broken() -> list[str]:
        raise OSError("COM exploded")

    found = [CameraInfo(0, 64, 48, "MSMF")]
    monkeypatch.setattr(camera_picker_module, "enumerate_cameras", lambda: found)
    monkeypatch.setattr(
        camera_picker_module, "capture_preview_frame", lambda index, backend: None)
    dialog = CameraPickerDialog(
        app, app._t, on_selected=lambda _index: None,  # noqa: SLF001
        names_provider=broken)
    try:
        assert _pump_until(app, lambda: bool(dialog._photos))  # noqa: SLF001
        assert dialog.names == []
        assert dialog.label_for(0) == app._t("camera.picker_label", index=0)  # noqa: SLF001
    finally:
        dialog.destroy()


def test_rescan_searches_again_and_is_refused_mid_scan(
    app: BlinkApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A USB camera plugged in while the dialog is open shows up after
    Rescan. While a scan runs the button is disabled and the call ignored."""
    scans: list[int] = []

    def counting_scan() -> list[CameraInfo]:
        scans.append(1)
        return [CameraInfo(index, 64, 48, "MSMF") for index in range(len(scans))]

    monkeypatch.setattr(camera_picker_module, "enumerate_cameras", counting_scan)
    monkeypatch.setattr(
        camera_picker_module, "capture_preview_frame", lambda index, backend: None)
    dialog = CameraPickerDialog(app, app._t, on_selected=lambda _index: None)  # noqa: SLF001
    try:
        assert _pump_until(app, lambda: len(dialog._photos) == 1)  # noqa: SLF001
        assert str(dialog._rescan_button.cget("state")) == "normal"  # noqa: SLF001

        dialog.rescan()
        assert str(dialog._rescan_button.cget("state")) == "disabled"  # noqa: SLF001
        dialog.rescan()  # mid-scan: ignored, no third scan
        assert _pump_until(app, lambda: len(dialog._photos) == 2)  # noqa: SLF001
        assert len(scans) == 2
    finally:
        dialog.destroy()


def test_escape_closes_the_picker_but_not_the_window(
    app: BlinkApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(camera_picker_module, "enumerate_cameras", lambda: [])
    closed: list[bool] = []
    dialog = CameraPickerDialog(
        app, app._t, on_selected=lambda _index: None,  # noqa: SLF001
        on_closed=lambda: closed.append(True))
    try:
        assert _pump_until(app, lambda: dialog.scan_done)
        # Tk delivers a key only to the focused window, which a headless run
        # cannot guarantee — so the binding is proved to exist, and then run.
        assert dialog.bind("<Escape>")
        dialog.focus_force()
        dialog.event_generate("<Escape>", when="now")
        app.update()
        if dialog.winfo_exists():  # focus was not granted on this display
            dialog.close()
        assert closed == [True]
        assert not dialog.winfo_exists()
        assert app.winfo_exists()
        assert not app._closed  # noqa: SLF001
    finally:
        if dialog.winfo_exists():
            dialog.destroy()


@pytest.mark.parametrize("language", ["de", "en"])
def test_everything_fits_at_the_smallest_window_size(
    app: BlinkApp, language: str
) -> None:
    """Measured, because it failed once: with the video button a single
    toolbar row needed 1223 px against a 1120 px window and cut the export
    button off. Each toolbar row has to fit the minimum width, and the whole
    window the minimum height, in both languages."""
    from blinkdetect.ui.app import MIN_HEIGHT, MIN_WIDTH

    before = app._t.language  # noqa: SLF001
    try:
        app.set_language(language)  # type: ignore[arg-type]
        app.update_idletasks()
        for row in (app._toggle_button.master, app._export_button.master):  # noqa: SLF001
            assert row.winfo_reqwidth() <= MIN_WIDTH
        assert app.winfo_reqheight() <= MIN_HEIGHT
    finally:
        app.set_language(before)  # type: ignore[arg-type]


def test_the_main_window_closes_on_escape_and_q(app: BlinkApp) -> None:
    """Bound to `on_close`, the same path as the close box. Checked on the
    bindings rather than by pressing them: pressing would destroy the one
    window this module can create."""
    from blinkdetect.ui.app import CLOSE_KEYS

    assert set(CLOSE_KEYS) == {"<Escape>", "<KeyPress-q>", "<KeyPress-Q>"}
    for sequence in CLOSE_KEYS:
        assert "_on_close_key" in app.bind(sequence), sequence


class _RecordingWorker:
    """A stand-in that records which source it was built for."""

    built_for: list[str] = []
    running = True

    def __init__(self, _settings: Settings, source: "str | int") -> None:
        _RecordingWorker.built_for.append(str(source))

    def set_mirror(self, _value: bool) -> None: ...
    def set_perclos_window(self, _value: float) -> None: ...
    def set_eye_labels(self, _labels: tuple[str, str]) -> None: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def latest(self) -> None: return None


@pytest.fixture()
def source_state(app: BlinkApp) -> Iterator[None]:
    """Restores what switching the source changes on the one shared window."""
    saved = (app._source_spec, app._is_camera_source,  # noqa: SLF001
             app._worker_factory, app._settings, app._status_static)  # noqa: SLF001
    _RecordingWorker.built_for = []
    app._worker_factory = _RecordingWorker  # type: ignore[assignment]  # noqa: SLF001
    try:
        yield
    finally:
        if app._measuring:  # noqa: SLF001
            app.stop_measuring()
        app._worker = None  # noqa: SLF001
        (app._source_spec, app._is_camera_source,  # noqa: SLF001
         app._worker_factory, app._settings, app._status_static) = saved  # noqa: SLF001
        app._refresh_status()  # noqa: SLF001


def test_opening_a_video_file_starts_a_session_on_it(
    app: BlinkApp, source_state: None
) -> None:
    app.open_video("recordings/other_clip.mp4")
    assert _RecordingWorker.built_for == ["recordings/other_clip.mp4"]
    assert app._is_camera_source is False  # noqa: SLF001
    assert app.measuring
    # Both source controls are locked while the clip holds the session.
    assert str(app._camera_button.cget("state")) == "disabled"  # noqa: SLF001
    assert str(app._video_button.cget("state")) == "disabled"  # noqa: SLF001
    app.stop_measuring()
    assert str(app._video_button.cget("state")) == "normal"  # noqa: SLF001


def test_a_cancelled_file_dialog_changes_nothing(
    app: BlinkApp, source_state: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import blinkdetect.ui.app as app_module

    monkeypatch.setattr(app_module.filedialog, "askopenfilename",
                        lambda **_kwargs: "")
    before = app._source_spec  # noqa: SLF001
    app.open_video()
    assert app._source_spec == before  # noqa: SLF001
    assert _RecordingWorker.built_for == []
    assert not app.measuring


def test_a_video_cannot_be_opened_over_a_running_session(
    app: BlinkApp, source_state: None
) -> None:
    app.open_video("first.mp4")
    app.open_video("second.mp4")
    assert _RecordingWorker.built_for == ["first.mp4"]


def test_picking_a_camera_after_a_video_returns_to_the_camera(
    app: BlinkApp, source_state: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """…and makes the choice explicit: `prefer_front` is cleared, so the next
    start no longer guesses from device names."""
    monkeypatch.setattr(Settings, "save", lambda self, path=None: None)
    app.open_video("clip.mp4")
    app.stop_measuring()
    app._on_camera_selected(1)  # noqa: SLF001
    assert app._is_camera_source is True  # noqa: SLF001
    assert app._settings.camera.prefer_front is False  # noqa: SLF001
    app.start_measuring()
    assert _RecordingWorker.built_for[-1] == "1"


@pytest.fixture()
def camera_choice_state(app: BlinkApp) -> Iterator[None]:
    """Restores what selecting a camera changes on the one shared window."""
    saved_settings = app._settings  # noqa: SLF001
    saved_source = app._source_spec  # noqa: SLF001
    saved_status = app._status_static  # noqa: SLF001
    try:
        yield
    finally:
        app._settings = saved_settings  # noqa: SLF001
        app._source_spec = saved_source  # noqa: SLF001
        app._status_static = saved_status  # noqa: SLF001
        app._refresh_status()  # noqa: SLF001


def test_selecting_a_camera_saves_it_and_uses_it(
    app: BlinkApp, monkeypatch: pytest.MonkeyPatch, camera_choice_state: None
) -> None:
    saved: list[int] = []
    monkeypatch.setattr(
        Settings, "save", lambda self, path=None: saved.append(self.camera.index))
    app._on_camera_selected(2)  # noqa: SLF001
    assert saved == [2]
    assert app._source_spec == "2"  # noqa: SLF001
    assert app._status.text == app._t("camera.picker_selected", index=2)  # noqa: SLF001


def test_a_camera_choice_that_cannot_be_saved_still_applies_and_says_so(
    app: BlinkApp, monkeypatch: pytest.MonkeyPatch, camera_choice_state: None
) -> None:
    """A packaged copy under a read-only folder: the write fails, the choice
    must still hold for this run, and the operator must be told it will not
    survive a restart — not shown a traceback in a console."""
    def read_only(self: Settings, path: object = None) -> None:
        raise PermissionError("read-only")

    monkeypatch.setattr(Settings, "save", read_only)
    app._on_camera_selected(1)  # noqa: SLF001
    assert app._source_spec == "1"  # noqa: SLF001
    assert app._settings.camera.index == 1  # noqa: SLF001
    assert app._status.text == app._t(  # noqa: SLF001
        "camera.picker_not_saved", index=1, error="read-only")


# ---------------------------------------------------------------------------
# the language switch
# ---------------------------------------------------------------------------

def test_every_registered_key_exists(app: BlinkApp) -> None:
    """A typo in a key renders as `<ui.mirrror>` on the toolbar of a finished
    deliverable, and nothing else would catch it."""
    keys = registered_keys(app)
    assert keys, "no translatable widget was registered"
    assert [key for key in keys if key not in MESSAGES] == []


def test_every_panel_row_names_a_real_field_and_a_real_key() -> None:
    """The panels are built from `(i18n key, DisplayValues attribute)` pairs, so
    both halves of every pair have to resolve."""
    names = {spec.name for spec in fields(DisplayValues)}
    for key, attribute in MEASUREMENT_ROWS + SESSION_ROWS:
        assert key in MESSAGES, key
        assert attribute in names, attribute


def test_the_panels_show_every_value_the_presenter_produces() -> None:
    """Nothing the presenter formats may be missing from the window.

    `status_message` and `status_level` are the status bar rather than a panel
    row; everything else has to appear somewhere a supervisor can read it.
    """
    shown = {attribute for _key, attribute in MEASUREMENT_ROWS + SESSION_ROWS}
    expected = {spec.name for spec in fields(DisplayValues)} - {
        "status_message", "status_level"}
    assert shown == expected


def test_switching_language_re_renders_every_label(app: BlinkApp) -> None:
    """Including the buttons — the failure this catches is a window in which
    the values change language and the controls do not."""
    app.set_language("de")
    app.update_idletasks()
    german = _label_snapshot(app)
    try:
        app.set_language("en")
        app.update_idletasks()
        english = _label_snapshot(app)

        for name in german:
            assert german[name] != english[name], name
    finally:
        app.set_language("de")
        app.update_idletasks()
    assert _label_snapshot(app) == german


def test_switching_language_keeps_the_button_showing_the_right_action(
    app: BlinkApp
) -> None:
    """The toggle's caption follows the state, not the list of static labels,
    so it is the one a naive retranslation loop gets wrong."""
    try:
        app._measuring = True  # noqa: SLF001
        app.set_language("en")
        assert app._toggle_button.cget("text") == app._t("ui.stop")  # noqa: SLF001
        app._measuring = False  # noqa: SLF001
        app.set_language("de")
        assert app._toggle_button.cget("text") == app._t("ui.start")  # noqa: SLF001
    finally:
        app._measuring = False  # noqa: SLF001
        app.set_language("de")


def test_an_unknown_language_is_ignored(app: BlinkApp) -> None:
    before = app._t.language  # noqa: SLF001
    app.set_language("fr")  # type: ignore[arg-type]
    assert app._t.language == before  # noqa: SLF001


def _label_snapshot(app: BlinkApp) -> dict[str, str]:
    """Every caption that has to follow the language, in one dictionary."""
    return {
        "title": app.title(),
        "calibrate": str(app._calibrate_button.cget("text")),  # noqa: SLF001
        "reset": str(app._reset_button.cget("text")),  # noqa: SLF001
        "export": str(app._export_button.cget("text")),  # noqa: SLF001
        "graph": str(app._graph_frame.cget("text")),  # noqa: SLF001
        "status": app._status.text,  # noqa: SLF001
        "measurements": str(app._measurement_panel.cget("text")),  # noqa: SLF001
        "session": str(app._session_panel.cget("text")),  # noqa: SLF001
        "dialect": str(app._dialect_box.get()),  # noqa: SLF001
    }


# ---------------------------------------------------------------------------
# the status bar
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("level", sorted(STATUS_COLORS))
def test_the_status_bar_colours_every_level(app: BlinkApp, level: str) -> None:
    app._status.show("text", level)  # type: ignore[arg-type]  # noqa: SLF001
    assert app._status.level == level  # noqa: SLF001
    assert app._status.text == "text"  # noqa: SLF001


def test_an_unknown_status_level_falls_back_to_neutral(app: BlinkApp) -> None:
    """Never crash the window over a severity; show it and let a test find it."""
    app._status.show("text", "catastrophic")  # type: ignore[arg-type]  # noqa: SLF001
    assert app._status.level == "ok"  # noqa: SLF001


def test_a_capture_error_stops_the_session_and_clears_the_picture(
    app: BlinkApp
) -> None:
    """A frozen image of a face is indistinguishable from a live one, which is
    the whole reason the error message is on screen."""
    app._show_error("camera.no_frame", {"index": 0})  # noqa: SLF001
    app.update_idletasks()
    assert app._status.level == "error"  # noqa: SLF001
    assert app._status.text == app._t("camera.no_frame", index=0)  # noqa: SLF001
    assert app._photo is None  # noqa: SLF001
    assert app._measuring is False  # noqa: SLF001
    assert app._toggle_button.cget("text") == app._t("ui.start")  # noqa: SLF001


def test_a_pinned_status_survives_a_language_switch(app: BlinkApp) -> None:
    """The key is kept rather than the sentence, so the line is not left in the
    previous language until the next frame arrives."""
    try:
        app._show_error("camera.file_missing", {"path": "clip.mp4"})  # noqa: SLF001
        app.set_language("en")
        app.update_idletasks()
        assert app._status.text == app._t(  # noqa: SLF001
            "camera.file_missing", path="clip.mp4")
        assert "not found" in app._status.text  # noqa: SLF001
    finally:
        app.set_language("de")


# ---------------------------------------------------------------------------
# the graph
# ---------------------------------------------------------------------------

def test_the_graph_takes_samples_and_forgets_old_ones(app: BlinkApp) -> None:
    """Ten seconds of history, dropped by timestamp rather than by count — the
    frame rate moves with the lighting, and a count would make the window's
    width move with it."""
    graph = app._graph  # noqa: SLF001
    graph.clear()
    span = graph.span_seconds
    for index in range(600):
        graph.push(index / 30.0, 0.30)
    expected = int(span * 30.0)
    assert expected - 2 < graph.sample_count <= expected + 2

    graph.push(600 / 30.0 + 120.0, 0.30)
    assert graph.sample_count == 1, "a long gap must empty the window"


def test_the_graph_survives_a_lost_face(app: BlinkApp) -> None:
    """`None` breaks the line instead of being skipped: joining across a gap
    would draw a straight segment through frames nobody measured."""
    graph = app._graph  # noqa: SLF001
    graph.clear()
    graph.set_thresholds(0.170, 0.207, 0.293)
    for index in range(90):
        graph.push(index / 30.0, None if 30 <= index < 60 else 0.30)
    graph.redraw()
    app.update_idletasks()
    assert graph.sample_count == 90


def test_clearing_the_graph_empties_it(app: BlinkApp) -> None:
    graph = app._graph  # noqa: SLF001
    for index in range(30):
        graph.push(index / 30.0, 0.30)
    graph.clear()
    assert graph.sample_count == 0


def test_the_graph_draws_without_thresholds(app: BlinkApp) -> None:
    """Before the first calibration there is nothing to draw lines at, and the
    widget still has to paint."""
    graph = app._graph  # noqa: SLF001
    graph.clear()
    for index in range(30):
        graph.push(index / 30.0, 0.30)
    graph.redraw()
    app.update_idletasks()


# ---------------------------------------------------------------------------
# rendering a measurement
# ---------------------------------------------------------------------------

def test_showing_values_fills_both_panels(app: BlinkApp) -> None:
    values = format_metrics(None, app._t, resolution=(640, 480))  # noqa: SLF001
    app.show_values(values)
    app.update_idletasks()
    assert app._measurement_panel._values["ear_mean"].cget(  # noqa: SLF001
        "text") == values.ear_mean
    assert app._session_panel._values["resolution"].cget(  # noqa: SLF001
        "text") == "640x480"


# ---------------------------------------------------------------------------
# the CSV export (Aufgabe 7)
# ---------------------------------------------------------------------------

def one_frame() -> Metrics:
    """One measured frame, enough to give a session a row to export."""
    return replace(initial_metrics(), frame_index=0, fps=29.7,
                   face_detected=True, face_count=1, ear_mean=0.2983)


def written_session(directory: Path) -> Path:
    """A finished three-file session on disk, without a camera behind it.

    The export is a file operation, so what it needs is files. Driving a real
    worker to produce them would put a model, a clip and a thread into a test
    about copying.
    """
    base = directory / "session_20260821_143011.csv"
    with SessionRecorder(base, Translator("de")) as recorder:
        recorder.write(one_frame())
    return base


@pytest.fixture()
def export_state(app: BlinkApp) -> Iterator[None]:
    """Restores everything an export test touches on the one shared window."""
    saved_session = app._session_path  # noqa: SLF001
    saved_rows = app._recorded_rows  # noqa: SLF001
    saved_status = app._status_static  # noqa: SLF001
    saved_button = str(app._export_button.cget("state"))  # noqa: SLF001
    saved_name = app._dialect_name  # noqa: SLF001
    saved_label = app._dialect_box.get()  # noqa: SLF001
    try:
        yield
    finally:
        app._session_path = saved_session  # noqa: SLF001
        app._recorded_rows = saved_rows  # noqa: SLF001
        app._status_static = saved_status  # noqa: SLF001
        app._export_button.configure(state=saved_button)  # noqa: SLF001
        app._dialect_name = saved_name  # noqa: SLF001
        app._dialect_box.set(saved_label)  # noqa: SLF001
        app._recording_label.configure(text="")  # noqa: SLF001
        app._refresh_status()  # noqa: SLF001


def test_the_dialect_selector_offers_both_dialects(app: BlinkApp) -> None:
    """German Excel first, because that is the locale this deliverable is read
    in; the standard dialect is there for Aufgabe 8's evaluation scripts."""
    values = list(app._dialect_box.cget("values"))  # noqa: SLF001
    assert values == [app._t(key) for key in DIALECT_KEYS.values()]  # noqa: SLF001
    assert len(values) == 2


def test_the_dialect_selector_maps_its_label_back_to_a_dialect(
    app: BlinkApp, export_state: None
) -> None:
    """By label rather than by index: the labels are translated, and an index
    would silently mean a different dialect after a language switch."""
    app._dialect_box.set(app._t("csv.dialect_standard"))  # noqa: SLF001
    app._on_dialect_selected()  # noqa: SLF001
    assert app._dialect_name == "standard"  # noqa: SLF001

    app._dialect_box.set(app._t("csv.dialect_excel_de"))  # noqa: SLF001
    app._on_dialect_selected()  # noqa: SLF001
    assert app._dialect_name == "excel_de"  # noqa: SLF001


def test_the_dialect_selector_follows_the_language(
    app: BlinkApp, export_state: None
) -> None:
    """Its list *and* its current entry, because setting only the list would
    leave the previous language's word selected and unmatchable afterwards."""
    try:
        app.set_language("en")
        assert app._dialect_box.get() == app._t(  # noqa: SLF001
            DIALECT_KEYS[app._dialect_name])  # noqa: SLF001
        app._on_dialect_selected()  # noqa: SLF001
        assert app._dialect_name in DIALECT_KEYS  # noqa: SLF001
    finally:
        app.set_language("de")


def test_the_recording_label_counts_rows_and_enables_the_export(
    app: BlinkApp, export_state: None, tmp_path: Path
) -> None:
    app._session_path = tmp_path / "session.csv"  # noqa: SLF001
    app._recorded_rows = 137  # noqa: SLF001
    app._refresh_recording()  # noqa: SLF001
    assert app._recording_label.cget("text") == app._t(  # noqa: SLF001
        "csv.recording", rows=137)
    assert str(app._export_button.cget("state")) == "normal"  # noqa: SLF001


def test_nothing_is_offered_before_a_session_has_written_a_row(
    app: BlinkApp, export_state: None
) -> None:
    app._session_path = None  # noqa: SLF001
    app._recorded_rows = 0  # noqa: SLF001
    app._refresh_recording()  # noqa: SLF001
    assert app._recording_label.cget("text") == ""  # noqa: SLF001


def test_exporting_without_a_session_does_nothing(
    app: BlinkApp, export_state: None, tmp_path: Path
) -> None:
    """The button is disabled in that state; reaching it through the API must
    still be a no-op rather than an exception."""
    app._session_path = None  # noqa: SLF001
    target = tmp_path / "nothing.csv"
    app.export_csv(str(target))
    assert not target.exists()


def test_a_cancelled_save_dialog_says_nothing(
    app: BlinkApp, export_state: None, tmp_path: Path
) -> None:
    """An empty path is what `asksaveasfilename` returns on Cancel, and a
    cancelled export is not a failed one."""
    app._session_path = written_session(tmp_path)  # noqa: SLF001
    before = app._status.text  # noqa: SLF001
    app.export_csv("")
    assert app._status.text == before  # noqa: SLF001


def test_exporting_copies_the_three_files_and_names_them_after_the_target(
    app: BlinkApp, export_state: None, tmp_path: Path
) -> None:
    """The point of the button: one chosen name, three files that stay
    recognisably one session."""
    app._session_path = written_session(tmp_path)  # noqa: SLF001
    app._recorded_rows = 1  # noqa: SLF001
    target = tmp_path / "out" / "blinzeln_20260821_150000.csv"

    app.export_csv(str(target))

    assert target.exists()
    assert blink_path(target).exists()
    assert meta_path(target).exists()
    assert target.read_bytes() == app._session_path.read_bytes()  # noqa: SLF001
    assert app._status.level == "ok"  # noqa: SLF001
    assert app._status.text == app._t(  # noqa: SLF001
        "csv.exported", path=str(target), rows=1)


def test_a_file_still_open_in_excel_is_a_sentence_and_not_a_traceback(
    app: BlinkApp, export_state: None, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """The classic. Windows refuses the write while Excel holds the file, and
    the user has to be told to close it — in the status bar they are looking
    at, not in a console they are not."""
    app._session_path = written_session(tmp_path)  # noqa: SLF001
    target = tmp_path / "locked.csv"

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("blinkdetect.recorder.shutil.copyfile", refuse)
    app.export_csv(str(target))

    assert app._status.level == "error"  # noqa: SLF001
    assert app._status.text == app._t(  # noqa: SLF001
        "csv.file_locked", path=str(target))


def test_any_other_write_failure_is_reported_the_same_way(
    app: BlinkApp, export_state: None, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full disk, a vanished network drive, a path Windows finds too long —
    all of them end the export, none of them may end the session."""
    app._session_path = written_session(tmp_path)  # noqa: SLF001

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("blinkdetect.recorder.shutil.copyfile", refuse)
    app.export_csv(str(tmp_path / "full.csv"))

    assert app._status.level == "error"  # noqa: SLF001
    assert app._status.text.startswith(  # noqa: SLF001
        app._t("csv.export_failed", error=""))  # noqa: SLF001


def test_the_export_message_gives_the_status_line_back(
    app: BlinkApp, export_state: None
) -> None:
    """It answers a button, so it belongs in the status line — but it must not
    sit there for the rest of the session in front of a pose warning. Restoring
    what it replaced, rather than clearing it, is what keeps a stopped session
    from ending up with a stale per-frame message."""
    app._set_static_status("ui.stopped", {}, "ok")  # noqa: SLF001
    restore = app._flash_status(  # noqa: SLF001
        "csv.exported", {"path": "x.csv", "rows": 5}, "ok")
    assert app._status.text == app._t(  # noqa: SLF001
        "csv.exported", path="x.csv", rows=5)

    restore()
    assert app._status.text == app._t("ui.stopped")  # noqa: SLF001


def test_a_worker_without_recording_support_still_measures(
    app: BlinkApp, export_state: None
) -> None:
    """`tests/` and PLAN-06 both substitute a stand-in worker. Recording is
    optional; measuring is not, so a worker that cannot record must not stop
    the session from starting."""
    class Minimal:
        running = True

        def set_mirror(self, _value: bool) -> None: ...
        def set_perclos_window(self, _value: float) -> None: ...
        def set_eye_labels(self, _labels: tuple[str, str]) -> None: ...
        def start(self) -> None: ...
        def stop(self) -> None: ...
        def latest(self) -> None: return None

    app._worker_factory = lambda *_args: Minimal()  # type: ignore[assignment]  # noqa: SLF001
    try:
        app.start_measuring()
        assert app._measuring is True  # noqa: SLF001
        assert app._session_path is None  # noqa: SLF001
    finally:
        app.stop_measuring()
        app._worker = None  # noqa: SLF001
        app._worker_factory = CaptureWorker  # noqa: SLF001


# ---------------------------------------------------------------------------
# PLAN-10: the threshold panel, the calibration prompt, calibrate on start
# ---------------------------------------------------------------------------

from blinkdetect.thresholds import ThresholdName, ThresholdSet  # noqa: E402


class _ThresholdWorker:
    """A stand-in that records every threshold request and publishes a set."""

    running = True

    def __init__(self, _settings: Settings, _source: "str | int") -> None:
        self.requests: list[tuple[ThresholdName, float | None]] = []
        self.calibrations = 0
        self.threshold_set = ThresholdSet.from_auto({
            ThresholdName.T_CLOSE: 0.157, ThresholdName.T_OPEN: 0.201,
            ThresholdName.PERCLOS_CLOSED: 0.124, ThresholdName.YAWN_MAR: 0.32,
            ThresholdName.LONG_CLOSURE_WARN_MS: 1000.0,
            ThresholdName.HEAD_DROP_DEG: 15.0,
        }, {ThresholdName.YAWN_MAR: True})

    def set_mirror(self, _value: bool) -> None: ...
    def set_perclos_window(self, _value: float) -> None: ...
    def set_eye_labels(self, _labels: tuple[str, str]) -> None: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def latest(self) -> None: return None

    def start_calibration(self) -> None:
        self.calibrations += 1

    def set_override(self, name: ThresholdName, value: float) -> None:
        self.requests.append((name, value))
        self.threshold_set = self.threshold_set.with_override(name, value)

    def clear_override(self, name: ThresholdName) -> None:
        self.requests.append((name, None))
        self.threshold_set = self.threshold_set.without_override(name)


@pytest.fixture()
def threshold_worker(app: BlinkApp) -> Iterator[_ThresholdWorker]:
    saved = (app._worker_factory, app._status_static)  # noqa: SLF001
    built: list[_ThresholdWorker] = []

    def factory(settings: Settings, source: "str | int") -> _ThresholdWorker:
        built.append(_ThresholdWorker(settings, source))
        return built[-1]

    app._worker_factory = factory  # type: ignore[assignment]  # noqa: SLF001
    try:
        app.start_measuring()
        yield built[-1]
    finally:
        app.stop_measuring()
        app._worker = None  # noqa: SLF001
        app._worker_factory, app._status_static = saved  # noqa: SLF001
        app._refresh_thresholds()  # noqa: SLF001
        app._refresh_status()  # noqa: SLF001


def test_the_threshold_panel_shows_six_rows(app: BlinkApp) -> None:
    panel = app._threshold_panel  # noqa: SLF001
    assert panel.names == tuple(ThresholdName)
    assert len(panel.names) == 6


def test_every_start_arms_the_guided_calibration(
    app: BlinkApp, threshold_worker: _ThresholdWorker
) -> None:
    """`ui.calibrate_on_start`: nobody has to press Kalibrieren."""
    assert Settings().ui.calibrate_on_start is True
    assert threshold_worker.calibrations == 1


def test_the_panel_shows_the_published_values_and_their_tags(
    app: BlinkApp, threshold_worker: _ThresholdWorker
) -> None:
    app._refresh_thresholds()  # noqa: SLF001
    panel = app._threshold_panel  # noqa: SLF001
    assert panel.tag(ThresholdName.T_CLOSE) == app._t("threshold.source.auto")  # noqa: SLF001
    assert panel.tag(ThresholdName.YAWN_MAR) == app._t("threshold.source.fallback")  # noqa: SLF001
    assert panel.text(ThresholdName.T_CLOSE) == ""


def test_typing_a_value_sends_one_override_request(
    app: BlinkApp, threshold_worker: _ThresholdWorker
) -> None:
    panel = app._threshold_panel  # noqa: SLF001
    panel.set_text(ThresholdName.T_CLOSE, "0,150")
    panel.submit(ThresholdName.T_CLOSE)
    assert threshold_worker.requests == [(ThresholdName.T_CLOSE, 0.15)]
    app._refresh_thresholds()  # noqa: SLF001
    assert panel.tag(ThresholdName.T_CLOSE) == app._t("threshold.source.manual")  # noqa: SLF001


def test_auto_clears_the_override(
    app: BlinkApp, threshold_worker: _ThresholdWorker
) -> None:
    panel = app._threshold_panel  # noqa: SLF001
    panel.set_text(ThresholdName.HEAD_DROP_DEG, "20")
    panel.submit(ThresholdName.HEAD_DROP_DEG)
    panel._buttons[ThresholdName.HEAD_DROP_DEG].invoke()  # noqa: SLF001
    assert threshold_worker.requests == [
        (ThresholdName.HEAD_DROP_DEG, 20.0), (ThresholdName.HEAD_DROP_DEG, None)]
    app._refresh_thresholds()  # noqa: SLF001
    assert panel.tag(ThresholdName.HEAD_DROP_DEG) == app._t("threshold.source.auto")  # noqa: SLF001
    assert panel.text(ThresholdName.HEAD_DROP_DEG) == ""


def test_a_value_that_breaks_the_hysteresis_is_refused_with_a_sentence(
    app: BlinkApp, threshold_worker: _ThresholdWorker
) -> None:
    panel = app._threshold_panel  # noqa: SLF001
    panel.set_text(ThresholdName.T_OPEN, "0.1")
    panel.submit(ThresholdName.T_OPEN)
    assert threshold_worker.requests == []
    assert app._status.level == "warning"  # noqa: SLF001
    assert app._status.text == app._t(  # noqa: SLF001
        "threshold.hysteresis", t_close="0.157", t_open="0.100")


def test_text_that_is_not_a_number_is_refused_with_a_sentence(
    app: BlinkApp, threshold_worker: _ThresholdWorker
) -> None:
    panel = app._threshold_panel  # noqa: SLF001
    panel.set_text(ThresholdName.YAWN_MAR, "abc")
    panel.submit(ThresholdName.YAWN_MAR)
    assert threshold_worker.requests == []
    assert app._status.text == app._t("threshold.invalid", value="abc")  # noqa: SLF001


def test_the_panel_without_a_worker_dashes_every_value(app: BlinkApp) -> None:
    app._refresh_thresholds()  # noqa: SLF001
    for label in app._threshold_panel._autos.values():  # noqa: SLF001
        assert label.cget("text") == "—"


def test_the_calibration_prompt_follows_the_phase(app: BlinkApp) -> None:
    from blinkdetect.calibration import CalibrationPhase

    metrics = replace(initial_metrics(), calibration_phase=CalibrationPhase.MOUTH_OPEN,
                      calibration_phase_progress=0.5)
    app.show_metrics(metrics)
    try:
        text = str(app._prompt.cget("text"))  # noqa: SLF001
        assert app._t("calibration.phase.mouth_open") in text  # noqa: SLF001
        assert "50" in text
        app.show_metrics(initial_metrics())
        assert str(app._prompt.cget("text")) == ""  # noqa: SLF001
    finally:
        app._last_metrics = None  # noqa: SLF001
        app._calibrating = False  # noqa: SLF001


# ---------------------------------------------------------------------------
# shutdown — deliberately the last test in the file
# ---------------------------------------------------------------------------

def test_closing_cancels_the_render_loop_and_is_idempotent(
    app: BlinkApp
) -> None:
    """Runs last because it destroys the one window this module has.

    An `after()` callback left pointing at a destroyed window raises inside
    Tk's own event loop, where the application cannot catch it — and the window
    manager can deliver `WM_DELETE_WINDOW` twice while the capture thread is
    still being joined, so a second `destroy()` must be a no-op.
    """
    assert app._tick_id is not None  # noqa: SLF001
    app.on_close()
    assert app._tick_id is None  # noqa: SLF001
    app.on_close()
    assert app._measuring is False  # noqa: SLF001
