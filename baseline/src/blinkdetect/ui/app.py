"""The window. Layout, events and one `after()` loop — nothing else.

`BlinkApp` is the sixth Aufgabe made visible: a live image, every measured
value, the EAR trace with its thresholds, and the controls for calibrating,
resetting, switching the PERCLOS window, mirroring and changing language. It
computes none of it. Frames and `Metrics` arrive from `worker.CaptureWorker`,
strings come from `ui/presenter.py`, and this module decides where they go.

Since PLAN-07 it also carries the seventh: every session records itself to
`data/session_<timestamp>.csv` from the moment Start is pressed, and **CSV-
Export** copies that file and its two companions wherever the user wants them.
Recording is deliberately not a button — a supervisor who measures for a minute
and only then looks for a record button has already lost the minute.

Since PLAN-10 it carries Aufgabe 9 and 11 as well: every Start arms the guided
calibration by itself (`ui.calibrate_on_start`), whose prompt runs above the
picture phase by phase; a **Grenzwerte** panel under the trace shows every
threshold with its automatic value and takes a manual one; and the value
panels show the head posture, the closure in progress and the head drops.

    app = BlinkApp(Settings.load(), source_spec="0")
    app.mainloop()

Five rules hold the interface together, and each one is a bug that was going to
happen otherwise.

**Only this thread touches a widget.** The capture thread publishes into a
queue; `_tick()` polls it every 15 ms and is the single place where anything is
drawn. Tk is not thread-safe, and a widget updated from a second thread fails
rarely and unreproducibly, which is the worst kind of failure to own.

**The camera is opened by the worker, never here.** `CAP_MSMF` needs about
3.5 s to hand over a first frame on this machine. Those seconds are spent in
the worker while the window keeps redrawing and shows "Kamera wird geöffnet …".

**`self._photo` is an attribute.** An `ImageTk.PhotoImage` held only in a local
variable is garbage-collected the moment the function returns, and Tk then
draws nothing — the classic black or flickering video pane.

**Language is a loop, not a pile of assignments.** Every translatable widget is
registered with its key in `_texts`, so `set_language()` walks one list. A
label that is missed there is a label that stays German in English mode, and
nobody notices until a screenshot.

**Closing the window stops the thread first.** `WM_DELETE_WINDOW` joins the
worker before `destroy()`, so the process really exits and the camera light
really goes out. `tests/test_worker.py` asserts the thread is gone from
`threading.enumerate()` after `stop()`; that is the same path this takes.
"""
from __future__ import annotations

import tkinter as tk
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Callable, Final, Sequence

import cv2
from PIL import Image, ImageTk

from blinkdetect.config import REPO_ROOT, Settings
from blinkdetect.errors import LocalizedError
from blinkdetect.fatigue import FatigueResult
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, Lang, Translator
from blinkdetect.pipeline import Metrics
from blinkdetect.recorder import (
    SessionRecorder,
    copy_session,
    dialect_for,
    session_filename,
)
from blinkdetect.ui.camera_picker import CameraPickerDialog
from blinkdetect.ui.fatigue import FatiguePanel, WeightsDialog
from blinkdetect.thresholds import ThresholdName, ThresholdSet
from blinkdetect.ui.presenter import (
    DisplayValues,
    StatusLevel,
    calibration_prompt,
    format_metrics,
    format_thresholds,
    parse_threshold,
)
from blinkdetect.ui.widgets import EarGraph, StatusBar, ThresholdPanel, ValuePanel
from blinkdetect.worker import CaptureWorker, WorkerUpdate

TICK_MS: Final[int] = 15
"""Poll interval of the render loop.

About 66 Hz against a producer running at 30, so a frame waits at most half a
frame interval before it is drawn. Polling is used rather than a callback from
the worker because a callback would run on the capture thread, and the first
rule of this module is that it must not."""

WINDOW_CHOICES: Final[tuple[int, int]] = (30, 60)
LANGUAGE_LABELS: Final[dict[str, Lang]] = {"DE": "de", "EN": "en"}

DIALECT_KEYS: Final[dict[str, str]] = {
    "excel_de": "csv.dialect_excel_de",
    "standard": "csv.dialect_standard",
}
"""Dialect name → the catalogue key naming it in the selector.

Built from `recorder.DIALECTS` rather than beside it would be neater, but the
*order* in the combobox is a presentation decision: German Excel first, because
it is the default this deliverable is judged in."""

DATA_DIR: Final[Path] = REPO_ROOT / "data"
"""Where a session records to while it runs.

Recording starts automatically with the measurement and always writes here; the
export button then copies the finished files wherever the user wants them. That
separation is what makes "I forgot to press record" impossible."""

EXPORT_PREFIX: Final[str] = "blinzeln"
"""Default stem offered in the save dialog, per PLAN-07."""

FLASH_MS: Final[int] = 8000
"""How long an export message holds the status line before the previous state
comes back. Long enough to read a path, short enough not to hide the next
warning."""

DEFAULT_SIZE: Final[tuple[int, int]] = (1120, 800)
"""What the window would like to be: 640x480 at about 1.2x, the two value
panels beside it and the trace underneath, without anything being cramped."""

MIN_WIDTH: Final[int] = 880
MIN_HEIGHT: Final[int] = 680
"""Measured with `winfo_reqheight()`: the window asks for 587 px once the
mouth values and the second toolbar row are in, in German and in English.
560 would have clipped the bottom of the value panels at the smallest size.

PLAN-10 added four rows to the value panels (posture, closure in progress,
last long closure, head drops) and the threshold panel under the trace; the
window then asks for **675 px** in both languages, driven by the right-hand
column (570 px against 422 px on the left). 680 keeps that visible and still
fits the 960 px desktop this was measured on, whose usable height after
`SCREEN_MARGIN` is 832 px."""
SCREEN_MARGIN: Final[tuple[int, int]] = (48, 128)
"""…and what it settles for: the screen minus room for a taskbar.

Measured rather than assumed. Tk reports this desktop as 1707x960, but the
window manager cascaded an 800 px window to y = 152 and the bottom 40 px —
the status bar, where every warning in this application appears — opened
underneath the taskbar. The window is therefore both clamped *and* positioned,
because a size alone does not decide where the bottom edge lands."""

START_POSITION: Final[tuple[int, int]] = (24, 16)

PROMPT_FONT_SIZE: Final[int] = 11
"""The calibration prompt is read from a metre away while blinking at the
camera, so it is a size larger than the panels."""

VIDEO_BACKGROUND: Final[str] = "#101010"
"""Behind the picture. Near-black so the letterboxing around a 4:3 frame in a
wider pane reads as the edge of the image rather than as part of the window."""

MEASUREMENT_ROWS: Final[tuple[tuple[str, str], ...]] = (
    ("hud.ear_right", "ear_right"),
    ("hud.ear_left", "ear_left"),
    ("hud.ear_mean", "ear_mean"),
    ("hud.openness", "openness"),
    ("blink.state", "eye_state"),
    ("perclos.label", "perclos"),
    ("perclos.window", "perclos_window"),
    ("perclos.valid_frames", "valid_frames"),
    ("hud.mar", "mar"),
    ("mouth.state", "mouth_state"),
    ("hud.pose", "posture"),
    ("blink.closure_duration", "closure"),
)
"""Left panel: what this frame measured. Anatomical order — the person's right
eye first, matching the eye labels drawn on the image — then the mouth."""

SESSION_ROWS: Final[tuple[tuple[str, str], ...]] = (
    ("blink.count", "blink_count"),
    ("blink.last_duration", "last_duration"),
    ("blink.per_minute", "blinks_per_minute"),
    ("blink.long_closure", "long_closures"),
    ("yawn.count", "yawn_count"),
    ("yawn.last_duration", "last_yawn_duration"),
    ("blink.last_long_closure", "last_long_closure"),
    ("posture.head_drops", "head_drops"),
    ("hud.face", "face_status"),
    ("hud.fps", "fps"),
    ("hud.resolution", "resolution"),
)
"""Right panel: what the whole session has accumulated, plus the two numbers
that say whether it can be trusted at all."""

VIDEO_PATTERNS: Final[str] = "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v"
"""What the open dialog offers by default. Anything OpenCV can decode works
through "all files" as well; `VideoFileSource.open` proves it with a first
frame before the session starts."""

CLOSE_KEYS: Final[tuple[str, ...]] = ("<Escape>", "<KeyPress-q>", "<KeyPress-Q>")
"""The keys every step script closes its window on, so the GUI answers to the
same ones. Bound on the main window only: the camera picker is a `Toplevel`
with bindings of its own, and Escape there closes the dialog, not the app."""

WorkerFactory = Callable[[Settings, "str | int"], CaptureWorker]


class BlinkApp(tk.Tk):
    """The main window.

    Constructing it opens nothing: no camera, no model, no thread. That is what
    makes the window appear instantly and what lets `tests/test_app_smoke.py`
    build the whole layout on a machine with no webcam.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        source_spec: str | int = 0,
        language: Lang | None = None,
        worker_factory: WorkerFactory | None = None,
    ) -> None:
        super().__init__()
        self._settings = settings if settings is not None else Settings()
        self._source_spec = source_spec
        self._worker_factory = worker_factory or CaptureWorker
        self._is_camera_source = str(source_spec).strip().isdigit()
        """Whether `source_spec` names a device rather than a recorded file.
        Changed by the two source controls: picking a camera makes it `True`,
        opening a video file makes it `False`."""

        chosen = language or self._settings.ui.language
        self._t = Translator(chosen if chosen in LANGUAGES else DEFAULT_LANGUAGE)

        self._worker: CaptureWorker | None = None
        self._measuring = False
        self._opening = False
        self._calibrating = False
        self._last_metrics: Metrics | None = None
        self._session_path: Path | None = None
        """Where the running — or most recent — session was recorded to.

        The export copies from here rather than re-deriving anything, so what
        lands on the user's disk is byte-for-byte what the measurement wrote."""
        self._recorded_rows = 0
        self._dialect_name = self._settings.csv.dialect
        self._photo: ImageTk.PhotoImage | None = None
        """Held as an attribute, not a local. See the module docstring."""
        self._tick_id: str | None = None
        self._closed = False
        self._status_static: tuple[str, dict[str, object], StatusLevel] | None = (
            ("ui.ready", {}, "ok"))

        # Every widget whose text comes from the catalogue, paired with its key
        # and the suffix it is drawn with. `set_language()` is a loop over this
        # list; a caption that carries its colon only in `_build_toolbar()`
        # would quietly lose it on the first language switch.
        self._texts: list[tuple[tk.Widget, str, str]] = []

        self.title(self._t("app.title"))
        self.geometry(self.initial_geometry())
        self.minsize(MIN_WIDTH, MIN_HEIGHT)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        for sequence in CLOSE_KEYS:
            self.bind(sequence, self._on_close_key)

        self._build_toolbar()
        self._build_status()
        self._build_body()

        self.show_values(format_metrics(None, self._t))
        self._refresh_thresholds()
        self._refresh_status()
        self._tick_id = self.after(TICK_MS, self._tick)

    # -- layout --------------------------------------------------------------

    def initial_geometry(self) -> str:
        """`WxH` for the first appearance: the preferred size, or the screen.

        A window that opens larger than the desktop — or that a window manager
        cascades downwards — puts its status bar behind the taskbar, and the
        status bar is where every warning in this application appears. The user
        may resize and move it afterwards; only the first appearance is
        decided here.
        """
        wanted_width, wanted_height = DEFAULT_SIZE
        margin_x, margin_y = SCREEN_MARGIN
        width = min(wanted_width,
                    max(MIN_WIDTH, self.winfo_screenwidth() - margin_x))
        height = min(wanted_height,
                     max(MIN_HEIGHT, self.winfo_screenheight() - margin_y))
        left, top = START_POSITION
        return f"{width}x{height}+{left}+{top}"

    def _build_toolbar(self) -> None:
        """Controls along the top, in the order of a session: start, calibrate,
        reset, then the settings that change how it is displayed."""
        bar = ttk.Frame(self, padding=(8, 6))
        bar.pack(side=tk.TOP, fill=tk.X)

        self._toggle_button = ttk.Button(
            bar, text=self._t("ui.start"), width=12, command=self.toggle)
        self._toggle_button.pack(side=tk.LEFT)

        # The two source controls. Both need the source free — disabled while
        # a session runs, on the same "greyed out for a visible reason"
        # principle as Kalibrieren and Zurücksetzen below. Either one also
        # switches the source: a camera picked after a clip returns the
        # window to the live picture, and a clip opened after the camera
        # replaces it.
        self._camera_button = ttk.Button(
            bar, width=14, command=self._open_camera_picker)
        self._camera_button.pack(side=tk.LEFT, padx=(6, 0))
        self._register_text(self._camera_button, "ui.select_camera")

        self._video_button = ttk.Button(
            bar, width=17, command=self.open_video)
        self._video_button.pack(side=tk.LEFT, padx=(6, 0))
        self._register_text(self._video_button, "ui.open_video")

        # Disabled until something is running: calibrating needs frames, and a
        # button that silently does nothing is worse than one that is greyed
        # out for a visible reason.
        self._calibrate_button = ttk.Button(
            bar, width=14, command=self.start_calibration, state=tk.DISABLED)
        self._calibrate_button.pack(side=tk.LEFT, padx=(6, 0))
        self._register_text(self._calibrate_button, "ui.calibrate")

        # Disabled for the same reason as Kalibrieren: with no worker running
        # there are no counters to clear, and a button that visibly does
        # nothing when pressed is worse than one that says so first.
        self._reset_button = ttk.Button(
            bar, width=14, command=self.reset_measurement, state=tk.DISABLED)
        self._reset_button.pack(side=tk.LEFT, padx=(6, 0))
        self._register_text(self._reset_button, "ui.reset")

        ttk.Separator(bar, orient=tk.VERTICAL).pack(
            side=tk.LEFT, fill=tk.Y, padx=10, pady=2)

        window_caption = ttk.Label(bar)
        window_caption.pack(side=tk.LEFT)
        self._register_text(window_caption, "perclos.window", suffix=":")
        self._window_var = tk.IntVar(value=int(self._settings.perclos.window_s))
        for seconds in WINDOW_CHOICES:
            key = f"ui.window_{seconds}"
            radio = ttk.Radiobutton(
                bar, value=seconds, variable=self._window_var,
                command=self._on_window_changed)
            radio.pack(side=tk.LEFT, padx=(6, 0))
            self._register_text(radio, key)

        ttk.Separator(bar, orient=tk.VERTICAL).pack(
            side=tk.LEFT, fill=tk.Y, padx=10, pady=2)

        self._mirror_var = tk.BooleanVar(value=True)
        mirror = ttk.Checkbutton(
            bar, variable=self._mirror_var, command=self._on_mirror_changed)
        mirror.pack(side=tk.LEFT)
        self._register_text(mirror, "ui.mirror")

        # Second row, packed right to left: the export button, the dialect
        # it exports in, and the language selector. A row of its own because
        # one row no longer fits: with the video button the controls need
        # 1223 px in German against the 1120 px the window opens at, and the
        # part that was cut off was the export — measured, not estimated.
        output_bar = ttk.Frame(self, padding=(8, 0, 8, 6))
        output_bar.pack(side=tk.TOP, fill=tk.X)

        # The export button stays disabled until a session has actually
        # written a row — offering an export of nothing would produce a "file
        # not found" for a control that looked ready.
        self._export_button = ttk.Button(
            output_bar, width=14, command=self.export_csv, state=tk.DISABLED)
        self._export_button.pack(side=tk.RIGHT)
        self._register_text(self._export_button, "ui.export_csv")

        self._dialect_box = ttk.Combobox(
            output_bar, values=self._dialect_labels(), width=15, state="readonly")
        self._dialect_box.set(self._t(DIALECT_KEYS[self._dialect_name]))
        self._dialect_box.bind("<<ComboboxSelected>>", self._on_dialect_selected)
        self._dialect_box.pack(side=tk.RIGHT, padx=(6, 8))

        dialect_caption = ttk.Label(output_bar)
        dialect_caption.pack(side=tk.RIGHT, padx=(12, 0))
        self._register_text(dialect_caption, "csv.dialect", suffix=":")

        self._language_box = ttk.Combobox(
            output_bar, values=list(LANGUAGE_LABELS), width=4, state="readonly")
        self._language_box.set(self._t.language.upper())
        self._language_box.bind("<<ComboboxSelected>>", self._on_language_selected)
        self._language_box.pack(side=tk.RIGHT, padx=(6, 0))

        language_caption = ttk.Label(output_bar)
        language_caption.pack(side=tk.RIGHT, padx=(12, 0))
        self._register_text(language_caption, "app.language", suffix=":")

        # Not registered in `_texts`: it carries a row count, so it is
        # re-rendered from its key on every tick and on a language switch
        # rather than set once.
        self._recording_label = ttk.Label(output_bar, text="")
        self._recording_label.pack(side=tk.RIGHT, padx=(12, 0))

    def _build_status(self) -> None:
        """Packed before the body so the body cannot squeeze it off screen."""
        self._status = StatusBar(self)
        self._status.pack(side=tk.BOTTOM, fill=tk.X)

    def _build_body(self) -> None:
        """Video on the left with the trace beneath it, values on the right."""
        body = ttk.Frame(self, padding=(8, 0, 8, 8))
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        right = ttk.Frame(body)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        self._fatigue_panel = FatiguePanel(right, self._t, self.open_weights)
        self._fatigue_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))

        self._measurement_panel = ValuePanel(
            right, "ui.measurements", MEASUREMENT_ROWS, self._t, padding=(0, 4))
        self._measurement_panel.pack(side=tk.TOP, fill=tk.X)
        self._session_panel = ValuePanel(
            right, "ui.session", SESSION_ROWS, self._t, padding=(0, 4))
        self._session_panel.pack(side=tk.TOP, fill=tk.X, pady=(10, 0))

        left = ttk.Frame(body)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # The prompt of the guided calibration, above the picture the person
        # is looking at. Empty — but present, so the layout does not jump —
        # whenever no calibration is running.
        self._prompt = ttk.Label(left, text="", anchor="center",
                                 font=("TkDefaultFont", PROMPT_FONT_SIZE, "bold"))
        self._prompt.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))

        self._threshold_panel = ThresholdPanel(
            left, self._t, on_set=self.set_threshold,
            on_clear=self.clear_threshold, padding=(0, 2))
        self._threshold_panel.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0))

        self._graph_frame = ttk.LabelFrame(
            left, text=self._graph_title(), padding=(4, 2))
        self._graph_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0))
        self._graph = EarGraph(
            self._graph_frame, graph_seconds=self._settings.ui.graph_seconds)
        self._graph.pack(fill=tk.BOTH, expand=True)

        # The holder takes its size from the layout and the picture is *placed*
        # inside it, centred. Packing the image label instead would make the
        # holder as large as the last frame drawn, which enlarges the box the
        # next frame is scaled into — a window that grows by itself until it
        # fills the screen. `pack_propagate(False)` says the same thing a
        # second time, so a later change from `place` to `pack` cannot
        # reintroduce it silently.
        self._video_holder = tk.Frame(left, background=VIDEO_BACKGROUND)
        self._video_holder.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self._video_holder.pack_propagate(False)
        self._video_label = tk.Label(
            self._video_holder, background=VIDEO_BACKGROUND, borderwidth=0)
        self._video_label.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

    def _register_text(self, widget: tk.Widget, key: str, suffix: str = "") -> None:
        """Sets a widget's text now and remembers how to set it again.

        One call site for both, so a caption cannot be worded one way at build
        time and another way after the language switch. The name is not
        `_register`: `tkinter.Misc` already owns that, and shadowing it breaks
        `protocol()` before the window has a single widget in it.
        """
        widget.configure(text=self._t(key) + suffix)  # type: ignore[call-arg]
        self._texts.append((widget, key, suffix))

    def _graph_title(self) -> str:
        return self._t("ui.signal", seconds=f"{self._graph_seconds():.0f}")

    def _graph_seconds(self) -> float:
        return float(self._settings.ui.graph_seconds)

    # -- controls ------------------------------------------------------------

    def toggle(self) -> None:
        """Start or Stopp, whichever the button currently offers."""
        if self._measuring:
            self.stop_measuring()
        else:
            self.start_measuring()

    def start_measuring(self) -> None:
        """Builds a fresh worker and starts it.

        A new one every time on purpose: a thread that has finished cannot be
        restarted, and reusing the object is how a half-released camera handle
        survives a Stopp/Start cycle.
        """
        if self._measuring:
            return
        worker = self._worker_factory(self._settings, self._source_spec)
        worker.set_mirror(bool(self._mirror_var.get()))
        worker.set_perclos_window(float(self._window_var.get()))
        worker.set_eye_labels(self._eye_labels())
        if self._settings.ui.calibrate_on_start and hasattr(
                worker, "start_calibration"):
            # Armed before the thread starts, so it is applied before the first
            # frame: every session calibrates without anybody pressing a
            # button, and `Kalibrieren` stays for a second attempt.
            worker.start_calibration()
        self._start_recording(worker)
        self._worker = worker
        self._measuring = True
        self._opening = True
        self._calibrating = False
        self._last_metrics = None
        self._fatigue_panel.show(FatigueResult())
        self._graph.clear()
        # A new worker is a new session: a new pipeline, new counters and the
        # fallback thresholds again. The panels are dashed out to say so —
        # leaving the previous session's PERCLOS next to an empty video pane
        # would present a stale number as a current one.
        self.show_values(format_metrics(None, self._t))
        worker.start()

        self._toggle_button.configure(text=self._t("ui.stop"))
        self._toggle_button.configure(state=tk.DISABLED)
        self._calibrate_button.configure(state=tk.NORMAL)
        self._reset_button.configure(state=tk.NORMAL)
        self._set_source_controls(tk.DISABLED)
        self._set_static_status("camera.opening", {}, "ok")

    def stop_measuring(self) -> None:
        """Stops the worker and leaves the last picture where it was.

        The frame is deliberately not cleared: after Stopp the supervisor is
        usually reading the panel, and blanking the video would suggest the
        measurement was discarded as well.
        """
        worker = self._worker
        if worker is not None:
            worker.stop()
            worker.latest()  # drop anything published during the join
        self._measuring = False
        self._opening = False
        self._calibrating = False
        self._toggle_button.configure(text=self._t("ui.start"))
        self._toggle_button.configure(state=tk.NORMAL)
        self._calibrate_button.configure(state=tk.DISABLED)
        self._reset_button.configure(state=tk.DISABLED)
        self._set_source_controls(tk.NORMAL)
        self._set_static_status("ui.stopped", {}, "ok")

    @property
    def measuring(self) -> bool:
        """Whether a worker is running behind this window.

        Read-only, and the only way anything outside the class may ask. A
        recorded clip ends by itself, `_tick()` treats that exactly like Stopp,
        and `scripts/run_all_steps.py` watches this flag to know the window has
        finished with the clip rather than guessing at a duration.
        """
        return self._measuring

    @property
    def last_metrics(self) -> Metrics | None:
        """The most recent frame's measurements, or `None` before the first.

        The same object the panels were rendered from — exposed, not
        recomputed, so a caller cannot report a number the window never showed.
        """
        return self._last_metrics

    def start_calibration(self) -> None:
        """The whole guided sequence again: eyes, closed mouth, open mouth.

        Manual thresholds survive it — only the automatic values are replaced,
        and the panel keeps showing both.
        """
        if self._worker is None:
            return
        self._worker.start_calibration()
        self._graph.clear()
        self._calibrate_button.configure(state=tk.DISABLED)

    # -- the threshold panel -------------------------------------------------

    def open_weights(self) -> WeightsDialog:
        """Open the modal editor using the current persisted settings."""
        return WeightsDialog(self, self._settings, self._t, self._save_weights)

    def _save_weights(self, settings: Settings) -> None:
        self._settings = settings
        if self._worker is not None:
            self._worker.set_fatigue_settings(settings.fatigue)

    def set_threshold(self, name: ThresholdName, text: str) -> None:
        """What was typed into one threshold box, sent as one override request.

        Checked here against the set the worker last published, so a value
        that is not a number or that would invert the hysteresis is refused
        with a sentence at once rather than a frame later. The worker checks
        again, because an automatic value may move in between.
        """
        worker = self._worker
        if worker is None or not hasattr(worker, "set_override"):
            return
        value = parse_threshold(text)
        if value is None:
            self._flash_status("threshold.invalid", {"value": text}, "warning")
            return
        current: ThresholdSet | None = getattr(worker, "threshold_set", None)
        if current is not None:
            try:
                current.with_override(name, value)
            except LocalizedError as exc:
                self._flash_status(exc.key, dict(exc.params), "warning")
                return
        worker.set_override(name, value)

    def clear_threshold(self, name: ThresholdName) -> None:
        """"↺ auto": back to the automatic value."""
        worker = self._worker
        if worker is None or not hasattr(worker, "clear_override"):
            return
        worker.clear_override(name)

    def _refresh_thresholds(self) -> None:
        """Redraws the threshold panel from the worker's published set."""
        worker = self._worker
        current = None if worker is None else getattr(worker, "threshold_set", None)
        self._threshold_panel.show(format_thresholds(current, self._t))

    def reset_measurement(self) -> None:
        """Zeroes the counters and the PERCLOS window; keeps the calibration.

        The two are separate buttons because they cost different things: this
        one is instant, a recalibration costs the user ten seconds.
        """
        if self._worker is None:
            return
        self._worker.reset_measurement()
        self._graph.clear()

    def _open_camera_picker(self) -> None:
        """Opens the device picker and keeps Start locked until it is done.

        The camera button is already disabled while a worker holds the camera,
        so a scan never competes with a running session. The reverse matters
        just as much: the scan thread holds each device for up to seconds, and
        a Cancel pressed mid-scan must not let Start open a camera the scan
        still has. The dialog calls `on_closed` only once its thread is
        finished, and Start comes back then and not before.
        """
        self._toggle_button.configure(state=tk.DISABLED)
        self._set_source_controls(tk.DISABLED)
        CameraPickerDialog(
            self, self._t,
            on_selected=self._on_camera_selected,
            on_closed=self._on_camera_picker_closed)

    def _on_camera_picker_closed(self) -> None:
        """The scan thread has ended and the dialog is gone: devices are free."""
        if self._measuring:
            return
        self._toggle_button.configure(state=tk.NORMAL)
        self._set_source_controls(tk.NORMAL)

    def _on_camera_selected(self, index: int) -> None:
        """Persists the chosen device as `camera.index`, for this run and
        every one after — the whole point of the picker is not having to
        repeat the choice the next time the window opens.

        The choice applies to this run even when it cannot be saved: the
        packaged build writes next to its .exe, and a copy installed under a
        read-only folder must still let the operator pick a camera — it only
        has to say that the choice will not survive a restart.
        """
        # `prefer_front` is cleared: from now on the operator's explicit
        # choice decides, not a guess from a device name.
        self._settings = replace(
            self._settings,
            camera=replace(self._settings.camera, index=index, prefer_front=False))
        self._source_spec = str(index)
        self._is_camera_source = True
        try:
            self._settings.save()
        except OSError as exc:
            self._flash_status(
                "camera.picker_not_saved", {"index": index, "error": str(exc)},
                "warning")
            return
        self._flash_status("camera.picker_selected", {"index": index}, "ok")

    def open_video(self, path: str | None = None) -> None:
        """Analyses a recorded clip instead of the camera, starting at once.

        Exactly the route `--source <file>` takes: the worker opens it as a
        `VideoFileSource` and times it in media time (`camera.frame_clock`),
        so durations, blinks per minute and PERCLOS are those of the recording
        however fast it decodes. The session is recorded like a live one, and
        its CSV names the file in the source column. When the clip ends the
        results stay on screen and the export stays available.

        `path` is the test seam; `None` asks the operator.
        """
        if self._measuring:
            return
        chosen = path
        if chosen is None:
            chosen = filedialog.askopenfilename(
                parent=self, title=self._t("ui.open_video"),
                filetypes=[(self._t("ui.video_files"), VIDEO_PATTERNS),
                           (self._t("ui.all_files"), "*.*")])
        if not chosen:
            return  # the dialog was cancelled; nothing to say about that
        self._source_spec = str(chosen)
        self._is_camera_source = False
        self.start_measuring()

    def _set_source_controls(self, state: str) -> None:
        """Camera picker and video button move together: both change the
        source, so both need it free."""
        self._camera_button.configure(state=state)
        self._video_button.configure(state=state)

    # -- recording and export ------------------------------------------------

    def _start_recording(self, worker: CaptureWorker) -> None:
        """Points a fresh worker at a new session file.

        Recording is not a button. It starts with the measurement, into
        `data/session_<YYYYMMDD_HHMMSS>.csv`, because the alternative is a
        supervisor who measures for a minute and then discovers there is
        nothing to export.

        The translator is a **copy** taken now. Column headers are written once,
        in the constructor, so a language switched halfway through a session
        cannot make the file's header disagree with its own sidecar — which
        records the language the copy was taken in.
        """
        if not hasattr(worker, "set_recorder_factory"):
            # A stand-in worker from a test. Recording is optional; measuring
            # is not, so this must not be an error.
            self._session_path = None
            return
        base = DATA_DIR / session_filename(datetime.now())
        settings, language = self._settings, self._t.language
        dialect = dialect_for(self._dialect_name)
        worker.set_recorder_factory(
            lambda: SessionRecorder(base, Translator(language), settings, dialect))
        self._session_path = base
        self._recorded_rows = 0

    def export_csv(self, target: str | None = None) -> None:
        """Copies the session's three files where the user asks for them.

        `target` is a parameter so the export can be driven without a modal
        dialog — `tests/test_app_smoke.py` uses that. Left `None`, the save
        dialog is opened.

        A running session is flushed first: the recorder buffers ten rows at a
        time and its sidecar is written on close, so an export taken mid-session
        without the flush would copy a truncated file and no metadata at all.
        """
        base = self._session_path
        if base is None:
            return
        if self._worker is not None:
            self._worker.flush_recording()

        if target is None:
            target = filedialog.asksaveasfilename(
                parent=self, title=self._t("ui.export_csv"),
                defaultextension=".csv",
                initialfile=self._export_filename(),
                initialdir=str(DATA_DIR),
                filetypes=[("CSV", "*.csv")])
        if not target:
            return  # the dialog was cancelled; nothing to say about that

        try:
            copy_session(base, Path(target))
        except PermissionError:
            # The classic: the file is still open in Excel. Windows refuses the
            # write and the user needs to be told what to do, not shown a
            # traceback in a console they are not looking at.
            self._flash_status("csv.file_locked", {"path": target}, "error")
            return
        except OSError as exc:
            self._flash_status("csv.export_failed", {"error": str(exc)}, "error")
            return
        self._flash_status(
            "csv.exported", {"path": target, "rows": self._recorded_rows}, "ok")

    def _export_filename(self) -> str:
        """`blinzeln_<timestamp>.csv`, the name the save dialog offers."""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{EXPORT_PREFIX}_{stamp}.csv"

    def _dialect_labels(self) -> list[str]:
        """The selector's entries, translated, German Excel first."""
        return [self._t(DIALECT_KEYS[name]) for name in DIALECT_KEYS]

    def _on_dialect_selected(self, _event: object = None) -> None:
        """Maps the chosen label back onto a dialect name.

        By label rather than by index because the labels are translated and the
        index would silently mean a different dialect after a language switch.
        A session already running keeps the dialect it started in — its header
        is already on disk.
        """
        chosen = self._dialect_box.get()
        for name, key in DIALECT_KEYS.items():
            if self._t(key) == chosen:
                self._dialect_name = name
                return

    def _refresh_recording(self) -> None:
        """Shows how many rows the session has written, and enables the export.

        Enabled on the first row rather than on Start: the file is created by
        the capture thread, and a button offered before it exists would produce
        a "file not found" from a control that looked ready.
        """
        worker = self._worker
        if worker is not None and hasattr(worker, "recorded_rows"):
            self._recorded_rows = int(worker.recorded_rows)
        if self._session_path is None or self._recorded_rows <= 0:
            self._recording_label.configure(text="")
            return
        self._recording_label.configure(
            text=self._t("csv.recording", rows=self._recorded_rows))
        self._export_button.configure(state=tk.NORMAL)

    def _on_window_changed(self) -> None:
        if self._worker is not None:
            self._worker.set_perclos_window(float(self._window_var.get()))

    def _on_mirror_changed(self) -> None:
        if self._worker is not None:
            self._worker.set_mirror(bool(self._mirror_var.get()))

    def _on_language_selected(self, _event: object = None) -> None:
        self.set_language(LANGUAGE_LABELS.get(self._language_box.get(), "de"))

    def set_language(self, language: Lang) -> None:
        """Re-renders every piece of text in the window, immediately.

        Including the button captions, the panel titles and the status line —
        the status line matters most, because it is the one string that was
        produced from a key several frames ago and would otherwise stay in the
        old language until the next event.
        """
        if language not in LANGUAGES:
            return
        self._t.language = language
        self._language_box.set(language.upper())

        self.title(self._t("app.title"))
        for widget, key, suffix in self._texts:
            widget.configure(text=self._t(key) + suffix)  # type: ignore[call-arg]
        self._toggle_button.configure(
            text=self._t("ui.stop" if self._measuring else "ui.start"))
        self._graph_frame.configure(text=self._graph_title())
        self._measurement_panel.retranslate(self._t)
        self._session_panel.retranslate(self._t)
        self._threshold_panel.retranslate(self._t)
        self._fatigue_panel.retranslate(self._t)
        self._refresh_thresholds()
        self._prompt.configure(text=calibration_prompt(self._last_metrics, self._t))
        # The dialect selector holds translated labels, so both its list and
        # its current entry have to be rewritten — setting only the list would
        # leave the old language's word selected and unmatchable.
        self._dialect_box.configure(values=self._dialect_labels())
        self._dialect_box.set(self._t(DIALECT_KEYS[self._dialect_name]))
        self._refresh_recording()
        if self._worker is not None:
            self._worker.set_eye_labels(self._eye_labels())

        self.show_values(format_metrics(
            self._last_metrics, self._t, self._resolution()))
        self._refresh_status()

    # -- the render loop -----------------------------------------------------

    def _tick(self) -> None:
        """Polls the worker and redraws. The only place widgets are written."""
        self._tick_id = None
        worker = self._worker
        if worker is not None:
            update = worker.latest()
            if update is not None:
                self._render(update)
            self._refresh_recording()
            take = getattr(worker, "take_override_error", None)
            refused = take() if take is not None else None
            if refused is not None:
                self._flash_status(refused[0], refused[1], "warning")
            if self._measuring and not worker.running:
                # The thread ended on its own: the end of a video file, or a
                # camera that stopped delivering. Treat it exactly like Stopp.
                self.stop_measuring()
        self._tick_id = self.after(TICK_MS, self._tick)

    def _render(self, update: WorkerUpdate) -> None:
        """One `WorkerUpdate` on screen."""
        if update.error_key is not None:
            self._show_error(update.error_key, update.error_params)
            return

        if update.opening:
            self._opening = True
            self._toggle_button.configure(state=tk.DISABLED)
            self._set_static_status("camera.opening", {}, "ok")
            return

        if self._opening:
            self._opening = False
            self._toggle_button.configure(state=tk.NORMAL)
            self._status_static = None

        if update.frame is not None:
            self.show_frame(update.frame)
        if update.metrics is not None:
            self.show_metrics(update.metrics)

    def show_frame(self, frame: "cv2.typing.MatLike") -> None:
        """Draws one BGR frame, scaled to the video area and keeping its shape.

        The worker has already overlaid and mirrored it; the only thing decided
        here is how many pixels of the window it gets.
        """
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        box_width = max(1, int(self._video_holder.winfo_width()))
        box_height = max(1, int(self._video_holder.winfo_height()))
        scale = min(box_width / image.width, box_height / image.height)
        if scale > 0.0 and abs(scale - 1.0) > 0.01:
            image = image.resize(
                (max(1, int(image.width * scale)),
                 max(1, int(image.height * scale))),
                Image.BILINEAR)
        self._photo = ImageTk.PhotoImage(image)
        self._video_label.configure(image=self._photo)

    def show_metrics(self, metrics: Metrics) -> None:
        """Writes one frame's measurement into the panels, graph and status."""
        self._last_metrics = metrics
        self._fatigue_panel.show(metrics.fatigue, metrics.status_key == "fatigue.warmup")
        self.show_values(format_metrics(metrics, self._t, self._resolution()))

        # The pair the counter is using, which follows the tracked baseline;
        # `thresholds` is the calibration itself and stays in the sidecar.
        thresholds = (
            self._worker.blink_thresholds if self._worker is not None else None)
        if thresholds is not None:
            self._graph.set_thresholds(
                thresholds.t_close, thresholds.t_open, thresholds.ear_open)
        self._graph.push(metrics.timestamp, metrics.ear_mean)
        self._graph.redraw()
        self._refresh_thresholds()
        self._prompt.configure(text=calibration_prompt(metrics, self._t))

        # The whole guided sequence, not only the eye phase: pressing
        # Kalibrieren during the mouth phases would restart what the person
        # is in the middle of doing.
        calibrating = metrics.calibration_phase is not None
        if calibrating != self._calibrating:
            self._calibrating = calibrating
            self._calibrate_button.configure(
                state=tk.DISABLED if calibrating else tk.NORMAL)
        self._refresh_status()

    def show_values(self, values: DisplayValues) -> None:
        """Fills both panels from one already-formatted object."""
        self._measurement_panel.show(values)
        self._session_panel.show(values)

    def _show_error(self, key: str, params: dict[str, object]) -> None:
        """A failed capture: name it, stop, and take the stale frame down.

        Leaving the last picture up would be worse than a blank pane here — a
        frozen image of a face is indistinguishable from a live one, and the
        whole point of the message is that nothing is being measured any more.
        """
        self._photo = None
        self._video_label.configure(image="")
        self._measuring = False
        self._opening = False
        self._calibrating = False
        if self._worker is not None:
            self._worker.stop()
        self._toggle_button.configure(text=self._t("ui.start"))
        self._toggle_button.configure(state=tk.NORMAL)
        self._calibrate_button.configure(state=tk.DISABLED)
        self._reset_button.configure(state=tk.DISABLED)
        self._set_source_controls(tk.NORMAL)
        self._set_static_status(key, params, "error")

    # -- status line ---------------------------------------------------------

    def _set_static_status(
        self, key: str, params: dict[str, object], level: StatusLevel
    ) -> None:
        """Pins a message that does not come from a frame — ready, stopped,
        opening, or a capture error. It survives a language switch because the
        key is kept rather than the sentence."""
        self._status_static = (key, dict(params), level)
        self._refresh_status()

    def _flash_status(
        self, key: str, params: dict[str, object], level: StatusLevel
    ) -> Callable[[], None]:
        """Pins a message for `FLASH_MS`, then puts back whatever it replaced.

        The export result belongs in the status line — it is the answer to a
        button the user just pressed — but it must not sit there for the rest
        of the session in front of "Kopf zu stark gedreht". Restoring the
        previous pin rather than clearing it is what keeps "Gestoppt" from
        turning into a stale per-frame warning eight seconds after a stop.

        Returns the restore callable, so a test can run the eight seconds
        forward without waiting them out.
        """
        previous = self._status_static
        self._set_static_status(key, params, level)
        token = self._status_static

        def restore() -> None:
            # `_status_static is token` means nothing has overwritten the flash
            # in the meantime; `_closed` guards an `after()` that outlives the
            # window, which raises out of Tk's own event loop.
            if self._closed or self._status_static is not token:
                return
            self._status_static = previous
            self._refresh_status()

        self.after(FLASH_MS, restore)
        return restore

    def _refresh_status(self) -> None:
        """Renders whichever status currently applies, in the current language.

        A pinned message wins: "Kamera wird geöffnet …" and a capture error are
        both about the session rather than about a frame, and a per-frame status
        would overwrite them on the very next tick.
        """
        if self._status_static is not None:
            key, params, level = self._status_static
            self._status.show(self._t(key, **params), level)
            return
        values = format_metrics(self._last_metrics, self._t, self._resolution())
        self._status.show(values.status_message, values.status_level)

    # -- helpers -------------------------------------------------------------

    def _resolution(self) -> tuple[int, int] | None:
        return None if self._worker is None else self._worker.resolution

    def _eye_labels(self) -> tuple[str, str]:
        """`(right, left)` in anatomical order, as `overlay.render_frame` wants."""
        return self._t("hud.eye_right"), self._t("hud.eye_left")

    # -- shutdown ------------------------------------------------------------

    def _on_close_key(self, _event: object = None) -> None:
        """Esc or Q: the same path as the window's close box."""
        self.on_close()

    def on_close(self) -> None:
        """Stops the render loop, joins the capture thread, destroys the window.

        In that order. Destroying first would leave an `after()` callback
        pointing at a dead interpreter, and joining after destroying would run
        the join while Tk is already tearing itself down.

        Idempotent: the window manager can deliver `WM_DELETE_WINDOW` more than
        once while the join is still running, and a second `destroy()` on a
        torn-down interpreter raises out of Tk's own event loop where nothing
        can catch it.
        """
        if self._tick_id is not None:
            self.after_cancel(self._tick_id)
            self._tick_id = None
        if self._worker is not None:
            self._worker.stop()
        self._measuring = False
        if self._closed:
            return
        self._closed = True
        self.destroy()


def registered_keys(app: BlinkApp) -> Sequence[str]:
    """The catalogue keys the window re-renders on a language switch.

    Exposed for `tests/test_app_smoke.py`, which asserts that every one of them
    exists — a typo in a key otherwise shows up as `<ui.mirrror>` painted onto
    the toolbar of a finished deliverable.
    """
    return [key for _widget, key, _suffix in app._texts]  # noqa: SLF001
