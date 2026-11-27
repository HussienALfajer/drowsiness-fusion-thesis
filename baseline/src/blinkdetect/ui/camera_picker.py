"""A modal dialog for deciding which physical camera "index 0" should mean.

Windows and the driver decide which camera a machine enumerates first, not
this program — on a device with more than one camera (a laptop cam plus a
USB webcam, a 2-in-1's front and rear sensor) that first one is not
necessarily the one the operator wants. Every device is therefore shown with
a live thumbnail **and** its DirectShow name ("Surface Camera Front"), where
one is available (`camera.list_camera_names`). The name makes the choice
quick; the picture is what confirms it, because the name and the OpenCV index
are matched by enumeration order rather than by a documented guarantee.

    CameraPickerDialog(app, app._t, on_selected=app._on_camera_selected)

Scanning is the same shape as `worker.py`'s capture thread: a background
thread that never touches a widget, handing its result to the dialog through
a `queue.Queue` the dialog polls from its own `after()` loop. `enumerate_
cameras()` opens, reads and releases every candidate index in turn — anywhere
from milliseconds to seconds each — and running that on the main thread would
freeze the window the same way opening the camera there used to. The names,
by contrast, are fetched on the main thread before the scan starts: the query
touches no device, takes milliseconds, and COM is initialised on the thread
that imported `comtypes`.

**Rescan** repeats the whole search — for a USB camera plugged in while the
dialog was open. It is only offered while no scan is running.

**Closing is not finishing.** A thread cannot be cancelled, and while it runs
it holds whichever device it is probing. Cancel (or Escape) during a scan
therefore only hides the dialog; the dialog is destroyed, and `on_closed`
fires, once the thread has delivered its result. The caller keeps Start locked
until then, so a new session can never try to open a camera the scan still
holds.
"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import ttk
from typing import Callable, Final, Sequence

import cv2
from PIL import Image, ImageTk

from blinkdetect.camera import (
    CameraInfo,
    Frame,
    capture_preview_frame,
    enumerate_cameras,
    list_camera_names,
)
from blinkdetect.i18n import Translator

POLL_MS: Final[int] = 100
"""How often the dialog checks for the scan thread's result. The scan itself
takes at least hundreds of milliseconds, so unlike `app.py`'s `TICK_MS` this
has no frame rate to keep up with — it only has to feel prompt once the
result actually arrives."""

THUMB_WIDTH: Final[int] = 160
THUMB_HEIGHT: Final[int] = 120
PLACEHOLDER_COLOR: Final[str] = "#202020"
LABEL_WRAP_PX: Final[int] = THUMB_WIDTH + 20
"""Long device names wrap under their thumbnail instead of widening the row."""

Preview = tuple[CameraInfo, "Frame | None"]
NamesProvider = Callable[[], Sequence[str]]


class CameraPickerDialog(tk.Toplevel):
    """Scans for cameras, shows one thumbnail per device, reports the pick.

    A `Toplevel`, not a second `Tk()` — `tests/test_app_smoke.py` documents a
    measured Tcl failure when a process creates more than one root after
    `cv2` has been imported, and this dialog is opened from inside a running
    `BlinkApp`, so it must be a child of that root, never a root of its own.
    """

    def __init__(
        self,
        master: tk.Misc,
        translator: Translator,
        on_selected: Callable[[int], None],
        on_closed: Callable[[], None] | None = None,
        names_provider: NamesProvider | None = None,
    ) -> None:
        super().__init__(master)
        self._t = translator
        self._on_selected = on_selected
        self._on_closed = on_closed
        self._names_provider = names_provider
        """The test seam for the device names; `None` asks DirectShow through
        `list_camera_names`, looked up when the scan starts so a test can
        replace it on the module."""
        self._names: list[str] = []
        self._scan_done = False
        self._closing = False
        self._poll_id: str | None = None
        self._results: "queue.Queue[list[Preview]]" = queue.Queue(maxsize=1)
        self._photos: list[ImageTk.PhotoImage] = []
        """Kept alive as an attribute for the same reason `app.py` keeps
        `self._photo`: a `PhotoImage` held only in a local variable is
        garbage-collected the moment the function returns, and Tk then draws
        nothing."""

        self.title(self._t("camera.picker_title"))
        self.resizable(False, False)
        self.transient(master)
        self.protocol("WM_DELETE_WINDOW", self.close)
        # Escape closes the dialog, never the application: the main window's
        # close keys are bound on the main window, and a `Toplevel` is not in
        # its widgets' binding path.
        self.bind("<Escape>", lambda _event: self.close())

        self._status_label = ttk.Label(self, padding=(24, 24))
        self._status_label.pack()
        self._grid = ttk.Frame(self, padding=(12, 0, 12, 4))
        buttons = ttk.Frame(self, padding=(0, 0, 0, 12))
        buttons.pack(side=tk.BOTTOM)
        self._rescan_button = ttk.Button(
            buttons, text=self._t("camera.picker_rescan"), command=self.rescan)
        self._rescan_button.pack(side=tk.LEFT, padx=(0, 6))
        self._cancel_button = ttk.Button(
            buttons, text=self._t("ui.cancel"), command=self.close)
        self._cancel_button.pack(side=tk.LEFT)

        self._start_scan()
        self.grab_set()

    # -- state ---------------------------------------------------------------

    @property
    def scan_done(self) -> bool:
        """Whether the scan thread has delivered — and so released every
        device it probed."""
        return self._scan_done

    @property
    def names(self) -> list[str]:
        """The device names the current scan is labelled with (may be empty)."""
        return list(self._names)

    # -- controls ------------------------------------------------------------

    def close(self) -> None:
        """Cancel, Escape and the window's close box all end up here.

        With the scan finished the dialog goes at once. Mid-scan it is only
        hidden and released from its grab, and `_poll` finishes the job when
        the thread delivers — see the module docstring for why.
        """
        if self._scan_done:
            self._finish()
            return
        self._closing = True
        self.grab_release()
        self.withdraw()

    def rescan(self) -> None:
        """Searches again, for a device connected since the dialog opened.
        Ignored while a scan is still running."""
        if not self._scan_done:
            return
        self._start_scan()

    # -- scanning --------------------------------------------------------------

    def _start_scan(self) -> None:
        """Clears the previous result, fetches the names, starts the thread."""
        self._scan_done = False
        self._rescan_button.configure(state=tk.DISABLED)
        for child in self._grid.winfo_children():
            child.destroy()
        self._photos.clear()
        self._grid.pack_forget()
        self._status_label.configure(text=self._t("camera.picker_scanning"))
        self._status_label.pack(before=self._rescan_button.master)
        self._names = self._fetch_names()
        threading.Thread(
            target=self._scan, name="blinkdetect-camera-scan", daemon=True
        ).start()
        self._poll_id = self.after(POLL_MS, self._poll)

    def _fetch_names(self) -> list[str]:
        """The device names, or none — a failing name query must never cost
        the operator the pictures."""
        try:
            provider = self._names_provider or list_camera_names
            return [str(name) for name in provider()]
        except Exception:  # noqa: BLE001 - names are a convenience only
            return []

    def _scan(self) -> None:
        """Off the main thread: proves every index, then grabs one frame each
        so the dialog has a picture to show instead of a bare list of numbers.
        """
        previews: list[Preview] = []
        try:
            found = enumerate_cameras()
            previews = [(info, capture_preview_frame(info.index, info.backend))
                        for info in found]
        except Exception:  # noqa: BLE001 - the result must always arrive
            # A driver that throws must not leave the dialog polling forever:
            # Start stays locked until a result arrives, so a thread that dies
            # silently would lock it for the rest of the session. Nothing was
            # found is the honest report of a scan that could not finish.
            previews = []
        finally:
            self._results.put(previews)

    def _poll(self) -> None:
        self._poll_id = None
        try:
            previews = self._results.get_nowait()
        except queue.Empty:
            self._poll_id = self.after(POLL_MS, self._poll)
            return
        self._scan_done = True
        if self._closing:
            self._finish()
            return
        self._rescan_button.configure(state=tk.NORMAL)
        self._show_results(previews)

    def _finish(self) -> None:
        """Destroys the dialog and tells the caller the devices are free.

        The pending poll is cancelled first: an `after()` callback that
        outlives its widget fires into a deleted Tcl command and prints an
        error to the console.
        """
        if self._poll_id is not None:
            self.after_cancel(self._poll_id)
            self._poll_id = None
        self.destroy()
        if self._on_closed is not None:
            self._on_closed()

    # -- rendering ---------------------------------------------------------------

    def _show_results(self, previews: list[Preview]) -> None:
        if not previews:
            self._status_label.configure(text=self._t("camera.picker_none_found"))
            return
        self._status_label.pack_forget()
        self._grid.pack(before=self._rescan_button.master)
        for column, (info, frame) in enumerate(previews):
            cell = ttk.Frame(self._grid, padding=8)
            cell.grid(row=0, column=column, sticky=tk.N)
            photo = self._thumbnail(frame)
            button = tk.Button(
                cell, image=photo, borderwidth=1,
                command=lambda i=info.index: self._pick(i))
            button.pack()
            ttk.Label(
                cell, text=self.label_for(info.index), justify=tk.CENTER,
                wraplength=LABEL_WRAP_PX,
            ).pack(pady=(4, 0))

    def label_for(self, index: int) -> str:
        """`Kamera 1 – Surface Camera Front`, or `Kamera 1` without a name."""
        if 0 <= index < len(self._names) and self._names[index].strip():
            return self._t("camera.picker_label_named",
                           index=index, name=self._names[index].strip())
        return self._t("camera.picker_label", index=index)

    def _thumbnail(self, frame: "Frame | None") -> ImageTk.PhotoImage:
        if frame is None:
            image = Image.new("RGB", (THUMB_WIDTH, THUMB_HEIGHT), PLACEHOLDER_COLOR)
        else:
            rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb).resize(
                (THUMB_WIDTH, THUMB_HEIGHT), Image.BILINEAR)
        photo = ImageTk.PhotoImage(image)
        self._photos.append(photo)
        return photo

    def _pick(self, index: int) -> None:
        """A thumbnail only exists once the scan has delivered, so a pick can
        always finish outright."""
        self._on_selected(index)
        self._finish()
