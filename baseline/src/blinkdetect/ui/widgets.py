"""The three custom widgets. Placement and pixels, never arithmetic.

Everything here takes strings that `ui/presenter.py` already produced, or plain
numbers the pipeline already measured, and puts them on screen. No widget
derives a value, and no widget owns a `Translator` — captions arrive through
`retranslate()` whenever the language changes, which is what makes the language
switch a loop over a list rather than a page of assignments.

* `ValuePanel` — a titled block of label/value rows, built from
  `(i18n key, DisplayValues attribute)` pairs, so adding a measurement to the
  interface is one entry in a list.
* `EarGraph` — the ten-second EAR trace with its two thresholds and the
  hysteresis band between them. This is the widget that makes the prototype
  legible: a person blinks, the trace dips through the red line, the counter
  moves. Everything else on screen is a number that has to be believed.
* `StatusBar` — one line, coloured by severity.
* `ThresholdPanel` — every threshold with its automatic value, a box to type
  a manual one into and a button back to automatic (Aufgabe 9). It sends what
  was typed to a callback and decides nothing: validation and the refusal of
  a broken hysteresis happen in `thresholds.ThresholdSet`.
"""
from __future__ import annotations

import tkinter as tk
from collections import deque
from tkinter import font as tkfont
from tkinter import ttk
from typing import Callable, Deque, Final, Sequence

from blinkdetect.i18n import Translator
from blinkdetect.thresholds import ThresholdName, ThresholdSource
from blinkdetect.ui.presenter import DisplayValues, StatusLevel, ThresholdRow

# ---------------------------------------------------------------------------
# Palette — the BGR constants of `overlay.py` written as hex RGB.
#
# The same amber trace and the same red/green threshold pair as the on-frame
# signal strip of the step scripts, so a screenshot of the window and a
# screenshot of `step5_perclos.py` read as the same instrument.
# ---------------------------------------------------------------------------

GRAPH_BACKGROUND: Final[str] = "#1b1b1b"
GRAPH_BORDER: Final[str] = "#3c3c3c"
GRAPH_GRID: Final[str] = "#2c2c2c"
SIGNAL_COLOR: Final[str] = "#ffc800"       # overlay.SIGNAL_COLOR  (0, 200, 255)
T_CLOSE_COLOR: Final[str] = "#ff5050"      # overlay.T_CLOSE_COLOR (80, 80, 255)
T_OPEN_COLOR: Final[str] = "#78dc78"       # overlay.T_OPEN_COLOR  (120, 220, 120)
BAND_COLOR: Final[str] = "#33302a"
"""The hysteresis band. Dark enough to stay behind the trace, light enough that
its two edges are visibly a *band* and not two unrelated lines — which is the
one thing the graph has to communicate that a number cannot."""

STATUS_COLORS: Final[dict[str, tuple[str, str]]] = {
    "ok": ("#e9e9e9", "#1c1c1c"),
    "warning": ("#f6c445", "#3a2c00"),
    "error": ("#d64545", "#ffffff"),
}
"""`level -> (background, foreground)`. Amber and red are the two the user has
to recognise without reading; the neutral one must not compete with them."""

GRAPH_HEADROOM: Final[float] = 1.25
"""Top of the graph, as a multiple of the calibrated open EAR.

The same headroom the step scripts give their signal strip. The scale is fixed
rather than fitted to the data on purpose: a strip that rescales itself every
frame keeps the trace in the middle of the picture and makes a threshold
crossing — the only event worth watching — invisible."""

FALLBACK_RANGE: Final[tuple[float, float]] = (0.0, 0.40)
"""Vertical range before any thresholds are known, which covers the literature
open EAR of 0.30 with the same headroom."""

GRAPH_HEIGHT: Final[int] = 150
LABEL_SIZE: Final[int] = 8


class ValuePanel(ttk.LabelFrame):
    """A titled block of label/value rows.

    `rows` is a sequence of `(i18n_key, attribute)` pairs naming the caption and
    the `DisplayValues` field it shows. Adding a measurement to the interface is
    therefore one line in a list rather than a widget, a variable, a grid call
    and a line in the update function.

    Values are drawn in a fixed-width font. In a proportional font every digit
    has its own width, so a value counting up jitters left and right while it
    changes — on a panel of a dozen live numbers that is the difference between
    an instrument and a flicker.
    """

    def __init__(
        self,
        master: tk.Misc,
        title_key: str,
        rows: Sequence[tuple[str, str]],
        translator: Translator,
        title_params: dict[str, object] | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(master, **kwargs)  # type: ignore[arg-type]
        self._title_key = title_key
        self._title_params = dict(title_params or {})
        self._rows = list(rows)
        self._captions: dict[str, ttk.Label] = {}
        self._values: dict[str, ttk.Label] = {}

        value_font = tkfont.nametofont("TkFixedFont")
        for index, (key, attribute) in enumerate(self._rows):
            caption = ttk.Label(self, text="", anchor="w")
            caption.grid(row=index, column=0, sticky="w", padx=(8, 12), pady=1)
            value = ttk.Label(self, text="", anchor="e", font=value_font)
            value.grid(row=index, column=1, sticky="e", padx=(0, 8), pady=1)
            self._captions[key] = caption
            self._values[attribute] = value

        self.columnconfigure(1, weight=1)
        self.retranslate(translator)

    def retranslate(self, translator: Translator) -> None:
        """Re-renders the title and every caption in the current language."""
        self.configure(text=translator(self._title_key, **self._title_params))
        for key, label in self._captions.items():
            label.configure(text=f"{translator(key)}:")

    def show(self, values: DisplayValues) -> None:
        """Writes one frame's strings into the value labels."""
        for attribute, label in self._values.items():
            label.configure(text=getattr(values, attribute))


class EarGraph(tk.Canvas):
    """The last `graph_seconds` of EAR, with its thresholds drawn in.

    Keeps a `deque` of `(timestamp, ear)` and redraws by deleting every item
    and re-creating it. That is the cheap and correct way to animate a Tk
    canvas of a few hundred items: moving them individually costs more calls
    than recreating them, and a partial update is how a canvas ends up showing
    two traces at once.

    A frame with no measurement is pushed as `None` and **breaks the line**
    rather than being skipped. Joining across a lost face would draw a straight
    segment through a gap the measurement never saw, and a straight segment
    through a blink is exactly the picture this widget exists to disprove.
    """

    def __init__(
        self,
        master: tk.Misc,
        graph_seconds: float = 10.0,
        height: int = GRAPH_HEIGHT,
        **kwargs: object,
    ) -> None:
        super().__init__(  # type: ignore[arg-type]
            master,
            height=height,
            background=GRAPH_BACKGROUND,
            highlightthickness=1,
            highlightbackground=GRAPH_BORDER,
            **kwargs,
        )
        self._span = float(graph_seconds)
        self._history: Deque[tuple[float, float | None]] = deque()
        self._t_close: float | None = None
        self._t_open: float | None = None
        self._range: tuple[float, float] = FALLBACK_RANGE
        self._label_font = tkfont.Font(family="TkDefaultFont", size=LABEL_SIZE)
        self.bind("<Configure>", lambda _event: self.redraw())

    @property
    def span_seconds(self) -> float:
        """Width of the visible window, in seconds."""
        return self._span

    @property
    def sample_count(self) -> int:
        return len(self._history)

    def set_thresholds(self, t_close: float, t_open: float, ear_open: float) -> None:
        """Places the two lines and fixes the vertical scale around them."""
        self._t_close = float(t_close)
        self._t_open = float(t_open)
        top = float(ear_open) * GRAPH_HEADROOM
        self._range = (0.0, top) if top > 0.0 else FALLBACK_RANGE

    def push(self, timestamp: float, ear: float | None) -> None:
        """Appends one frame and drops everything older than the window."""
        moment = float(timestamp)
        self._history.append((moment, None if ear is None else float(ear)))
        cutoff = moment - self._span
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

    def clear(self) -> None:
        """Empties the trace. Called on a reset and on a recalibration, because
        the samples before one were judged against different thresholds."""
        self._history.clear()
        self.redraw()

    def redraw(self) -> None:
        """Repaints the whole strip from the history."""
        self.delete("all")
        width = max(1, int(self.winfo_width()))
        height = max(1, int(self.winfo_height()))
        low, high = self._range
        if high <= low:
            return

        def to_y(value: float) -> float:
            position = (float(value) - low) / (high - low)
            return (height - 1) * (1.0 - _clamp(position))

        if self._t_close is not None and self._t_open is not None:
            top, bottom = to_y(self._t_open), to_y(self._t_close)
            self.create_rectangle(
                0, top, width, bottom, fill=BAND_COLOR, outline="")
            self.create_line(
                0, bottom, width, bottom, fill=T_CLOSE_COLOR, width=1)
            self.create_line(0, top, width, top, fill=T_OPEN_COLOR, width=1)
            # The numbers next to the lines: a reader can check the panel's EAR
            # against the line it is crossing without leaving the window.
            self.create_text(
                4, bottom + 1, anchor="nw", text=f"{self._t_close:.3f}",
                fill=T_CLOSE_COLOR, font=self._label_font)
            self.create_text(
                4, top - 1, anchor="sw", text=f"{self._t_open:.3f}",
                fill=T_OPEN_COLOR, font=self._label_font)
        else:
            self.create_line(
                0, height / 2, width, height / 2, fill=GRAPH_GRID, width=1)

        if len(self._history) < 2:
            return

        now = self._history[-1][0]
        segment: list[float] = []
        for moment, value in self._history:
            if value is None:
                # A gap in the measurement ends the current segment; the next
                # valid sample starts a new one.
                self._draw_segment(segment)
                segment = []
                continue
            age = now - moment
            segment.extend(
                ((width - 1) * (1.0 - _clamp(age / self._span)), to_y(value)))
        self._draw_segment(segment)

    # -- internals -----------------------------------------------------------

    def _draw_segment(self, points: Sequence[float]) -> None:
        """One unbroken run of the trace. Fewer than two points draws nothing —
        a single sample between two gaps has no direction to be drawn in."""
        if len(points) >= 4:
            self.create_line(
                *points, fill=SIGNAL_COLOR, width=2, capstyle=tk.ROUND,
                joinstyle=tk.ROUND, smooth=False)


class StatusBar(ttk.Frame):
    """One line at the bottom of the window, coloured by severity.

    A plain `tk.Label` rather than a themed one: the whole point is to set the
    background, and several ttk themes on Windows ignore a background set on a
    themed label.
    """

    def __init__(self, master: tk.Misc, **kwargs: object) -> None:
        super().__init__(master, **kwargs)  # type: ignore[arg-type]
        background, foreground = STATUS_COLORS["ok"]
        self._label = tk.Label(
            self, text="", anchor="w", padx=10, pady=5,
            background=background, foreground=foreground)
        self._label.pack(fill=tk.BOTH, expand=True)
        self._level: StatusLevel = "ok"

    @property
    def level(self) -> StatusLevel:
        return self._level

    @property
    def text(self) -> str:
        return str(self._label.cget("text"))

    def show(self, text: str, level: StatusLevel = "ok") -> None:
        """Sets the line and its colour. An unknown level renders as `ok`."""
        background, foreground = STATUS_COLORS.get(level, STATUS_COLORS["ok"])
        self._level = level if level in STATUS_COLORS else "ok"
        self._label.configure(
            text=text, background=background, foreground=foreground)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


TAG_COLORS: Final[dict[ThresholdSource, str]] = {
    ThresholdSource.AUTO: "#2f7d32",
    ThresholdSource.MANUAL: "#1f5fa8",
    ThresholdSource.FALLBACK: "#a36a00",
}
"""Tag colours: green for this person's value, blue for a typed-in one, amber
for a fallback — amber because, as on the status line, it means "running, but
on somebody else's number"."""

SPINBOX_WIDTH: Final[int] = 8
SPINBOX_RANGE: Final[tuple[float, float]] = (0.0, 10000.0)
"""Wide enough for every unit in the panel — an EAR, a MAR, milliseconds and
degrees. The value is checked by `ThresholdSet.with_override`, not by the box."""


class ThresholdPanel(ttk.LabelFrame):
    """One row per threshold: caption, automatic value, manual box, reset, tag.

    `on_set(name, text)` is called with what was typed when the person presses
    Return in a box or clicks its arrows; `on_clear(name)` when "↺ auto" is
    pressed. The panel keeps no threshold of its own — `show()` rewrites every
    row from a `ThresholdRow` list the presenter produced.

    A box the person is typing into is not overwritten by `show()`: the
    automatic value moves on every open-eye frame, and a box reset thirty
    times a second cannot be typed into at all.
    """

    def __init__(
        self,
        master: tk.Misc,
        translator: Translator,
        on_set: "Callable[[ThresholdName, str], None]",
        on_clear: "Callable[[ThresholdName], None]",
        **kwargs: object,
    ) -> None:
        super().__init__(master, **kwargs)  # type: ignore[arg-type]
        self._on_set = on_set
        self._on_clear = on_clear
        self._captions: dict[ThresholdName, ttk.Label] = {}
        self._autos: dict[ThresholdName, ttk.Label] = {}
        self._boxes: dict[ThresholdName, ttk.Spinbox] = {}
        self._buttons: dict[ThresholdName, ttk.Button] = {}
        self._tags: dict[ThresholdName, tk.Label] = {}

        value_font = tkfont.nametofont("TkFixedFont")
        self._auto_header = ttk.Label(self, text="")
        self._auto_header.grid(row=0, column=1, sticky="e", padx=(0, 8))
        self._manual_header = ttk.Label(self, text="")
        self._manual_header.grid(row=0, column=2, sticky="w")
        for index, name in enumerate(ThresholdName, start=1):
            caption = ttk.Label(self, text="", anchor="w")
            caption.grid(row=index, column=0, sticky="w", padx=(8, 12), pady=1)
            auto = ttk.Label(self, text="", anchor="e", font=value_font)
            auto.grid(row=index, column=1, sticky="e", padx=(0, 8), pady=1)
            low, high = SPINBOX_RANGE
            box = ttk.Spinbox(
                self, from_=low, to=high, increment=name.step,
                width=SPINBOX_WIDTH, font=value_font,
                command=lambda chosen=name: self.submit(chosen))
            box.grid(row=index, column=2, sticky="w", pady=1)
            box.bind("<Return>", lambda _event, chosen=name: self.submit(chosen))
            box.bind("<KP_Enter>", lambda _event, chosen=name: self.submit(chosen))
            button = ttk.Button(
                self, text="", width=7,
                command=lambda chosen=name: self._on_clear(chosen))
            button.grid(row=index, column=3, sticky="w", padx=(6, 6), pady=1)
            tag = tk.Label(self, text="", anchor="w", width=10)
            tag.grid(row=index, column=4, sticky="w", padx=(0, 8), pady=1)
            self._captions[name] = caption
            self._autos[name] = auto
            self._boxes[name] = box
            self._buttons[name] = button
            self._tags[name] = tag
        self.columnconfigure(0, weight=1)
        self.retranslate(translator)

    @property
    def names(self) -> tuple[ThresholdName, ...]:
        return tuple(self._boxes)

    def retranslate(self, translator: Translator) -> None:
        """Title, column headers and the reset buttons in the current
        language. The captions and tags come with the next `show()`."""
        self.configure(text=translator("ui.thresholds"))
        self._auto_header.configure(text=translator("ui.threshold_column_auto"))
        self._manual_header.configure(text=translator("ui.threshold_column_manual"))
        for button in self._buttons.values():
            button.configure(text=translator("ui.threshold_auto"))

    def show(self, rows: Sequence[ThresholdRow]) -> None:
        """Rewrites every row; leaves a box alone while it is being typed in."""
        focused = self.focus_get()
        for row in rows:
            self._captions[row.name].configure(text=f"{row.label}:")
            self._autos[row.name].configure(text=row.auto)
            tag = self._tags[row.name]
            tag.configure(text=row.tag,
                          foreground=TAG_COLORS.get(row.source, "#000000"))
            box = self._boxes[row.name]
            if box is focused or box.get() == row.manual:
                continue
            # A value typed and never submitted is replaced by the one in
            # force once the box loses focus: the box shows what applies.
            box.delete(0, tk.END)
            box.insert(0, row.manual)

    def text(self, name: ThresholdName) -> str:
        """What the box for `name` holds right now."""
        return str(self._boxes[name].get())

    def tag(self, name: ThresholdName) -> str:
        return str(self._tags[name].cget("text"))

    def set_text(self, name: ThresholdName, text: str) -> None:
        """Puts `text` into a box as if typed — the test seam for `submit()`."""
        box = self._boxes[name]
        box.delete(0, tk.END)
        box.insert(0, text)

    def submit(self, name: ThresholdName) -> None:
        """Hands what the box for `name` holds to `on_set`, once."""
        self._on_set(name, self.text(name))
