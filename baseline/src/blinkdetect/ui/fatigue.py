"""Traffic light and modal weight editor; no measurement state lives here."""
from __future__ import annotations

import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import ttk
from typing import Callable

from blinkdetect.config import FatigueSettings, Settings
from blinkdetect.errors import LocalizedError
from blinkdetect.fatigue import (
    FATIGUE_PALETTE, FEATURES, FEATURE_KEYS, FatigueResult, weights,
)
from blinkdetect.i18n import Translator


class FatiguePanel(ttk.LabelFrame):
    """Render the one result shared by UI and recorder, including missing bars."""

    def __init__(self, master: tk.Misc, t: Translator,
                 on_weights: Callable[[], None]) -> None:
        super().__init__(master, padding=4)
        self._t = t
        self._result = FatigueResult()
        self._light = tk.Canvas(self, width=60, height=60, highlightthickness=0)
        self._light.pack()
        self._circle = self._light.create_oval(5, 5, 55, 55)
        self._index = ttk.Label(self, font=("TkDefaultFont", 20, "bold"))
        self._index.pack()
        self._level = ttk.Label(self, wraplength=235, justify=tk.CENTER)
        self._level.pack()
        self._warning = ttk.Label(self, wraplength=235, justify=tk.CENTER)
        self._warning.pack()
        self._labels = {}
        self._bars = {}
        for name in FEATURES:
            label = ttk.Label(self)
            label.pack(anchor=tk.W)
            self._labels[name] = label
            bar = tk.Canvas(self, width=220, height=8, highlightthickness=0)
            bar.pack(fill=tk.X, pady=(0, 2))
            self._bars[name] = bar
        self._button = ttk.Button(self, command=on_weights)
        self._button.pack(pady=(4, 0))
        self.retranslate(t)

    def retranslate(self, t: Translator) -> None:
        self._t = t
        self.configure(text=t("fatigue.title"))
        self._button.configure(text=t("fatigue.weights"))
        for name, label in self._labels.items():
            label.configure(text=t(FEATURE_KEYS[name]))
        self.show(self._result)

    def show(self, result: FatigueResult, warming_up: bool = False) -> None:
        self._result = result
        self._light.itemconfigure(self._circle, fill=FATIGUE_PALETTE[result.level.value])
        self._index.configure(text="—" if result.index is None else f"{result.index:.0f}")
        self._level.configure(text=self._t(result.level.message_key))
        warning = (self._t("fatigue.override") if result.override else
                   self._t("fatigue.warmup") if warming_up else "")
        self._warning.configure(text=warning)
        total = sum(c.weight for c in result.components if c.available)
        components = {c.name: c for c in result.components}
        for name, bar in self._bars.items():
            bar.delete("all")
            bar.create_rectangle(0, 0, 220, 8, fill="#dddddd", outline="")
            c = components.get(name)
            if c is None or not c.available:
                bar.create_line(0, 4, 220, 4, fill=FATIGUE_PALETTE["unknown"])
            else:
                share = c.weight / total if total else 0
                bar.create_rectangle(0, 0, 220 * (c.sub_score or 0) * share, 8,
                                     fill=FATIGUE_PALETTE[result.level.value], outline="")


class WeightsDialog(tk.Toplevel):
    """Save once and issue exactly one deferred request; cancel issues none."""

    def __init__(self, master: tk.Misc, settings: Settings, t: Translator,
                 on_save: Callable[[Settings], None], path: Path | None = None) -> None:
        super().__init__(master)
        self.transient(master)
        self.title(t("fatigue.weights"))
        self._settings, self._t, self._on_save, self._path = settings, t, on_save, path
        self.variables: dict[str, tk.StringVar] = {}
        self._shares = {}
        for row, name in enumerate(FEATURES):
            ttk.Label(self, text=t(FEATURE_KEYS[name])).grid(row=row, column=0, sticky=tk.W, padx=6)
            value = tk.StringVar(self, value=str(int(getattr(settings.fatigue, name + "_weight"))))
            self.variables[name] = value
            ttk.Spinbox(self, from_=0, to=100, increment=1, width=6, textvariable=value).grid(row=row, column=1)
            share = ttk.Label(self, width=8)
            share.grid(row=row, column=2)
            self._shares[name] = share
            value.trace_add("write", self._preview)
        self._error = ttk.Label(self, wraplength=380)
        self._error.grid(row=6, column=0, columnspan=3)
        ttk.Button(self, text=t("fatigue.defaults"), command=self.defaults).grid(row=7, column=0, pady=6)
        ttk.Button(self, text=t("fatigue.save"), command=self.save).grid(row=7, column=2, pady=6)
        self._preview()
        self.grab_set()

    def _preview(self, *args: object) -> None:
        try:
            values = {name: int(var.get()) for name, var in self.variables.items()}
        except ValueError:
            return
        total = sum(values.values())
        for name, label in self._shares.items():
            label.configure(text=f"{100 * values[name] / total:.1f} %" if total else "—")

    def defaults(self) -> None:
        for name, var in self.variables.items():
            var.set(str(int(getattr(FatigueSettings(), name + "_weight"))))

    def save(self) -> None:
        try:
            values = {name + "_weight": int(var.get()) for name, var in self.variables.items()}
            if any(not 0 <= value <= 100 for value in values.values()):
                raise ValueError()
        except ValueError:
            self._error.configure(text=self._t("fatigue.weight_range"))
            return
        fatigue = replace(self._settings.fatigue, **values)
        try:
            weights(fatigue)
        except LocalizedError as exc:
            self._error.configure(text=exc.localize(self._t))
            return
        settings = replace(self._settings, fatigue=fatigue)
        try:
            settings.save(self._path)
        except OSError as exc:
            self._error.configure(text=self._t("config.invalid", path=str(self._path), error=str(exc)))
            return
        self._on_save(settings)
        self.destroy()
