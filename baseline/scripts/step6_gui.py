"""Aufgabe 6 — Benutzeroberfläche erstellen.

The graphical front end, and the project's main entry point. It shows the live
image, every value the pipeline measures, the ten-second EAR trace with both
thresholds, and the controls for starting, calibrating, resetting, switching the
PERCLOS window, mirroring and changing language.

    .venv/Scripts/python.exe scripts/step6_gui.py
    .venv/Scripts/python.exe scripts/step6_gui.py --source recordings/reference_normal.mp4
    .venv/Scripts/python.exe scripts/step6_gui.py --lang en

Press **Start** first; the camera is opened by a background thread, so the
window stays responsive during the ~3.5 s `CAP_MSMF` needs on this machine. Then
press **Kalibrieren** and blink normally for ten seconds — until that has run,
the session uses the literature fallback thresholds and says so.

Wiring only, and less of it than the other step scripts: the same window is
also the package's own entry point, so the argument parsing lives in
`blinkdetect.__main__` and both routes are the same code. `python -m
blinkdetect` and this script differ in nothing but the name in `--help`.
"""
from __future__ import annotations

from blinkdetect.__main__ import main

PROG = "step6_gui.py"


if __name__ == "__main__":
    raise SystemExit(main(prog=PROG))
