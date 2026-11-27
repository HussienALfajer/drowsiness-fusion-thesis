"""`python -m blinkdetect` — the application's front door.

    .venv/Scripts/python.exe -m blinkdetect
    .venv/Scripts/python.exe -m blinkdetect --source recordings/reference_normal.mp4
    .venv/Scripts/python.exe -m blinkdetect --lang en

This is the one module of the package that is allowed to reach into `ui/`. It
is an entry point rather than core logic: nothing under `src/blinkdetect/`
imports it, so the "the core knows nothing about Tkinter" rule is unaffected —
`tests/test_integration.py` states that exemption explicitly instead of leaving
it to be inferred.

`scripts/step6_gui.py` delegates here rather than repeating the wiring, so the
supervisor's `stepN` route and the packaged route cannot drift apart.
"""
from __future__ import annotations

import argparse
import sys

from blinkdetect.camera import list_camera_names, preferred_camera_index
from blinkdetect.config import Settings
from blinkdetect.console import enable_utf8_output
from blinkdetect.errors import LocalizedError
from blinkdetect.i18n import DEFAULT_LANGUAGE, LANGUAGES, Translator

PROG = "python -m blinkdetect"


def parse_args(argv: list[str] | None = None, prog: str = PROG) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Camera-based blink detection prototype: EAR, blink count "
                    "and PERCLOS in a graphical window.",
    )
    parser.add_argument(
        "--source", default=None,
        help="camera index (e.g. 0) or path to a video file; "
             "defaults to the index in config/settings.json")
    parser.add_argument(
        "--lang", choices=list(LANGUAGES), default=DEFAULT_LANGUAGE,
        help="language the window starts in; switchable at runtime")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, prog: str = PROG) -> int:
    enable_utf8_output()
    args = parse_args(argv, prog)
    try:
        # `Settings.load()` belongs inside the guard, not in front of it: a
        # corrupted `config/settings.json` raises `ConfigError`, and this entry
        # point owes the user the same translated one-liner every `stepN`
        # script gives — not a traceback.
        settings = Settings.load()
        # Without `--source`, the front camera if a device name says which one
        # that is — until the operator has picked one in the window, which
        # clears `prefer_front` and makes the saved index authoritative.
        source = (args.source if args.source is not None
                  else str(preferred_camera_index(
                      settings.camera, list_camera_names())))
        # Imported here, not at module level: `--help` and a broken settings
        # file must not depend on a working Tk installation, and importing the
        # window module costs the toolkit even when the process is about to
        # exit.
        from blinkdetect.ui.app import BlinkApp
        app = BlinkApp(settings, source_spec=source, language=args.lang)
    except LocalizedError as exc:
        # Only the settings file can get here — the camera and the model are
        # opened by the worker thread and reported in the status bar.
        print(exc.localize(Translator(args.lang)), file=sys.stderr)
        return 1
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
