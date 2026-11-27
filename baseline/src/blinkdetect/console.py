"""Console output helpers.

Windows consoles hand Python a legacy code page (cp1252 here), so German
umlauts and typographic dashes are written as single legacy bytes that a
UTF-8 terminal then renders as U+FFFD. Every command-line entry point calls
`enable_utf8_output()` first, so `ü`, `ö`, `ä` and `–` survive the trip.

Tkinter is unaffected — Tk handles Unicode natively — but scripts are not.
"""
from __future__ import annotations

import sys


def enable_utf8_output() -> None:
    """Forces UTF-8 on stdout/stderr. Safe to call more than once."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue  # redirected to something that is not a TextIOWrapper
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            # A closed or non-reconfigurable stream must not abort the run.
            pass
