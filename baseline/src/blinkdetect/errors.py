"""Exceptions that carry a message key instead of a formatted sentence.

The core must not decide which language the user reads, so it raises these and
lets the presentation layer translate:

    try:
        source = CameraSource.open(0)
    except LocalizedError as exc:
        status_bar.set(exc.localize(translator))
"""
from __future__ import annotations

from blinkdetect.i18n import Translator


class LocalizedError(Exception):
    """Base class: holds an i18n key plus its formatting parameters."""

    def __init__(self, key: str, **params: object) -> None:
        self.key = key
        self.params = params
        # The untranslated repr is what lands in logs and tracebacks; it stays
        # readable without a translator being available.
        super().__init__(f"{key} {params}" if params else key)

    def localize(self, translator: Translator) -> str:
        return translator(self.key, **self.params)


class CameraError(LocalizedError):
    """Camera could not be opened, or stopped delivering frames."""


class ModelError(LocalizedError):
    """The MediaPipe model file is missing or unusable."""


class ConfigError(LocalizedError):
    """The settings file exists but cannot be interpreted."""


class CalibrationError(LocalizedError):
    """Calibration produced no usable thresholds.

    Raised rather than returning something plausible: thresholds derived from
    samples that never contained a closed eye would fire on noise, and a
    prototype that silently measures nonsense is worse than one that says the
    calibration has to be repeated.
    """
