"""Guards the bilingual catalogue.

These tests are the reason the project can promise "German and English"
without anyone having to eyeball every screen: a half-translated string or a
placeholder that exists in one language but not the other fails the build.
"""
from __future__ import annotations

import pytest

from blinkdetect.errors import CameraError, LocalizedError
from blinkdetect.i18n import (
    DEFAULT_LANGUAGE,
    LANGUAGES,
    MESSAGES,
    Translator,
    placeholders,
)


@pytest.mark.parametrize("key", sorted(MESSAGES))
def test_every_key_exists_in_every_language(key: str) -> None:
    missing = [lang for lang in LANGUAGES if not MESSAGES[key].get(lang)]
    assert not missing, f"{key} is missing: {missing}"


@pytest.mark.parametrize("key", sorted(MESSAGES))
def test_placeholders_match_across_languages(key: str) -> None:
    """A `{count}` in German that is `{number}` in English silently renders
    the raw template. Catch that here instead of in a screenshot."""
    per_language = {lang: placeholders(MESSAGES[key][lang]) for lang in LANGUAGES}
    reference = per_language[DEFAULT_LANGUAGE]
    for lang, names in per_language.items():
        assert names == reference, (
            f"{key}: {lang} uses {sorted(names)}, "
            f"{DEFAULT_LANGUAGE} uses {sorted(reference)}")


@pytest.mark.parametrize("key", sorted(MESSAGES))
@pytest.mark.parametrize("lang", LANGUAGES)
def test_every_message_formats(key: str, lang: str) -> None:
    """Renders each message with dummy values; catches stray braces."""
    translator = Translator(lang)  # type: ignore[arg-type]
    params = {name: 1 for name in placeholders(MESSAGES[key][lang])}
    rendered = translator(key, **params)
    assert rendered and "{" not in rendered


def test_languages_produce_different_text() -> None:
    """Sanity check that the switch actually switches something."""
    de = Translator("de")("camera.not_found", index=0)
    en = Translator("en")("camera.not_found", index=0)
    assert de != en
    assert "0" in de and "0" in en


def test_german_uses_real_umlauts_not_transliterations() -> None:
    """Guards against dodging the console encoding problem by writing
    "Umgebungspruefung" instead of "Umgebungsprüfung". The fix belongs in
    `console.enable_utf8_output()`, not in the catalogue."""
    german = " ".join(entry["de"] for entry in MESSAGES.values())
    assert any(char in german for char in "äöüÄÖÜß")


def test_unknown_key_is_visible_but_harmless() -> None:
    assert Translator()("does.not.exist") == "<does.not.exist>"


def test_missing_parameter_does_not_raise() -> None:
    """A caller forgetting a parameter must not take down the UI."""
    assert Translator("en")("camera.not_found") == MESSAGES["camera.not_found"]["en"]


def test_invalid_language_rejected() -> None:
    with pytest.raises(ValueError):
        Translator("fr")  # type: ignore[arg-type]


def test_localized_error_translates_in_both_languages() -> None:
    error = CameraError("camera.not_found", index=2)
    assert isinstance(error, LocalizedError)
    assert error.localize(Translator("de")) == "Keine Kamera an Index 2 gefunden."
    assert error.localize(Translator("en")) == "No camera found at index 2."


def test_localized_error_repr_survives_without_translator() -> None:
    """What ends up in a traceback must still identify the problem."""
    assert "camera.not_found" in str(CameraError("camera.not_found", index=2))
