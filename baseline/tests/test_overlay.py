"""Overlay drawing, including the umlaut regression this module exists for.

`cv2.putText` renders "Auflösung" as "Aufl?sung" and raises nothing while doing
it, so the only way to keep that from shipping is a test that draws the word
and checks that pixels actually changed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import ImageFont

from blinkdetect import overlay as overlay_module
from blinkdetect.overlay import (
    FONT_CANDIDATES,
    draw_text_block,
    load_font,
    wrap_lines,
)

GERMAN_HUD = ["Auflösung: 640x480", "FPS: 29,7", "Quelle: camera:0"]


@pytest.fixture
def canvas() -> np.ndarray:
    """Mid-grey, so both black backgrounds and white text change pixels."""
    return np.full((160, 480, 3), 128, dtype=np.uint8)


@pytest.fixture(autouse=True)
def clear_font_cache():
    """The font cache is module-level; a monkeypatched font must not leak into
    the next test, nor a real one into the fallback test."""
    load_font.cache_clear()
    yield
    load_font.cache_clear()


def test_returns_a_new_array_and_leaves_the_input_alone(canvas: np.ndarray) -> None:
    """Frames flow on to the recorder unchanged; drawing must not be a side
    effect on the caller's buffer."""
    before = canvas.copy()
    result = draw_text_block(canvas, ["hello"])

    assert result is not canvas
    assert np.array_equal(canvas, before)
    assert result.shape == canvas.shape
    assert result.dtype == canvas.dtype


def test_german_text_changes_pixels_and_does_not_raise(canvas: np.ndarray) -> None:
    result = draw_text_block(canvas, GERMAN_HUD)
    assert not np.array_equal(result, canvas)


def test_every_umlaut_and_the_sharp_s_render(canvas: np.ndarray) -> None:
    """Each glyph separately: a font may cover ö and still miss ß."""
    for text in ("ä", "ö", "ü", "Ä", "Ö", "Ü", "ß", "—", "…"):
        result = draw_text_block(canvas, [text], background=None)
        assert not np.array_equal(result, canvas), f"{text!r} drew nothing"


def test_empty_lines_return_an_unchanged_copy(canvas: np.ndarray) -> None:
    result = draw_text_block(canvas, [])
    assert result is not canvas
    assert np.array_equal(result, canvas)


def test_background_panel_darkens_the_area_behind_the_text(
        canvas: np.ndarray) -> None:
    with_panel = draw_text_block(canvas, ["x" * 20], background=(0, 0, 0))
    without_panel = draw_text_block(canvas, ["x" * 20], background=None)
    assert with_panel.mean() < without_panel.mean()


def test_background_alpha_controls_the_strength(canvas: np.ndarray) -> None:
    faint = draw_text_block(canvas, ["x" * 20], background_alpha=0.1)
    solid = draw_text_block(canvas, ["x" * 20], background_alpha=1.0)
    assert solid.mean() < faint.mean()


def test_alpha_zero_behaves_like_no_background(canvas: np.ndarray) -> None:
    assert np.array_equal(
        draw_text_block(canvas, ["abc"], background_alpha=0.0),
        draw_text_block(canvas, ["abc"], background=None))


def test_colour_is_interpreted_as_bgr(canvas: np.ndarray) -> None:
    """Everything else touching an OpenCV frame is BGR; the overlay converts
    internally, and getting that backwards would swap red and blue."""
    blue = draw_text_block(canvas, ["████"], color=(255, 0, 0), background=None)
    channel_means = blue.reshape(-1, 3).mean(axis=0)
    assert channel_means[0] > channel_means[2]


def test_more_lines_cover_more_of_the_image(canvas: np.ndarray) -> None:
    one = draw_text_block(canvas, ["line"], background=(0, 0, 0))
    three = draw_text_block(canvas, ["line"] * 3, background=(0, 0, 0))
    assert (three != canvas).sum() > (one != canvas).sum()


def test_origin_moves_the_block(canvas: np.ndarray) -> None:
    top_left = draw_text_block(canvas, ["abc"], origin=(12, 12))
    lower = draw_text_block(canvas, ["abc"], origin=(12, 90))
    assert not np.array_equal(top_left, lower)


def test_drawing_outside_the_image_is_clipped_not_fatal(
        canvas: np.ndarray) -> None:
    result = draw_text_block(canvas, ["off the edge"], origin=(460, 150))
    assert result.shape == canvas.shape


def test_non_bgr_input_is_rejected() -> None:
    with pytest.raises(ValueError):
        draw_text_block(np.zeros((10, 10), dtype=np.uint8), ["x"])


def test_non_string_lines_are_accepted(canvas: np.ndarray) -> None:
    """Callers assemble HUD lines from measured numbers; a stray float must
    not take down the capture loop."""
    result = draw_text_block(canvas, [29.7, 640])  # type: ignore[list-item]
    assert not np.array_equal(result, canvas)


# --------------------------------------------------------------------------
# wrapping
#
# A HUD line is a translated sentence, and German sentences are long. The
# status line of `step5_perclos.py` — "Kalibrierung unzureichend (Trennung
# 0.111) – bitte während der Kalibrierung blinzeln" with its `Status: ` prefix
# — measures 649 px at size 16 against the 612 px a 640 px frame offers, and
# ran off the edge in the live check of PLAN-05.
# --------------------------------------------------------------------------

LONG_LINE = ("Status: Kalibrierung unzureichend (Trennung 0.111) – bitte "
             "während der Kalibrierung blinzeln")


def test_a_short_line_is_left_alone() -> None:
    font = load_font(16)
    assert wrap_lines(["FPS: 29,7"], font, 400) == ["FPS: 29,7"]


def test_a_long_line_is_broken_into_pieces_that_fit() -> None:
    font = load_font(16)
    limit = 300
    pieces = wrap_lines([LONG_LINE], font, limit)
    assert len(pieces) > 1
    assert all(overlay_module._text_width(font, piece) <= limit
               for piece in pieces)


def test_wrapping_loses_no_words() -> None:
    """The point of wrapping is that the last three words survive."""
    font = load_font(16)
    pieces = wrap_lines([LONG_LINE], font, 300)
    assert " ".join(pieces).split() == LONG_LINE.split()


def test_a_single_word_wider_than_the_limit_is_kept_whole() -> None:
    """A path or a number broken in the middle is unreadable; a panel a few
    pixels too wide is merely untidy."""
    font = load_font(16)
    word = "D:/blink-detection-prototype/recordings/reference_normal.mp4"
    assert wrap_lines([word], font, 40) == [word]


def test_max_width_makes_the_block_narrower(canvas: np.ndarray) -> None:
    wide = draw_text_block(canvas, [LONG_LINE])
    narrow = draw_text_block(canvas, [LONG_LINE], max_width=200)
    # The wrapped block is taller and no wider than the limit plus its padding.
    assert _painted_columns(narrow) < _painted_columns(wide)
    assert _painted_rows(narrow) > _painted_rows(wide)


def test_render_frame_wraps_the_hud_to_the_frame() -> None:
    """The frame width is known there, so no caller has to pass it.

    The control group is the same line drawn without a limit: it paints all the
    way to the last column, which on a 640 px frame means the sentence was
    silently cut off. That is exactly what the live check of PLAN-05 showed.
    """
    from blinkdetect.overlay import render_frame

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    wrapped = _rightmost_painted(render_frame(
        frame, None, mirror=False, lines=[LONG_LINE]))
    unwrapped = _rightmost_painted(draw_text_block(frame, [LONG_LINE]))

    assert unwrapped == 639, "the fixture no longer overflows a 640 px frame"
    assert wrapped < 639, "the HUD still runs off the right edge"


def _rightmost_painted(image: np.ndarray) -> int:
    painted = np.argwhere((image > 0).any(axis=2))
    assert painted.size > 0
    return int(painted[:, 1].max())


def _painted_columns(image: np.ndarray) -> int:
    return int(((image != 128).any(axis=2)).any(axis=0).sum())


def _painted_rows(image: np.ndarray) -> int:
    return int(((image != 128).any(axis=2)).any(axis=1).sum())


# --------------------------------------------------------------------------
# font resolution
# --------------------------------------------------------------------------

def hide_font_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulates a machine on which none of `FONT_CANDIDATES` is installed.

    Only lookups by path are refused. Pillow's built-in font is loaded from
    memory through the same `truetype()` entry point, and refusing that too
    would test a broken Pillow rather than a missing font.
    """
    real = ImageFont.truetype

    def refuse_files(font, *args, **kwargs):  # noqa: ANN001
        if isinstance(font, (str, Path)):
            raise OSError("cannot open resource")
        return real(font, *args, **kwargs)

    monkeypatch.setattr(overlay_module.ImageFont, "truetype", refuse_files)


def test_font_loading_falls_back_when_no_font_file_is_installed(
        monkeypatch: pytest.MonkeyPatch, canvas: np.ndarray) -> None:
    """Losing a capture over a missing font file would be absurd."""
    hide_font_files(monkeypatch)

    assert load_font(16) is not None
    assert not np.array_equal(draw_text_block(canvas, ["fallback"]), canvas)


def test_font_loading_survives_a_pillow_without_sized_default(
        monkeypatch: pytest.MonkeyPatch, canvas: np.ndarray) -> None:
    """Pillow below 10.1 takes no `size` argument on `load_default`; the
    unsized bitmap font is then the last resort and still has to draw."""
    hide_font_files(monkeypatch)
    real_default = ImageFont.load_default

    def refuse_sized(**kwargs):  # noqa: ANN003
        if kwargs:
            raise TypeError("load_default() takes no keyword arguments")
        return real_default()

    monkeypatch.setattr(overlay_module.ImageFont, "load_default", refuse_sized)

    assert load_font(16) is not None
    assert not np.array_equal(draw_text_block(canvas, ["fallback"]), canvas)


def test_font_is_cached_per_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """One font lookup per frame would cost more than the drawing does."""
    calls: list[int] = []
    real = ImageFont.truetype

    def counting(font, size=10, *args, **kwargs):  # noqa: ANN001
        calls.append(size)
        return real(font, size, *args, **kwargs)

    monkeypatch.setattr(overlay_module.ImageFont, "truetype", counting)

    load_font(16)
    after_first = len(calls)
    assert after_first >= 1

    load_font(16)
    assert len(calls) == after_first, "the second call must come from the cache"

    load_font(24)
    assert len(calls) > after_first, "a new size has to be resolved once"
    assert 24 in calls


def test_font_candidates_are_ordered_with_a_portable_font_first() -> None:
    assert FONT_CANDIDATES[0] == "DejaVuSans.ttf"
    assert any("Windows/Fonts" in candidate for candidate in FONT_CANDIDATES)
