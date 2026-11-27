"""Drawing on frames. No computation happens here, ever.

`cv2.putText` renders Hershey vector fonts, which have no glyphs beyond ASCII.
It turns every umlaut in the German HUD into a question mark and raises nothing
while doing it, so the defect only ever shows up in a screenshot. Since the
prototype ships German by default, on-screen text goes through Pillow instead,
which is already a dependency and handles Unicode properly.

Callers never receive a modified input: every function here returns a new
array. Frames flow through the pipeline unchanged so the recorder and the
display cannot disagree about what was measured.

**This module is the only place in the project that mirrors anything.**
Detection runs on the original frame — a mirrored face is still a plausible
face, so the model would label the eyes on the wrong side without raising
anything. `render_frame(mirror=True)` therefore flips the image *and* the
coordinates together, at the very last moment, and nothing upstream ever sees
a mirrored pixel.
"""
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Final, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from blinkdetect.yawn import MOUTH_OUTLINE

if TYPE_CHECKING:  # pragma: no cover - import cycle-free type hints only
    from blinkdetect.landmarks import FaceResult

FONT_CANDIDATES: Final[tuple[str, ...]] = (
    "DejaVuSans.ttf",              # shipped with Pillow on most platforms
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
)
"""Tried in order. The list ends in Pillow's built-in font, so a machine with
none of these still renders text — a missing font must never abort a capture."""

PADDING: Final[int] = 8
LINE_SPACING: Final[float] = 1.35
CORNER_RADIUS: Final[int] = 6

# ---------------------------------------------------------------------------
# Colour convention — BGR, defined once and reused by every later stage.
#
# One palette for the whole prototype: the eye outline keeps the same colour in
# Aufgabe 2 and in the finished GUI, so a screenshot from any step reads the
# same way. Amber stands out against both skin and a dark background, which
# grey and green do not.
# ---------------------------------------------------------------------------

EYE_COLOR: Final[tuple[int, int, int]] = (0, 200, 255)
"""Eyelid contour."""

FACE_BOX_COLOR: Final[tuple[int, int, int]] = (120, 120, 120)
"""Face bounding box — deliberately dull, it is context and not the measurement."""

EAR_POINT_COLOR: Final[tuple[int, int, int]] = (0, 140, 255)
"""The six EAR points, a shade deeper than the contour they sit on."""

IRIS_COLOR: Final[tuple[int, int, int]] = (255, 210, 90)
"""Iris points. Not used in any computation; they make the empirically
verified iris/eye binding visible on screen."""

MOUTH_COLOR: Final[tuple[int, int, int]] = (255, 0, 255)
"""The inner-lip outline the mouth aspect ratio is measured on. Magenta, so it
cannot be mistaken for anything drawn around the eyes."""

MOUTH_LINE_WIDTH: Final[int] = 1
MOUTH_POINT_RADIUS: Final[int] = 2

MESH_COLOR: Final[tuple[int, int, int]] = (110, 110, 110)
"""All 478 points, shown only on request (`--show-all-points`)."""

TEXT_COLOR: Final[tuple[int, int, int]] = (255, 255, 255)
TEXT_BACKGROUND: Final[tuple[int, int, int]] = (0, 0, 0)

EYE_LABEL_SIZE: Final[int] = 13
"""Small enough not to cover the other eye at 640x480."""

SIGNAL_COLOR: Final[tuple[int, int, int]] = (0, 200, 255)
"""The EAR trace in the strip — the same amber as the eye it comes from."""

T_CLOSE_COLOR: Final[tuple[int, int, int]] = (80, 80, 255)
T_OPEN_COLOR: Final[tuple[int, int, int]] = (120, 220, 120)
"""The two hysteresis thresholds. Red is the one that starts a closure, green
the one that ends it; the band between them is the hysteresis, and seeing it as
a band is the point of drawing the strip at all."""


@lru_cache(maxsize=16)
def load_font(size: int) -> ImageFont.ImageFont:
    """First usable font at `size`, cached per size.

    Cached because a `truetype()` call per frame would cost more than the whole
    overlay. Tests call `load_font.cache_clear()` before changing the
    environment.
    """
    for candidate in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(candidate, size)
        except (OSError, ValueError):
            continue  # not installed on this machine, try the next one
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        # Pillow < 10.1 takes no size argument; its bitmap default still draws.
        return ImageFont.load_default()


def draw_text_block(
    image: np.ndarray,
    lines: Sequence[str],
    origin: tuple[int, int] = (12, 12),
    size: int = 16,
    color: tuple[int, int, int] = (255, 255, 255),
    background: tuple[int, int, int] | None = (0, 0, 0),
    background_alpha: float = 0.55,
    max_width: int | None = None,
) -> np.ndarray:
    """Draws `lines` at `origin` and returns a new BGR image.

    `max_width` wraps anything wider than that many pixels; without it a long
    line simply runs off the edge of a 640 px frame, which is how a German
    warning sentence loses its last three words in a screenshot.

    `color` and `background` are BGR, matching everything else that touches an
    OpenCV frame. The translucent panel behind the text is what keeps a white
    HUD legible against a bright wall; without it the text disappears exactly
    when the lighting is good.

    An empty `lines` returns an unchanged copy, so callers can pass a list they
    built conditionally without guarding the call.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected a 3-channel BGR image, got shape {image.shape}")

    canvas = image.copy()
    text = [str(line) for line in lines]
    if not text:
        return canvas

    font = load_font(size)
    if max_width is not None:
        text = wrap_lines(text, font, int(max_width))
    rgb = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

    line_height = max(1, int(round(size * LINE_SPACING)))
    widths = [_text_width(font, line) for line in text]
    block_width = max(widths) if widths else 0
    block_height = line_height * len(text)

    left, top = origin
    if background is not None and background_alpha > 0.0:
        panel = Image.new("RGBA", rgb.size, (0, 0, 0, 0))
        ImageDraw.Draw(panel).rounded_rectangle(
            (
                left - PADDING,
                top - PADDING,
                left + block_width + PADDING,
                top + block_height + PADDING,
            ),
            radius=CORNER_RADIUS,
            fill=(*_bgr_to_rgb(background), int(round(_clamp(background_alpha) * 255))),
        )
        rgb = Image.alpha_composite(rgb.convert("RGBA"), panel).convert("RGB")

    draw = ImageDraw.Draw(rgb)
    for row, line in enumerate(text):
        draw.text((left, top + row * line_height), line,
                  font=font, fill=_bgr_to_rgb(color))

    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def wrap_lines(
    lines: Sequence[str], font: ImageFont.ImageFont, max_width: int
) -> list[str]:
    """Breaks every line that would run past `max_width` pixels.

    Measured with the font that will actually draw the text, not estimated from
    a character count: the HUD mixes `PERCLOS: 6.6 %` with
    `Kalibrierung unzureichend (Trennung 0.111) – bitte während der
    Kalibrierung blinzeln`, and a proportional font makes those two very
    different widths for similar lengths.

    A single word wider than the limit is kept whole rather than split. Such a
    word is a file path or a number, and breaking it in the middle would make
    it unreadable instead of merely long — the panel grows by a few pixels,
    which is the smaller failure.
    """
    limit = max(1, int(max_width))
    wrapped: list[str] = []
    for line in lines:
        if _text_width(font, line) <= limit:
            wrapped.append(line)
            continue
        current = ""
        for word in line.split(" "):
            candidate = word if not current else f"{current} {word}"
            if current and _text_width(font, candidate) > limit:
                wrapped.append(current)
                current = word
            else:
                current = candidate
        wrapped.append(current)
    return wrapped


def mirror_points(points: np.ndarray, width: int) -> np.ndarray:
    """Horizontally mirrors coordinates to match a flipped image.

    `x -> (width - 1) - x`, which is exactly what `cv2.flip(image, 1)` does to
    a pixel column — the `-1` is not cosmetic, without it every drawing sits
    one pixel off. The function is its own inverse, which is what the test
    asserts. Only the x column is touched, so `(N, 2)` and `(N, 3)` arrays are
    both accepted and the depth in `points_3d` survives unchanged.
    """
    mirrored = np.array(points, copy=True)
    mirrored[:, 0] = (width - 1) - mirrored[:, 0]
    return mirrored


def draw_face_box(
    image: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    color: tuple[int, int, int] = FACE_BOX_COLOR,
    thickness: int = 2,
) -> np.ndarray:
    """Rectangle around the measured face; `None` draws nothing."""
    canvas = image.copy()
    if bbox is None:
        return canvas
    left, top, width, height = (int(value) for value in bbox)
    cv2.rectangle(
        canvas, (left, top), (left + width - 1, top + height - 1),
        color, thickness, cv2.LINE_8)
    return canvas


def draw_landmarks(
    image: np.ndarray,
    points: np.ndarray | None,
    indices: Sequence[int] | None = None,
    radius: int = 2,
    color: tuple[int, int, int] = MESH_COLOR,
) -> np.ndarray:
    """Dots at `indices`, or at every point when `indices` is `None`."""
    canvas = image.copy()
    if points is None:
        return canvas
    selected = points if indices is None else points[list(indices)]
    for x, y in _to_pixels(selected):
        cv2.circle(canvas, (x, y), radius, color, -1, cv2.LINE_8)
    return canvas


def draw_mouth(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The eight inner-lip points of `yawn.MOUTH_OUTLINE`, closed into a ring.

    Drawing only — the ratio itself is `yawn.mouth_aspect_ratio`. Like every
    function here it takes points already in the coordinates they will be
    drawn in, so a mirrored frame needs no special case.
    """
    outline = np.asarray(
        [points[index, :2] for index in MOUTH_OUTLINE], dtype=np.float64)
    polygon = np.round(outline).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [polygon], True, MOUTH_COLOR, MOUTH_LINE_WIDTH,
                  cv2.LINE_AA)
    for x, y in np.round(outline).astype(np.int32):
        cv2.circle(image, (int(x), int(y)), MOUTH_POINT_RADIUS, MOUTH_COLOR,
                   -1, cv2.LINE_AA)
    return image


def draw_eye(
    image: np.ndarray,
    points: np.ndarray,
    ring_indices: Sequence[int],
    ear_indices: Sequence[int],
    ring_color: tuple[int, int, int] = EYE_COLOR,
    ear_color: tuple[int, int, int] = EAR_POINT_COLOR,
    thickness: int = 1,
    radius: int = 2,
    label: str | None = None,
    label_anchor: str = "left",
) -> np.ndarray:
    """One eye: the closed eyelid contour plus its six EAR points.

    `label` is drawn above the eye and is passed in already translated —
    this module owns no language. The label is what makes the mirroring
    verifiable by eye: cover the right eye, and the label on that side of the
    screen has to read "right".

    `label_anchor` says which edge of the text is pinned to the eye:
    `"left"` starts the text at the eye's left edge and lets it run to the
    right, `"right"` ends it at the eye's right edge and lets it run to the
    left. The two eyes are given opposite anchors so their labels grow apart
    instead of into each other — a label is about 70 px wide and the eyes are
    only 30 px apart on a distant face, so anchoring both the same way makes
    them collide and turns "Auge links" into an unreadable smear.
    """
    canvas = image.copy()
    ring = _to_pixels(points[list(ring_indices)])
    # The ring tuples are already in contour order (verified on the reference
    # clip), so the polyline closes cleanly without any sorting.
    cv2.polylines(canvas, [ring], True, ring_color, thickness, cv2.LINE_8)
    for x, y in _to_pixels(points[list(ear_indices)]):
        cv2.circle(canvas, (x, y), radius, ear_color, -1, cv2.LINE_8)

    if label:
        text_width = _text_width(load_font(EYE_LABEL_SIZE), label)
        # Anchored on the *panel* edge, not the text edge: `draw_text_block`
        # adds PADDING of background around the glyphs, and two panels that
        # touch look just as broken as two overlapping words.
        if label_anchor == "right":
            left = int(ring[:, 0].max()) - text_width - PADDING
        else:
            left = int(ring[:, 0].min()) + PADDING
        # Clamped so a face at the edge of the picture keeps its label on
        # screen; the panel adds PADDING of its own on either side.
        limit = max(PADDING, canvas.shape[1] - text_width - PADDING)
        origin = (
            min(max(PADDING, left), limit),
            max(PADDING, int(ring[:, 1].min()) - EYE_LABEL_SIZE - PADDING * 2),
        )
        canvas = draw_text_block(
            canvas, [label], origin=origin, size=EYE_LABEL_SIZE,
            color=ring_color, background=TEXT_BACKGROUND, background_alpha=0.45)
    return canvas


def draw_signal_strip(
    image: np.ndarray,
    values: Sequence[float],
    rect: tuple[int, int, int, int],
    value_range: tuple[float, float],
    thresholds: Sequence[tuple[float, tuple[int, int, int]]] = (),
    color: tuple[int, int, int] = SIGNAL_COLOR,
    background: tuple[int, int, int] | None = TEXT_BACKGROUND,
    background_alpha: float = 0.55,
    thickness: int = 1,
) -> np.ndarray:
    """A small time series over the last frames, with its thresholds drawn in.

    `rect` is `(left, top, width, height)` in pixels; `values` are plotted
    oldest to newest, left to right, and `value_range` fixes the vertical scale
    so the trace does not rescale itself every frame — a strip that
    auto-scales makes a threshold crossing invisible, which is the one thing
    this is for.

    Pure rendering, like everything else in this module: the caller owns the
    history and decides the range, and nothing here is fed back into a
    measurement. Values outside the range are clamped to the edge of the strip
    rather than dropped, so a spike still shows as a spike.
    """
    canvas = image.copy()
    left, top, width, height = (int(value) for value in rect)
    height_px, width_px = canvas.shape[:2]
    left = max(0, min(left, width_px - 1))
    top = max(0, min(top, height_px - 1))
    width = max(1, min(width, width_px - left))
    height = max(1, min(height, height_px - top))
    right, bottom = left + width - 1, top + height - 1

    if background is not None and background_alpha > 0.0:
        # cv2 rather than Pillow here: the strip is redrawn every frame, and a
        # filled rectangle blended in place costs a fraction of a round trip
        # through a PIL image.
        panel = canvas.copy()
        cv2.rectangle(panel, (left, top), (right, bottom), background, -1)
        alpha = _clamp(background_alpha)
        cv2.addWeighted(panel, alpha, canvas, 1.0 - alpha, 0.0, canvas)

    low, high = float(value_range[0]), float(value_range[1])
    if high <= low:
        return canvas  # nothing sensible to scale against; the panel stands

    # Everything below is drawn into a view of the rectangle rather than onto
    # the whole frame. An antialiased polyline spreads half a pixel past its
    # own coordinates, and a strip that paints one row outside its panel would
    # smear into whatever the HUD puts next to it. A NumPy slice is a view, so
    # this writes through to `canvas` and clips for free.
    strip = canvas[top:bottom + 1, left:right + 1]

    def to_y(value: float) -> int:
        position = (float(value) - low) / (high - low)
        return int(round((height - 1) * (1.0 - _clamp(position))))

    for level, line_color in thresholds:
        y = to_y(level)
        cv2.line(strip, (0, y), (width - 1, y), line_color, 1, cv2.LINE_8)

    series = [float(value) for value in values]
    if len(series) >= 2:
        step = (width - 1) / (len(series) - 1)
        trace = np.array(
            [(int(round(index * step)), to_y(value))
             for index, value in enumerate(series)],
            dtype=np.int32,
        )
        cv2.polylines(strip, [trace], False, color, thickness, cv2.LINE_AA)
    return canvas


def render_frame(
    image: np.ndarray,
    result: "FaceResult | None",
    *,
    mirror: bool,
    lines: Sequence[str] = (),
    eye_labels: tuple[str, str] | None = None,
    show_all_points: bool = False,
) -> np.ndarray:
    """The one function the scripts and the GUI call to produce a display frame.

    It mirrors the image when asked, mirrors the coordinates to match, draws
    the face box, both eyes and the iris points, and lays the text block on
    top last so the HUD is never mirrored. **Nothing else in the project may
    mirror anything**; keeping that in a single function is what stops the
    anatomical eye labels from silently swapping.

    `result` may be `None`, and `result.points` may be `None`. Both draw the
    text block alone — the frame is built fresh every time, so a lost face
    cannot leave a stale outline hanging on screen.

    `eye_labels` is `(right, left)` in **anatomical** order, matching the
    constants, and arrives already translated.
    """
    # Imported here rather than at module scope: `landmarks` pulls in
    # MediaPipe, which costs over a second to import, and `step1_webcam.py`
    # draws HUD text without ever needing a model.
    from blinkdetect.landmarks import (
        LEFT_EYE_EAR,
        LEFT_EYE_IRIS,
        LEFT_EYE_RING,
        NUM_LANDMARKS,
        RIGHT_EYE_EAR,
        RIGHT_EYE_IRIS,
        RIGHT_EYE_RING,
    )

    width = int(image.shape[1])
    canvas = cv2.flip(image, 1) if mirror else image.copy()

    points = None if result is None else result.points
    if result is not None and points is not None and len(points) >= NUM_LANDMARKS:
        bbox = result.bbox
        if mirror:
            points = mirror_points(points, width)
            bbox = _mirror_bbox(bbox, width)

        canvas = draw_face_box(canvas, bbox)
        if show_all_points:
            canvas = draw_landmarks(canvas, points, radius=1, color=MESH_COLOR)

        right_label, left_label = eye_labels if eye_labels else (None, None)
        # Each label grows away from the other. Which eye sits on which side of
        # the picture depends on `mirror`, so the anchors are decided from the
        # coordinates as they will actually be drawn — not from the anatomical
        # name, which is exactly the side that flips.
        right_on_the_left = (points[list(RIGHT_EYE_RING), 0].mean()
                             < points[list(LEFT_EYE_RING), 0].mean())
        canvas = draw_eye(canvas, points, RIGHT_EYE_RING, RIGHT_EYE_EAR,
                          label=right_label,
                          label_anchor="right" if right_on_the_left else "left")
        canvas = draw_eye(canvas, points, LEFT_EYE_RING, LEFT_EYE_EAR,
                          label=left_label,
                          label_anchor="left" if right_on_the_left else "right")
        canvas = draw_landmarks(
            canvas, points, RIGHT_EYE_IRIS + LEFT_EYE_IRIS,
            radius=1, color=IRIS_COLOR)
        canvas = draw_mouth(canvas, points)

    if not lines:
        return canvas
    # The HUD is wrapped to the frame it is drawn on, so a long sentence loses
    # no words. `draw_text_block` starts at x = 12 and pads the panel by
    # PADDING on either side, so that is what has to fit.
    return draw_text_block(canvas, lines, max_width=width - 12 - 2 * PADDING)


def _mirror_bbox(
    bbox: tuple[int, int, int, int] | None, width: int
) -> tuple[int, int, int, int] | None:
    """Mirrors a box the same way `mirror_points` mirrors a point.

    The right edge becomes the left one: `x + w - 1` maps to `width - 1 - x`,
    so the new left edge is `width - x - w`.
    """
    if bbox is None:
        return None
    left, top, box_width, height = bbox
    return width - left - box_width, top, box_width, height


def _to_pixels(points: np.ndarray) -> np.ndarray:
    """Sub-pixel landmark coordinates as the integer array OpenCV wants."""
    return np.rint(np.asarray(points, dtype=np.float64)[:, :2]).astype(np.int32)


def _text_width(font: ImageFont.ImageFont, line: str) -> int:
    if not line:
        return 0
    box = font.getbbox(line)
    return int(box[2] - box[0])


def _bgr_to_rgb(color: tuple[int, int, int]) -> tuple[int, int, int]:
    blue, green, red = color
    return int(red), int(green), int(blue)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))
