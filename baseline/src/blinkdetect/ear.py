"""Eye openness as a number — the Eye Aspect Ratio, and nothing else.

`EAR` after Soukupová & Čech, *Real-Time Eye Blink Detection using Facial
Landmarks* (2016): the ratio of eyelid height to eye width, measured on six
landmarks per eye.

    EAR = (‖p2 − p6‖ + ‖p3 − p5‖) / (2 · ‖p1 − p4‖)

          p2   p3                  p1  outer corner
       p1 ·-----·- p4              p4  inner corner
          p6   p5                  p2/p3 upper lid, p6/p5 lower lid

The property the whole prototype rests on is that this is a **ratio**: move
the face closer to the camera and both the eyelid height and the eye width
grow by the same factor, so the quotient does not change. Camera distance
therefore does not need to be controlled, and `tests/test_ear.py` proves it by
scaling a synthetic eye by three and asserting the value is unchanged.

Two variants live here:

* `eye_aspect_ratio` — the classic two-pair formula, comparable to every
  published EAR number.
* `eye_aspect_ratio_robust` — the same quantity over three vertical pairs. The
  project default, because a third pair keeps one grossly misplaced lid point
  from owning half the measurement.

Both are "mean lid height ÷ eye width", so they share a scale — the classic
formula's factor 2 is the average over its two pairs, and the robust one
averages three. They are still not interchangeable: the third pair sits over
the middle of the lid, where a real eye is tallest, so on
`recordings/reference_normal.mp4` the robust value runs **4.7 % above** the
classic one (sd 0.1 % over 1351 frames). Small enough to look like the same
number, large enough to move every threshold — which is why a threshold is
never a constant here. It comes from `calibration.py`, measured through
whichever variant is actually in use.

What the third pair does **not** buy is precision, and that was worth
measuring rather than assuming. Over 1091 open-eye frames the high-frequency
noise of the three pairs correlates at 0.99: MediaPipe moves the whole eyelid
contour together, so the three distances carry one shared error rather than
three independent ones, and averaging them cancels nothing. Relative noise
comes out at 2.159 % for the classic variant and 2.160 % for the robust one.
The reason the decision path needs `MedianFilter` is exactly this — the noise
that matters is a whole-contour excursion, which only a median over *time* can
remove.

This module computes and filters. It does not decide what "closed" means —
that is `calibration.py` — and it does not count anything, which is
`blink.py`. It also knows nothing about MediaPipe: it takes the plain NumPy
array of pixel coordinates that `landmarks.FaceResult` carries.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Final, Literal, Sequence

import numpy as np

from blinkdetect.landmarks import LEFT_EYE_EAR, RIGHT_EYE_EAR

Eye = Literal["left", "right"]

_MIN_WIDTH: Final[float] = 1e-6
"""Below this the eye width is numerically zero — degenerate landmarks, a
collapsed face box, or a point array full of duplicates. The ratio is reported
as `0.0` there instead of raising: a lost measurement is a normal event in a
video stream, and the frame is dropped one stage later by the validity gate,
not by an exception in the middle of the loop."""

# ---------------------------------------------------------------------------
# Landmark indices for the robust variant
#
# Anatomical labelling, exactly as in `landmarks.py`: RIGHT_* is the person's
# right eye, which appears on the left half of an unmirrored frame. The first
# two vertical pairs are the classic p2/p6 and p3/p5; the third adds the pair
# over the middle of the lid, which is where the eyelid moves most.
# ---------------------------------------------------------------------------

RIGHT_EYE_VERTICAL: Final[tuple[tuple[int, int], ...]] = (
    (160, 144), (158, 153), (159, 145),
)
RIGHT_EYE_WIDTH: Final[tuple[int, int]] = (33, 133)

LEFT_EYE_VERTICAL: Final[tuple[tuple[int, int], ...]] = (
    (385, 380), (387, 373), (386, 374),
)
LEFT_EYE_WIDTH: Final[tuple[int, int]] = (362, 263)

EAR_INDICES: Final[dict[str, tuple[int, ...]]] = {
    "right": RIGHT_EYE_EAR,
    "left": LEFT_EYE_EAR,
}
"""The six classic points per eye, so callers can pick an eye by name instead
of importing two constants and choosing between them."""


@dataclass(frozen=True)
class EyeOpenness:
    """The measurement of one frame: one value per eye.

    Both eyes are kept, never just their average. Averaging first would hide
    the two cases that matter: a one-sided shadow, which shows up as a large
    `asymmetry` while the mean still looks healthy, and a wink, which is not a
    blink.

    `left` and `right` are **anatomical** — the person's own left and right,
    not the side of the screen they appear on.
    """

    left: float
    right: float

    @property
    def mean(self) -> float:
        """The value the blink decision is made on."""
        return (self.left + self.right) / 2.0

    @property
    def asymmetry(self) -> float:
        """`|left − right|`, a lighting diagnostic rather than a measurement.

        Both eyes close together, so a persistent difference is a property of
        the illumination or of the head angle, not of the eyelids. It is
        displayed and exported so an implausible reading can be explained
        afterwards instead of guessed at.
        """
        return abs(self.left - self.right)


def eye_aspect_ratio(points: np.ndarray, indices: Sequence[int]) -> float:
    """Classic six-point EAR (Soukupová & Čech 2016).

    `indices` are the six landmarks in the order the formula expects —
    `p1, p2, p3, p4, p5, p6` — which is exactly the order of
    `landmarks.RIGHT_EYE_EAR` and `landmarks.LEFT_EYE_EAR`.

    Returns `0.0` when the eye width is ~0 rather than raising; see
    `_MIN_WIDTH`.
    """
    p1, p2, p3, p4, p5, p6 = _select(points, indices, expected=6)
    width = _distance(p1, p4)
    if width < _MIN_WIDTH:
        return 0.0
    return float((_distance(p2, p6) + _distance(p3, p5)) / (2.0 * width))


def eye_aspect_ratio_robust(points: np.ndarray, eye: Eye) -> float:
    """Three vertical pairs instead of two, averaged over the eye width.

    No factor 2 in the denominator, because the classic formula's 2 is only
    the average over its two pairs; this averages three the same way, so the
    two variants share a scale. On a real eye this one still reads about 4.7 %
    higher — the extra pair spans the middle of the lid, which is its tallest
    point. See the module docstring for what that costs and what it does not
    buy.

    Returns `0.0` on a degenerate eye width, like the classic variant.
    """
    vertical, width_pair = _robust_indices(eye)
    corners = _select(points, width_pair, expected=2)
    width = _distance(corners[0], corners[1])
    if width < _MIN_WIDTH:
        return 0.0

    heights = [
        _distance(*_select(points, pair, expected=2)) for pair in vertical
    ]
    return float(sum(heights) / len(heights) / width)


def eye_openness(points: np.ndarray, robust: bool = True) -> EyeOpenness:
    """Both eyes of one frame, in the anatomical order the dataclass expects.

    The single place the choice between the two formulas is made, so a script
    or the GUI switches variant with one flag and cannot end up measuring one
    eye classically and the other robustly.
    """
    if robust:
        return EyeOpenness(
            left=eye_aspect_ratio_robust(points, "left"),
            right=eye_aspect_ratio_robust(points, "right"),
        )
    return EyeOpenness(
        left=eye_aspect_ratio(points, LEFT_EYE_EAR),
        right=eye_aspect_ratio(points, RIGHT_EYE_EAR),
    )


class MedianFilter:
    """Kills single-frame landmark spikes without blurring a blink edge.

    A median is the right filter here and a mean is not: one badly placed
    landmark moves a mean by a third of its error, while a median of three
    ignores it completely. What a median cannot do is invent a value, so a
    real closure survives it with at most one frame of delay.

    **The window stays at three in the decision path.** A blink is 100–400 ms,
    i.e. 3–12 frames at 30 FPS; a window of five would average a short blink
    away entirely, and the value the prototype exists to measure would
    disappear into the filter. Longer windows are allowed for display values
    only, where a lost blink costs nothing.

    Warm-up returns the median of the samples seen so far rather than `None`
    or a placeholder: the caller is drawing a HUD from the first frame on, and
    a sentinel value would have to be special-cased by everyone.
    """

    def __init__(self, window: int = 3) -> None:
        if window < 1:
            raise ValueError(f"window must be at least 1, got {window}")
        self._window = int(window)
        self._samples: deque[float] = deque(maxlen=int(window))

    @property
    def window(self) -> int:
        return self._window

    @property
    def samples(self) -> int:
        """How many values are currently in the window."""
        return len(self._samples)

    def push(self, value: float) -> float:
        """Adds `value` and returns the filtered result for this frame."""
        self._samples.append(float(value))
        ordered = sorted(self._samples)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        # An even window has no single middle sample. Averaging the two makes
        # `window=2` behave sensibly rather than arbitrarily picking a side;
        # the project uses 3, so this path is a courtesy, not a hot path.
        return (ordered[middle - 1] + ordered[middle]) / 2.0

    def reset(self) -> None:
        """Empties the window — call it when the face was lost or the source
        changed, so values from before the gap cannot leak into after it."""
        self._samples.clear()


def _robust_indices(eye: Eye) -> tuple[tuple[tuple[int, int], ...], tuple[int, int]]:
    if eye == "right":
        return RIGHT_EYE_VERTICAL, RIGHT_EYE_WIDTH
    if eye == "left":
        return LEFT_EYE_VERTICAL, LEFT_EYE_WIDTH
    raise ValueError(f"eye must be 'left' or 'right', got {eye!r}")


def _select(
    points: np.ndarray, indices: Sequence[int], expected: int
) -> np.ndarray:
    """The requested rows as float64 `(expected, 2)`.

    Float64 on purpose: the landmark arrays are float32, and the differences
    between two points of a closed eyelid are single-digit pixels, where
    float32 rounding is a visible fraction of the signal.
    """
    chosen = tuple(indices)
    if len(chosen) != expected:
        raise ValueError(f"expected {expected} indices, got {len(chosen)}")
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError(f"expected an (N, 2) point array, got shape {array.shape}")
    if max(chosen) >= len(array):
        raise IndexError(
            f"landmark index {max(chosen)} is outside an array of {len(array)}")
    return array[list(chosen), :2]


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))
