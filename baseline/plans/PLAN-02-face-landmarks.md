# PLAN-02 — Face, eye and landmark detection

> **Aufgabe 2** — Gesichts- und Augenerkennung.
> Prerequisite: PLAN-01 complete and committed.
> Read `plans/00-CONTEXT.md`, then `CLAUDE.md`, then this file.

## Objective

Wrap MediaPipe's `FaceLandmarker` in an interface the rest of the project can
use without knowing MediaPipe exists, and draw what it finds. This plan owns
the two decisions that are painful to reverse later: **which landmark indices
mean which eye**, and **how mirroring is handled**.

## Scope

### Deliver

| File | Purpose |
|---|---|
| `src/blinkdetect/landmarks.py` | `FaceResult`, `FaceLandmarkDetector`, eye index constants |
| `src/blinkdetect/overlay.py` | extended: face box, eye contours, landmark points, mirroring |
| `scripts/step2_landmarks.py` | standalone demo for Aufgabe 2 |
| `tests/test_landmarks.py`, `tests/test_overlay_draw.py` | |
| `docs/02_landmarks.md` | bilingual documentation |

### Do NOT do in this plan

- No EAR computation — that is PLAN-03, even though it is one line away.
- No blink logic, no PERCLOS, no GUI, no threading.
- Do not switch to a different model file or model variant.
- Do not add `mp.solutions` fallbacks. That API no longer exists.

---

## Specification

### `landmarks.py`

```python
@dataclass(frozen=True)
class FaceResult:
    points: np.ndarray | None        # (478, 2) float32, PIXELS in the ORIGINAL frame
    points_3d: np.ndarray | None     # (478, 3) float32, normalised MediaPipe coords
    bbox: tuple[int, int, int, int] | None   # x, y, w, h in original frame
    face_count: int                  # how many faces were found in total
    blendshapes: dict[str, float]    # empty when unavailable
    timestamp: float

    @property
    def detected(self) -> bool: ...  # points is not None


class FaceLandmarkDetector:
    def __init__(
        self,
        model_path: Path | None = None,   # default: <repo>/models/face_landmarker.task
        max_faces: int = 2,               # >1 so "several people" can be reported
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None: ...

    def detect(self, frame: Frame) -> FaceResult: ...
    def close(self) -> None: ...
    def __enter__(self) -> "FaceLandmarkDetector": ...
    def __exit__(self, *exc) -> None: ...
```

Construction raises `ModelError("model.missing")` when the `.task` file is
absent — never a bare `FileNotFoundError`.

**Three rules that must be implemented exactly:**

1. **Monotonic timestamps.** `detect_for_video` throws if the timestamp is not
   strictly greater than the previous one, and two frames can land in the same
   millisecond at 30 FPS. Keep `self._last_ts_ms` and use
   `ts = max(self._last_ts_ms + 1, int(frame.timestamp * 1000))`. This is the
   single most likely runtime crash in this plan — test it explicitly.

2. **Detect on the original frame.** Never mirror before detection. A mirrored
   face is still a plausible face, so the model assigns the anatomical labels
   to the wrong side and left/right eye silently swap. Mirroring is a
   *display* concern and lives in `overlay.py`.

3. **Largest face wins.** With several faces, select the one with the largest
   bounding-box area and report `face_count` for the UI to surface. Selection
   must be stable frame to frame — pick by area, not by list order.

### Eye index constants

```python
# Anatomical: RIGHT_* is the person's right eye, which appears on the LEFT
# side of an unmirrored image. Labels follow the person, never the image.
RIGHT_EYE_EAR: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
LEFT_EYE_EAR:  tuple[int, ...] = (362, 385, 387, 263, 373, 380)
#                                 p1   p2   p3   p4   p5   p6

RIGHT_EYE_RING = (33, 7, 163, 144, 145, 153, 154, 155, 133,
                  173, 157, 158, 159, 160, 161, 246)
LEFT_EYE_RING  = (362, 382, 381, 380, 374, 373, 390, 249, 263,
                  466, 388, 387, 386, 385, 384, 398)

IRIS_A = (468, 469, 470, 471, 472)   # centre first — WHICH EYE IS UNVERIFIED
IRIS_B = (473, 474, 475, 476, 477)
```

**The iris block assignment is genuinely disputed across sources — do not
guess it.** Determine it empirically: on the reference clip, compare the mean
x of `IRIS_A` against the mean x of `RIGHT_EYE_RING` and `LEFT_EYE_RING`, and
bind `RIGHT_EYE_IRIS` / `LEFT_EYE_IRIS` to whichever matches. Write the
verified result into the constants **and** into `docs/02_landmarks.md`, and add
a test that asserts the binding still holds on the reference clip (skipped when
the clip is absent). The same empirical check applies to the two ring tuples.

### `overlay.py` additions

```python
def mirror_points(points: np.ndarray, width: int) -> np.ndarray: ...   # x -> W-1-x
def draw_face_box(image, bbox, color=..., thickness=2) -> np.ndarray
def draw_eye(image, points, ring_indices, ear_indices, ...) -> np.ndarray
def draw_landmarks(image, points, indices, radius=2, ...) -> np.ndarray
def render_frame(image, result, *, mirror: bool, lines: Sequence[str]) -> np.ndarray
```

`render_frame` is the one function the scripts call: it mirrors the image when
asked, mirrors the point coordinates to match, draws box + eyes + points, and
finally lays the text block on top. Nothing else may mirror anything.

Colour convention, reused by every later plan — define it once here as module
constants: eyes `(0, 200, 255)` amber-ish, face box `(120, 120, 120)`, EAR
points `(0, 140, 255)`, text white on a translucent dark block.

### `scripts/step2_landmarks.py`

Flags: `--source`, `--lang`, `--no-mirror`, `--show-all-points`.

Displays, per Aufgabe 2: the detected face, the eye landmarks, left and right
eye separately marked, the detection status, and the current FPS.

HUD lines: status (`detected` / `no face` / `N faces`), FPS, resolution,
inference time in ms, quit hint. When no face is detected the HUD must say so
explicitly and the last-known drawing must **not** be left on screen.

### i18n keys to add

| Key | de | en |
|---|---|---|
| `face.detected` | `Gesicht erkannt` | `Face detected` |
| `face.not_detected` | `Kein Gesicht erkannt` | `No face detected` |
| `face.multiple` | `{count} Gesichter erkannt – Messung am größten Gesicht` | `{count} faces detected – measuring the largest` |
| `hud.status` | `Status` | `Status` |
| `hud.inference` | `Inferenz` | `Inference` |
| `hud.eye_left` | `Auge links` | `Left eye` |
| `hud.eye_right` | `Auge rechts` | `Right eye` |

---

## Tests

MediaPipe needs a real face, which tests do not have. Split accordingly.

**Unit tests — always run, no model, no camera.**
- A `FakeLandmarker` injected into `FaceLandmarkDetector` (accept an optional
  `landmarker=` argument, or a `_create_landmarker` hook to monkeypatch).
- No face in the result → `FaceResult.detected is False`, `points is None`,
  `face_count == 0`.
- One face → `points.shape == (478, 2)`, values in pixels, bbox inside the
  frame bounds.
- Two faces of different sizes → the larger one is selected, `face_count == 2`.
- **Monotonic timestamps:** feed two frames whose `timestamp` maps to the same
  millisecond and assert the second call receives a strictly larger value.
- Missing model file → `ModelError("model.missing")`.
- `close()` is idempotent; the context manager releases.

**Overlay tests — always run.**
- `mirror_points` is its own inverse for width `W`.
- `render_frame(mirror=True)` on a synthetic frame produces the horizontal
  mirror of `render_frame(mirror=False)` for the image content.
- Drawing with `points=None` returns a frame with only the text block.

**Integration test — gated.**
- `@pytest.mark.skipif(not RECORDING.exists())` on
  `recordings/reference_normal.mp4`.
- Run the real detector over the clip; assert the detection rate is ≥ 90 %,
  `points` stay inside the frame, and the iris/ring binding described above
  holds. Mark it `@pytest.mark.slow` and keep it under ~20 s.

---

## Verification

```bash
.venv/Scripts/python.exe -m pytest
```

```bash
.venv/Scripts/python.exe scripts/step2_landmarks.py --source recordings/reference_normal.mp4 --lang en
```

If the reference clip does not exist yet, ask the user to record it with
`tools/record_clip.py` before claiming this plan done — the integration test
and every later plan depend on it.

Also confirm the process exits cleanly at end of file rather than hanging.

---

## Manual verification by the user

```bash
D:/blink-detection-prototype/.venv/Scripts/python.exe D:/blink-detection-prototype/scripts/step2_landmarks.py
```

Ask exactly:

1. Are both eyes outlined, and are the six EAR points visible on each?
2. **Cover your right eye with your hand.** Does the label that highlights say
   *right* eye? (This is the mirroring check. If it says left, rule 2 above was
   violated.)
3. Move your head left/right and up/down — do the outlines stay glued to the
   eyes, or do they lag and jitter?
4. Step out of frame: does the status switch to "Kein Gesicht erkannt" and do
   the drawings disappear entirely?
5. If a second person is available, have them enter the frame: does it report
   two faces and keep measuring the larger one?
6. What inference time does the HUD show? (Expected ≈ 10–13 ms.)

---

## Documentation — `docs/02_landmarks.md`

Bilingual. The Aufgabe explicitly asks for these five points, so use them as
the section headings:

- **Verwendete Bibliothek** — MediaPipe Tasks API, why, and why not
  `mp.solutions` / dlib / Haar cascades.
- **Ausgewählte Gesichtspunkte** — the index tables, with the diagram of which
  point is p1…p6, and the empirically verified iris binding.
- **Stabilität der Erkennung** — measured detection rate on the reference clip,
  observed jitter, inference time.
- **Verhalten bei fehlender Gesichtserkennung** — status text, no stale
  drawings, downstream frames marked invalid.
- **Verhalten bei mehreren Personen** — largest-face selection, count reported.

Document the mirroring rule prominently with the reason, and state that eye
labels are anatomical.

---

## Definition of Done

- [ ] All five deliverable files exist.
- [ ] `pytest` green, count grown by at least 20.
- [ ] The iris/ring binding is empirically verified and documented, not guessed.
- [ ] Detection runs on the reference clip at ≥ 90 % detection rate.
- [ ] Timestamp monotonicity has an explicit test.
- [ ] `landmarks.py` imports no `tkinter`, prints nothing, formats no sentence.
- [ ] `docs/02_landmarks.md` answers all five required points, in both languages.
- [ ] `plans/README.md` row 02 updated.

## On completion

```
git add -A && git commit -m "PLAN-02: MediaPipe landmark detection and frame overlay

Wraps FaceLandmarker behind FaceResult, with monotonic video timestamps,
largest-face selection and anatomical eye labelling. Detection runs on the
unmirrored frame; mirroring is applied only for display.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```
