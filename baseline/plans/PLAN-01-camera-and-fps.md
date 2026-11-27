# PLAN-01 — Camera source, frame rate and configuration

> **Aufgabe 1** — Webcam-Grundprogramm.
> Prerequisite: Plan 00 (baseline) complete — `pytest` reports 171 passed.
> Read `plans/00-CONTEXT.md`, then `CLAUDE.md`, then this file.

## Objective

A frame source that is reliable, honest about its frame rate, and fails with a
message a human can act on. Plus the two things every later plan depends on:
a **settings object** holding every threshold in one place, and a **video-file
source** so all later work can be tested without a webcam.

## Scope

### Deliver

| File | Purpose |
|---|---|
| `src/blinkdetect/config.py` | complete `Settings` tree, JSON load/save |
| `src/blinkdetect/fps.py` | `FpsMeter` — rolling, measured, never driver-reported |
| `src/blinkdetect/camera.py` | `Frame`, `CameraInfo`, `CameraSource`, `VideoFileSource`, `open_source`, `enumerate_cameras` |
| `src/blinkdetect/overlay.py` | Unicode-safe text drawing on frames |
| `scripts/step1_webcam.py` | standalone demo for Aufgabe 1 |
| `tools/record_clip.py` | records reference clips into `recordings/` |
| `tests/test_config.py`, `tests/test_fps.py`, `tests/test_camera.py`, `tests/test_overlay.py` | |
| `docs/01_kamera.md` | bilingual documentation |
| `config/settings.json` | written by `Settings().save()`, committed |

### Do NOT do in this plan

- No face or landmark detection, no MediaPipe at all.
- No threading — the worker thread belongs to PLAN-06.
- No GUI, no Tkinter.
- No EAR, no blink logic, no PERCLOS.
- Do not re-measure camera backends; the numbers are in `00-CONTEXT.md` §5.

---

## Specification

### `config.py`

Frozen dataclasses, `field(default_factory=…)` for the nested ones. Every
threshold in the project lives here, even those consumed by later plans — so
later plans read values instead of introducing constants.

```python
@dataclass(frozen=True)
class CameraSettings:
    index: int = 0
    width: int = 640
    height: int = 480
    backends: tuple[str, ...] = ("MSMF", "DSHOW")   # order = preference

@dataclass(frozen=True)
class SignalSettings:
    median_window: int = 3            # decision path; never raise this
    calibration_seconds: float = 10.0
    min_separation: float = 0.08
    t_close_factor: float = 0.35      # T_close = ear_closed + f * separation
    t_open_factor: float = 0.55
    perclos_closed_factor: float = 0.20   # P80

@dataclass(frozen=True)
class BlinkSettings:
    min_closed_ms: float = 70.0
    max_blink_ms: float = 500.0
    reopen_ms: float = 40.0
    gap_bridge_ms: float = 300.0

@dataclass(frozen=True)
class PerclosSettings:
    window_s: float = 60.0
    min_validity: float = 0.5

@dataclass(frozen=True)
class PoseSettings:
    max_yaw_deg: float = 25.0
    max_pitch_deg: float = 20.0

@dataclass(frozen=True)
class CsvSettings:
    dialect: str = "excel_de"   # "excel_de" | "standard"
    sample_every_n: int = 1

@dataclass(frozen=True)
class UiSettings:
    language: str = "de"
    graph_seconds: float = 10.0

@dataclass(frozen=True)
class Settings:
    camera: CameraSettings = ...
    signal: SignalSettings = ...
    blink: BlinkSettings = ...
    perclos: PerclosSettings = ...
    pose: PoseSettings = ...
    csv: CsvSettings = ...
    ui: UiSettings = ...

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings": ...
    def save(self, path: Path | None = None) -> None: ...
```

`DEFAULT_SETTINGS_PATH = <repo root>/config/settings.json`.

Loading rules, all of which need a test:

- File missing → return defaults, **do not create the file**.
- Unknown keys in the JSON → ignored silently (forward compatibility).
- Missing keys → filled from defaults (partial files are valid).
- Malformed JSON → raise `ConfigError(LocalizedError)` with key
  `config.invalid`, carrying `path` and `error`.
- `backends` round-trips as a list in JSON but stays a `tuple` in the dataclass.

### `fps.py`

```python
class FpsMeter:
    def __init__(self, window: int = 30) -> None: ...
    def tick(self, now: float | None = None) -> None: ...   # default perf_counter()
    @property
    def fps(self) -> float: ...              # 0.0 with fewer than 2 samples
    @property
    def frame_interval_ms(self) -> float: ...  # 0.0 with fewer than 2 samples
    def reset(self) -> None: ...
```

`deque(maxlen=window)` of timestamps; `fps = (len - 1) / (last - first)`.
Injecting `now` is what makes this deterministically testable — do not call
`perf_counter()` anywhere else in the class.

### `camera.py`

```python
BACKENDS: dict[str, int] = {"MSMF": cv2.CAP_MSMF, "DSHOW": cv2.CAP_DSHOW}

@dataclass(frozen=True)
class Frame:
    image: np.ndarray     # BGR, uint8, H×W×3 — the ORIGINAL, never mirrored
    timestamp: float      # perf_counter() seconds, taken right after read()
    index: int            # 0-based counter

@dataclass(frozen=True)
class CameraInfo:
    index: int
    width: int
    height: int
    backend: str

class FrameSource(Protocol):
    name: str
    width: int
    height: int
    def read(self) -> Frame | None: ...   # None = stream ended
    def release(self) -> None: ...
```

Both concrete sources are context managers (`__enter__`/`__exit__` → release).

`CameraSource.open(settings: CameraSettings | None = None) -> CameraSource`

- Tries `settings.backends` **in order**. MSMF first — see `00-CONTEXT.md` §5.
- After a backend opens, applies width/height, then **reads one frame to prove
  the device really works**; a device that opens but yields nothing counts as
  a failure and moves to the next backend.
- Records `backend_used: str` and `fallback_used: bool`.
- All backends failed → `CameraError("camera.open_failed", index=…)`.
- Opened but no frame at all → `CameraError("camera.no_frame", index=…)`.
- Never prints. It raises; the caller translates.

`VideoFileSource.open(path, loop: bool = False) -> VideoFileSource`

- Missing path → `CameraError("camera.file_missing", path=…)`.
- `cv2.VideoCapture` cannot open it → `CameraError("camera.file_unreadable", path=…)`.
- `read()` returns `None` at the end, or wraps to frame 0 when `loop=True`.
- Timestamps come from `perf_counter()` as well, so downstream code cannot tell
  a file from a camera.

`enumerate_cameras(max_index: int = 4, backends: tuple[str, ...] = ("MSMF",)) -> list[CameraInfo]`
— opens, reads one frame, releases; returns only devices that produced a frame.

`open_source(spec: str | int, settings: CameraSettings | None = None) -> FrameSource`
— an all-digit `spec` means a camera index, anything else is a file path. This
is what gives every entry point `--source` for free.

### `overlay.py`

OpenCV's `putText` uses Hershey fonts, which are **ASCII-only** — "Auflösung"
would render as garbage. Draw text with Pillow instead (already a dependency),
so the overlay is Unicode-safe for every later plan.

```python
def draw_text_block(
    image: np.ndarray,            # BGR, modified in place is NOT allowed
    lines: Sequence[str],
    origin: tuple[int, int] = (12, 12),
    size: int = 16,
    color: tuple[int, int, int] = (255, 255, 255),   # BGR
    background: tuple[int, int, int] | None = (0, 0, 0),
    background_alpha: float = 0.55,
) -> np.ndarray: ...              # returns a new BGR array
```

Font resolution order, cached module-level via `functools.lru_cache`:
`DejaVuSans.ttf` (Pillow bundles it) → `C:/Windows/Fonts/segoeui.ttf` →
`C:/Windows/Fonts/arial.ttf` → `ImageFont.load_default()`. Never raise because
of a missing font.

A translucent rounded background behind the block keeps the text readable on
any scene. Convert BGR→RGB, draw, convert back.

### `scripts/step1_webcam.py`

Flags: `--source <index|path>` (default `0`), `--lang de|en`, `--list`.

1. `enable_utf8_output()` first.
2. `--list` prints the enumerated cameras and exits 0.
3. Opens the source, loops, draws a HUD block with: resolution, measured FPS
   (1 decimal), source name, backend, and the quit hint.
4. `q` or `ESC` quits. `cv2.waitKey(1)`.
5. `LocalizedError` → print `exc.localize(t)` to stderr, exit code 1.
6. On a video file, end of stream exits cleanly with `camera.source_ended`.

Wiring only. No computation beyond calling `FpsMeter`.

### `tools/record_clip.py`

English output, developer tool. Records reference clips that every later plan
tests against.

```
.venv/Scripts/python.exe tools/record_clip.py <name> [--seconds 45] [--index 0]
```

- Warms up 30 frames, then measures the real FPS over ~2 s.
- Opens `cv2.VideoWriter(..., fourcc="mp4v", fps=<measured>, ...)` so playback
  timing matches reality — this matters, later tests reason about durations.
- Writes to `recordings/<name>.mp4`, prints path, frame count, measured FPS.
- Prints a countdown so the person can get ready.

### i18n keys to add

| Key | de | en |
|---|---|---|
| `config.invalid` | `Konfigurationsdatei ist fehlerhaft: {path} ({error})` | `Configuration file is invalid: {path} ({error})` |
| `camera.list_header` | `Verfügbare Kameras:` | `Available cameras:` |
| `camera.list_entry` | `Index {index}: {width}x{height} ({backend})` | `Index {index}: {width}x{height} ({backend})` |
| `hud.resolution` | `Auflösung` | `Resolution` |
| `hud.fps` | `FPS` | `FPS` |
| `hud.source` | `Quelle` | `Source` |
| `hud.backend` | `Backend` | `Backend` |
| `hud.quit` | `q = Beenden` | `q = quit` |

Add `ConfigError` to `errors.py` alongside `CameraError`.

---

## Tests

Everything below runs without a camera.

**`tests/test_fps.py`** — injected timestamps only.
- 0 and 1 sample → `fps == 0.0`.
- 31 samples 1/30 s apart in a 30-wide window → `fps ≈ 30` (±0.5).
- Window truncation: older samples stop influencing the result.
- Irregular intervals average correctly.
- `reset()` returns to the empty state.

**`tests/test_config.py`**
- Defaults match the values written above (guards silent drift).
- `save()` then `load()` round-trips every field; `backends` is a tuple again.
- Missing file → defaults, and the file is **not** created.
- Partial JSON (only `camera.index`) → that value applied, everything else default.
- Unknown key → ignored, no exception.
- Malformed JSON → `ConfigError` with key `config.invalid`.

**`tests/test_camera.py`**
- A `tmp_path` fixture writes a real 20-frame MP4 with `cv2.VideoWriter`
  (moving gradient so frames differ).
- `VideoFileSource`: reads exactly 20 frames, `index` is 0..19, timestamps are
  strictly increasing, the 21st `read()` returns `None`.
- `loop=True` wraps back to index 0 and keeps counting.
- Missing path → `CameraError("camera.file_missing")`.
- A non-video file (write `b"not a video"`) → `CameraError("camera.file_unreadable")`.
- `CameraSource` with `cv2.VideoCapture` monkeypatched by a fake:
  - MSMF fails, DSHOW succeeds → `backend_used == "DSHOW"`, `fallback_used is True`.
  - all backends fail → `CameraError("camera.open_failed")`.
  - opens but `read()` returns `(False, None)` → `CameraError("camera.no_frame")`.
- `open_source("0")` builds a camera, `open_source("clip.mp4")` a file source.
- Context-manager exit calls `release()`.

**`tests/test_overlay.py`**
- `draw_text_block` returns a new array of the same shape and dtype and does
  **not** modify the input.
- Drawing `"Auflösung: 640x480"` changes pixels and raises nothing — this is
  the umlaut regression guard.
- An empty `lines` sequence returns an unchanged copy.
- Font loading falls back without raising when the preferred font is absent
  (monkeypatch `ImageFont.truetype` to raise).

---

## Verification

All of these must pass, in this order:

```bash
.venv/Scripts/python.exe -m pytest
```

```bash
.venv/Scripts/python.exe -c "from blinkdetect.config import Settings; s=Settings(); s.save(); print(s.camera, s.blink)"
```

```bash
.venv/Scripts/python.exe scripts/step1_webcam.py --source does-not-exist.mp4 --lang en
```

The last one must print a readable English error and exit `1` — not a traceback.
Repeat with `--lang de` and confirm the umlauts render correctly in the console.

---

## Manual verification by the user

Claude cannot see the webcam. Ask the user to run:

```bash
D:/blink-detection-prototype/.venv/Scripts/python.exe D:/blink-detection-prototype/scripts/step1_webcam.py
```

Then ask exactly these questions:

1. Does a window open showing the live image, and does the HUD show resolution,
   FPS, source and backend?
2. What FPS does it show? (Expected ≈ 29–30 via MSMF. Below 25 means MSMF did
   not engage — check `backend` in the HUD.)
3. Do `q` and `ESC` both close it cleanly, with no hanging process?
4. Do the German labels render correctly, "Auflösung" with the umlaut intact?

Then ask them to record the reference clip that PLAN-02 onward needs:

```bash
D:/blink-detection-prototype/.venv/Scripts/python.exe D:/blink-detection-prototype/tools/record_clip.py reference_normal --seconds 45
```

They should sit at normal distance in normal light and blink naturally.

---

## Documentation — `docs/01_kamera.md`

Bilingual: German section, `---`, English section. Cover:

- Which library and backend, and **why MSMF despite the slower open** — cite
  the measured numbers from `docs/00_umgebung.md`.
- How resolution and FPS are obtained, and why the driver-reported FPS is
  ignored.
- Behaviour when no camera is present, when the index is wrong, and when the
  device is busy (Teams/Zoom).
- The offline `--source` mode and why it exists (reproducible tests).
- Why the overlay renders text through Pillow rather than `cv2.putText`.

---

## Definition of Done

- [ ] All nine files listed under "Deliver" exist.
- [ ] `pytest` passes; the count has grown by at least 30 over the 171 baseline.
- [ ] `scripts/step1_webcam.py --list` prints the camera table in both languages.
- [ ] A bad `--source` produces a translated one-line error and exit code 1.
- [ ] No module under `src/blinkdetect/` imports `tkinter`.
- [ ] No hardcoded German or English sentence outside `i18n.py`
      (`grep -rn "Kamera\|Auflösung" src scripts | grep -v i18n.py` is empty).
- [ ] `config/settings.json` exists and matches the dataclass defaults.
- [ ] `docs/01_kamera.md` has both language sections.
- [ ] `plans/README.md` row 01 updated with status, test count and date.

## On completion

```
git add -A && git commit -m "PLAN-01: camera source, FPS meter, settings and overlay

Adds config.Settings (all project thresholds in one place), FpsMeter with
injectable clock, CameraSource with MSMF->DSHOW fallback, VideoFileSource for
camera-free testing, and Unicode-safe overlay text via Pillow.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```
