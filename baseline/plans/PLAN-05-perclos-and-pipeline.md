# PLAN-05 — PERCLOS and the unified pipeline

> **Aufgabe 5** — Vereinfachten PERCLOS-Wert berechnen.
> Prerequisite: PLAN-04 complete and committed.
> Read `plans/00-CONTEXT.md`, then `CLAUDE.md`, then this file.

## Objective

Two things. First, PERCLOS done properly: time-weighted, with an explicit
definition of "closed" that differs from the blink threshold, and with honest
handling of frames where no face was found. Second — and just as important —
`pipeline.py`, which fuses every stage built so far into a single immutable
`Metrics` object. From this plan onward the GUI and the CSV writer consume that
one object and nothing else, which is what keeps them from drifting apart.

## Scope

### Deliver

| File | Purpose |
|---|---|
| `src/blinkdetect/perclos.py` | `PerclosResult`, `PerclosCalculator` |
| `src/blinkdetect/pipeline.py` | `Metrics`, `BlinkPipeline` |
| `scripts/step5_perclos.py` | standalone demo for Aufgabe 5 |
| `tests/test_perclos.py`, `tests/test_pipeline.py` | |
| `docs/05_perclos.md` | bilingual documentation |

### Do NOT do in this plan

- No GUI, no threading, no Tkinter — PLAN-06.
- No CSV writing — PLAN-07. `Metrics` must nevertheless carry every field the
  CSV will need, so PLAN-07 changes no other file.
- Do not reuse the blink threshold for PERCLOS. They are different definitions
  on purpose.

---

## Specification

### `perclos.py`

```python
@dataclass(frozen=True)
class PerclosResult:
    percent: float | None      # None when not reliable enough to report
    window_s: float
    valid_frames: int
    total_frames: int
    closed_seconds: float
    valid_seconds: float
    reliable: bool
    @property
    def validity(self) -> float: ...   # valid_frames / total_frames, 0.0 if empty


class PerclosCalculator:
    def __init__(self, settings: PerclosSettings | None = None) -> None: ...
    def update(self, timestamp: float, closed: bool | None) -> None: ...
    def result(self, now: float) -> PerclosResult: ...
    def reset(self) -> None: ...
    @property
    def window_s(self) -> float: ...
    def set_window(self, seconds: float) -> None: ...   # 30 or 60, UI-selectable
```

`closed=None` means **invalid frame** — no face, or head pose out of range.

Implementation rules:

1. **Time-weighted, not frame-counted.** Keep `(timestamp, closed)` samples in
   a `deque`; the weight of a sample is the interval to the next one. FPS
   fluctuates, so counting frames over-weights fast stretches.
   `PERCLOS = closed_seconds / valid_seconds × 100`.
2. **Invalid frames leave the denominator entirely.** They are counted in
   `total_frames` but contribute to neither `closed_seconds` nor
   `valid_seconds`. Never substitute a guess.
3. **Window pruning** drops samples older than `now − window_s` on every call.
4. **Reliability gate.** `validity < settings.min_validity` (0.5) →
   `reliable=False` and `percent=None`. A number computed from a mostly blind
   window is worse than no number; the UI shows "—" and a warning.
5. Fewer than two samples → `percent=None`, `reliable=False`.

### `pipeline.py`

```python
@dataclass(frozen=True)
class Metrics:
    # timing
    timestamp: float
    frame_index: int
    fps: float
    # detection
    face_detected: bool
    face_count: int
    pose: HeadPose | None
    pose_valid: bool
    frame_valid: bool             # face_detected (possibly bridged) and pose_valid
    bridged: bool                 # this frame reused the last known state
    # openness
    ear_left: float | None
    ear_right: float | None
    ear_mean: float | None
    openness: float | None        # normalised 0..1
    # blink
    eye_state: EyeState
    is_closed: bool
    blink_count: int
    long_closure_count: int
    last_blink_duration_ms: float | None
    blinks_per_minute: float
    blinks_per_minute_extrapolated: bool
    blink_event: BlinkEvent | None    # non-None only on the frame it completes
    # perclos
    perclos: PerclosResult
    # session
    calibrated: bool
    calibrating: bool
    calibration_progress: float
    status_key: str | None        # i18n key for the most important warning
    status_params: dict[str, object]


class BlinkPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        detector: FaceLandmarkDetector | None = None,
        thresholds: Thresholds | None = None,
    ) -> None: ...

    def process(self, frame: Frame) -> Metrics: ...
    def start_calibration(self) -> None: ...
    def reset_measurement(self) -> None: ...   # counters + PERCLOS, keeps thresholds
    def set_perclos_window(self, seconds: float) -> None: ...
    def close(self) -> None: ...
    @property
    def thresholds(self) -> Thresholds: ...
    @property
    def last_result(self) -> FaceResult | None: ...   # for the overlay to draw
```

`process()` per frame, in this order:

1. `detector.detect(frame)` → `FaceResult`.
2. **Gap bridging.** If no face and the last successful frame is less than
   `BlinkSettings.gap_bridge_ms` (300 ms) ago, reuse the last EAR and mark
   `bridged=True`, still `frame_valid=True`. Beyond that window the frame is
   invalid. Rationale: a 100 ms detector dropout is a detector artefact, not a
   physiological event, and letting it break a blink in half would inflate the
   count.
3. Face present → EAR per eye (robust variant), median-filtered, plus pose.
4. Calibrating → feed the sample to the `Calibrator`, do not run blink
   detection, and report progress. Finishing raises `CalibrationError` on
   failure, which becomes `status_key` rather than an exception escaping
   `process()`.
5. Calibrated → `BlinkDetector.update(ear_mean, timestamp)`.
6. `closed_for_perclos = openness <= signal.perclos_closed_factor` (P80) when
   the frame is valid, otherwise `None`. Note this is computed from openness,
   **not** from `BlinkDetector.is_closed`.
7. Assemble `Metrics`.

`status_key` priority, highest first — the UI shows one line, so the ordering
is part of the specification: `model.missing` → `face.not_detected` →
`pose.invalid` → `perclos.unreliable` → `calibration.skipped` →
`face.multiple` → `None`.

**`process()` must never raise for an ordinary condition.** No face, no
calibration, a failed pose estimate and an unreliable window are all normal
states expressed in the returned `Metrics`.

### `scripts/step5_perclos.py`

Flags: `--source`, `--lang`, `--window 30|60`, `--calibrate/--no-calibrate`.

Displays what the Aufgabe requires: PERCLOS in percent, the window under
consideration, the number of valid frames, and a warning when no face is
detected — plus everything from step 4, since the pipeline now provides it all.

Key `w` toggles the window between 30 s and 60 s, `r` resets, `c` recalibrates.

### i18n keys to add

| Key | de | en |
|---|---|---|
| `perclos.label` | `PERCLOS` | `PERCLOS` |
| `perclos.window` | `Zeitfenster` | `Time window` |
| `perclos.valid_frames` | `Gültige Bilder` | `Valid frames` |
| `perclos.unavailable` | `—` | `—` |
| `perclos.unreliable` | `PERCLOS unsicher – nur {validity}% gültige Bilder` | `PERCLOS unreliable – only {validity}% valid frames` |
| `perclos.no_face_warning` | `Kein Gesicht erkannt – Bilder werden nicht gewertet` | `No face detected – frames are not counted` |
| `pipeline.bridged` | `Kurzer Erkennungsausfall überbrückt` | `Short detection dropout bridged` |

---

## Tests

**`tests/test_perclos.py`** — injected timestamps throughout, no clock calls.

- All-open 60 s → `0.0 %`.
- All-closed 60 s → `100.0 %`.
- 12 s closed out of 60 s → `20.0 %` (±0.5).
- **Time weighting:** the same closed/open pattern sampled irregularly (some
  frames 10 ms apart, some 100 ms) gives the same percentage as a uniform
  sampling of the same physical timeline. Then assert a naive frame-count
  computation over that data gives a *different* answer — this proves the
  weighting is doing real work.
- Invalid frames are excluded: 30 s valid all-closed plus 30 s of `None` →
  `100 %` with `valid_seconds ≈ 30`, not `50 %`.
- `validity` below `min_validity` → `percent is None`, `reliable is False`.
- Window pruning: samples older than the window stop influencing the result.
- `set_window(30)` immediately narrows the window.
- Empty and single-sample states return `None` without raising.
- `reset()` clears everything.

**`tests/test_pipeline.py`** — with a fake detector, no MediaPipe, no camera.

- A scripted sequence of `FaceResult`s produces a `Metrics` per frame with
  consistent fields.
- No face for 200 ms → frames are bridged, `frame_valid is True`,
  `bridged is True`, and a blink spanning the gap is still counted once.
- No face for 1000 ms → frames become invalid, PERCLOS `valid_frames` stops
  growing, `status_key == "face.not_detected"`.
- `status_key` priority: construct a frame that satisfies two conditions at
  once and assert the higher-priority key wins.
- Uncalibrated → `calibrated is False`, fallback thresholds in use,
  `status_key == "calibration.skipped"`.
- Calibration flow: `start_calibration()` → `calibrating is True`, progress
  rises, blink counting is suspended, then thresholds are updated.
- `reset_measurement()` zeroes counters and PERCLOS but keeps thresholds.
- **`process()` never raises**: feed a malformed `FaceResult`, a `None` pose
  and a zero-size frame, and assert a `Metrics` still comes back.
- `Metrics` is frozen and carries every field PLAN-07 will write to CSV.

**Gated integration test** on `recordings/reference_normal.mp4`: PERCLOS over
the whole clip lands in a plausible 2–15 % for normal blinking, and validity is
above 90 %.

---

## Verification

```bash
.venv/Scripts/python.exe -m pytest
```

```bash
.venv/Scripts/python.exe scripts/step5_perclos.py --source recordings/reference_normal.mp4 --window 30 --lang en
```

```bash
.venv/Scripts/python.exe scripts/step5_perclos.py --source recordings/reference_normal.mp4 --window 60 --lang de
```

Report the PERCLOS value for both windows. Normal blinking gives a low single-
digit to low double-digit percentage; anything near 50 % means the P80
threshold or the openness normalisation is wrong.

---

## Manual verification by the user

```bash
D:/blink-detection-prototype/.venv/Scripts/python.exe D:/blink-detection-prototype/scripts/step5_perclos.py
```

Ask exactly:

1. After a minute of normal blinking, what PERCLOS value is shown, and how many
   valid frames?
2. **Close your eyes for ten seconds**, then open them. Does PERCLOS climb and
   then decay as the closure leaves the window?
3. **Cover the camera with your hand for five seconds.** Does the "no face"
   warning appear, does the valid-frame count stop rising, and does PERCLOS
   hold rather than collapse to zero?
4. Press `w` — does the window switch between 30 s and 60 s, and does the
   displayed value change accordingly?
5. Turn your head far to the side: does the pose warning appear and do those
   frames stop counting?

---

## Documentation — `docs/05_perclos.md`

Bilingual. The Aufgabe demands three specific explanations — make them the
section headings:

- **Wie geschlossene Augen definiert werden** — the P80 definition, the
  normalised openness formula, and explicitly why this threshold differs from
  the blink threshold, with the ordering
  `ear_closed < perclos_closed < t_close < t_open < ear_open`.
- **Wie Bilder ohne erkanntes Gesicht behandelt werden** — the table of frame
  categories, why invalid frames leave the denominator, and the reliability
  gate with its 50 % limit.
- **Wie kurze Erkennungsfehler ausgeglichen werden** — the 300 ms gap bridge,
  why that length, and why longer gaps must not be bridged.

Also document the time weighting with the test evidence, and the four values
displayed on screen.

---

## Definition of Done

- [ ] All five deliverable files exist.
- [ ] `pytest` green, count grown by at least 30.
- [ ] The time-weighting test proves a frame-count computation would differ.
- [ ] `process()` is proven not to raise on malformed input.
- [ ] `Metrics` carries every field the CSV in PLAN-07 needs, so PLAN-07 will
      touch no file outside `recorder.py` and the UI wiring.
- [ ] PERCLOS on the reference clip is plausible and reported in the Notes.
- [ ] `docs/05_perclos.md` answers all three required questions, both languages.
- [ ] `plans/README.md` row 05 updated.

## On completion

```
git add -A && git commit -m "PLAN-05: time-weighted PERCLOS and unified pipeline

PERCLOS uses its own P80 definition, weights samples by elapsed time, excludes
invalid frames from the denominator and refuses to report a number below 50%
validity. BlinkPipeline fuses every stage into one immutable Metrics per frame.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```
