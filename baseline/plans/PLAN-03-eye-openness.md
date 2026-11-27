# PLAN-03 — Eye-openness value, head pose and calibration

> **Aufgabe 3** — Augenöffnungswert berechnen.
> Prerequisite: PLAN-02 complete and committed.
> Read `plans/00-CONTEXT.md`, then `CLAUDE.md`, then this file.

## Objective

Turn landmark geometry into one trustworthy number per eye, and establish the
thresholds that number will be judged against. This is where the project stops
being a landmark demo and becomes a measurement instrument — the Aufgabe asks
not just for the value but for an investigation of the threshold and of the
influence of camera distance and head movement.

## Scope

### Deliver

| File | Purpose |
|---|---|
| `src/blinkdetect/ear.py` | `eye_aspect_ratio`, `EyeOpenness`, `MedianFilter` |
| `src/blinkdetect/pose.py` | `HeadPose`, `estimate_pose`, validity gate |
| `src/blinkdetect/calibration.py` | `Calibrator`, `Thresholds` |
| `scripts/step3_ear.py` | standalone demo for Aufgabe 3 |
| `tools/ear_study.py` | offline study: EAR vs distance and head pose |
| `tests/test_ear.py`, `tests/test_pose.py`, `tests/test_calibration.py` | |
| `docs/03_augenoeffnung.md` | bilingual documentation |

### Do NOT do in this plan

- No blink counting, no state machine — PLAN-04 owns those.
- No PERCLOS, no `pipeline.py`, no GUI.
- Do not add a Kalman filter, a One-Euro filter or any smoothing beyond
  median-3 in the decision path. Longer filters eat short blinks.
- Do not hardcode an EAR threshold anywhere.

---

## Specification

### `ear.py`

```python
@dataclass(frozen=True)
class EyeOpenness:
    left: float          # anatomical left eye
    right: float
    @property
    def mean(self) -> float: ...
    @property
    def asymmetry(self) -> float: ...   # abs(left - right); a lighting diagnostic


def eye_aspect_ratio(points: np.ndarray, indices: Sequence[int]) -> float:
    """Classic six-point EAR (Soukupová & Čech 2016).

    EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2 · ‖p1−p4‖)
    Returns 0.0 when the denominator is ~0 rather than raising.
    """


def eye_aspect_ratio_robust(points: np.ndarray, eye: Literal["left", "right"]) -> float:
    """Three vertical pairs instead of two — ~1/3 less noise, same cost."""
```

Vertical pairs for the robust variant, width in the denominator as before:

| Eye | vertical pairs | width |
|---|---|---|
| right | (160,144), (158,153), (159,145) | (33,133) |
| left | (385,380), (387,373), (386,374) | (362,263) |

`EAR_robust = mean(3 vertical distances) / width`. Note this is **not** on the
same scale as the classic formula (no factor 2) — keep both, use the robust
one as the project default, and document the scale difference so nobody
compares them against a threshold meant for the other.

```python
class MedianFilter:
    """Kills single-frame landmark spikes without blurring a blink edge."""
    def __init__(self, window: int = 3) -> None: ...
    def push(self, value: float) -> float: ...   # returns the filtered value
    def reset(self) -> None: ...
```

Window comes from `Settings.signal.median_window`. Warm-up behaviour: with
fewer samples than the window, return the median of what exists — never `None`,
never a placeholder value.

### `pose.py`

```python
@dataclass(frozen=True)
class HeadPose:
    yaw: float      # degrees, + = turned to the person's left
    pitch: float    # degrees, + = looking up
    roll: float
    @property
    def valid(self) -> bool: ...   # |yaw| <= max_yaw, |pitch| <= max_pitch


def estimate_pose(
    points: np.ndarray,
    image_size: tuple[int, int],
    settings: PoseSettings | None = None,
) -> HeadPose | None: ...
```

`cv2.solvePnP` with the standard six-point generic model:

| Landmark | index | model point (mm) |
|---|---|---|
| nose tip | 1 | (0, 0, 0) |
| chin | 152 | (0, −63.6, −12.5) |
| left eye outer corner | 263 | (−43.3, 32.7, −26.0) |
| right eye outer corner | 33 | (43.3, 32.7, −26.0) |
| left mouth corner | 291 | (−28.9, −28.9, −24.1) |
| right mouth corner | 61 | (28.9, −28.9, −24.1) |

Camera matrix approximated from the frame: `f = width`, centre at the image
centre, zero distortion. Use `cv2.SOLVEPNP_ITERATIVE`; return `None` if it
fails rather than raising.

**Verify the sign conventions empirically** on the reference clip before
writing them into the docstring — turning the head one way must produce a
consistent sign. Do not copy a sign convention from memory.

The gate exists because a downward gaze compresses EAR and produces a false
"closed". Frames with `pose.valid is False` are excluded from PERCLOS later
and shown with a warning.

### `calibration.py`

```python
@dataclass(frozen=True)
class Thresholds:
    ear_open: float
    ear_closed: float
    signal: SignalSettings

    @property
    def separation(self) -> float: ...            # ear_open - ear_closed
    @property
    def t_close(self) -> float: ...               # ear_closed + 0.35 * separation
    @property
    def t_open(self) -> float: ...                # ear_closed + 0.55 * separation
    @property
    def perclos_closed(self) -> float: ...        # ear_closed + 0.20 * separation (P80)
    def openness(self, ear: float) -> float: ...  # normalised 0..1, clipped

    @classmethod
    def from_samples(cls, samples: Sequence[float], signal: SignalSettings) -> "Thresholds": ...
    @classmethod
    def fallback(cls, signal: SignalSettings) -> "Thresholds": ...


class Calibrator:
    def __init__(self, signal: SignalSettings, clock=time.perf_counter) -> None: ...
    def start(self) -> None: ...
    def add(self, ear: float, timestamp: float | None = None) -> None: ...
    @property
    def progress(self) -> float: ...      # 0.0 .. 1.0
    @property
    def elapsed(self) -> float: ...
    @property
    def sample_count(self) -> int: ...
    def finish(self) -> Thresholds: ...   # raises CalibrationError when unusable
```

Rules:

- `ear_open` = 85th percentile of the samples, `ear_closed` = 5th percentile.
  Percentiles, not min/max — a single landmark glitch must not define the range.
- `separation < signal.min_separation` (0.08) →
  `CalibrationError("calibration.insufficient", separation=…)`. The message
  must tell the person to blink during calibration; that is the usual cause.
- Fewer than 30 samples → `CalibrationError("calibration.too_few", count=…)`.
- `Thresholds.fallback()` provides literature defaults for when calibration is
  skipped: `ear_open=0.30`, `ear_closed=0.10`. Mark such a session as
  uncalibrated so the UI and CSV can say so.
- `Calibrator` never sleeps and never touches a camera. The clock is injected,
  so the whole class is testable in microseconds.

Add `CalibrationError(LocalizedError)` to `errors.py`.

### `scripts/step3_ear.py`

Flags: `--source`, `--lang`, `--calibrate/--no-calibrate`, `--robust/--classic`.

Runs a calibration phase first (countdown on screen), then displays what the
Aufgabe requires: EAR left, EAR right, the common mean, and the state
`offen` / `geschlossen` — plus the active thresholds, normalised openness, head
pose, and a live EAR strip so the threshold crossing is visible.

Key `c` restarts calibration, `q`/`ESC` quits.

### `tools/ear_study.py`

English output. The evidence behind the "investigate the threshold and the
influence of distance and head movement" requirement.

```
.venv/Scripts/python.exe tools/ear_study.py recordings/*.mp4 --out data/ear_study.csv
```

For each clip: per-frame EAR (classic and robust), openness, yaw/pitch, and a
summary — mean/std of EAR during open phases, the 5th/85th percentiles, the
Otsu threshold over the EAR histogram, and the correlation between pitch and
EAR. This is what makes the documentation quantitative instead of anecdotal.

### i18n keys to add

| Key | de | en |
|---|---|---|
| `eye.open` | `offen` | `open` |
| `eye.closed` | `geschlossen` | `closed` |
| `hud.ear_left` | `EAR links` | `EAR left` |
| `hud.ear_right` | `EAR rechts` | `EAR right` |
| `hud.ear_mean` | `EAR Mittelwert` | `EAR mean` |
| `hud.openness` | `Öffnung` | `Openness` |
| `hud.threshold` | `Schwelle` | `Threshold` |
| `hud.pose` | `Kopfhaltung` | `Head pose` |
| `pose.invalid` | `Kopf zu stark gedreht – Messung unsicher` | `Head turned too far – measurement unreliable` |
| `calibration.running` | `Kalibrierung läuft … {percent}%` | `Calibrating … {percent}%` |
| `calibration.instruction` | `Bitte normal blinzeln und in die Kamera schauen` | `Please blink normally and look at the camera` |
| `calibration.done` | `Kalibrierung abgeschlossen: offen {open}, geschlossen {closed}` | `Calibration complete: open {open}, closed {closed}` |
| `calibration.insufficient` | `Kalibrierung unzureichend (Trennung {separation}) – bitte während der Kalibrierung blinzeln` | `Calibration insufficient (separation {separation}) – please blink during calibration` |
| `calibration.too_few` | `Zu wenige Messwerte für die Kalibrierung ({count})` | `Too few samples for calibration ({count})` |
| `calibration.skipped` | `Nicht kalibriert – Standardwerte aktiv` | `Not calibrated – default values active` |

---

## Tests

**`tests/test_ear.py`** — synthetic geometry with results known in advance.
- Build a 478×2 array where one eye is a rectangle of known width and height;
  assert `eye_aspect_ratio` returns exactly the analytic value.
- A fully closed eye (all vertical distances 0) → `0.0`.
- Degenerate width 0 → `0.0`, no `ZeroDivisionError`.
- **Scale invariance:** multiply every coordinate by 3 → EAR is unchanged
  within 1e-6. This is the formal proof of the "distance does not matter"
  claim in the documentation.
- Translation invariance: add an offset → unchanged.
- `eye_aspect_ratio_robust` uses three pairs and is likewise scale-invariant.
- `MedianFilter`: a single spike in an otherwise flat series is removed; a real
  step is preserved with at most one frame of delay; window 1 is a passthrough;
  warm-up returns sensible values; `reset()` clears.

**`tests/test_pose.py`**
- A frontal synthetic point set → all three angles near 0 (±5°).
- Rotate the model points about the vertical axis → yaw changes monotonically
  and with a consistent sign.
- `valid` flips exactly at the configured limits.
- Degenerate input (all points identical) → `None`, no exception.

**`tests/test_calibration.py`**
- Samples drawn from two clusters (open 0.30, closed 0.10) → `ear_open` and
  `ear_closed` land near the cluster centres; `t_close < t_open`; both lie
  strictly between them.
- 10 % outliers at 0.9 do not move `ear_open` much — the percentile guard.
- Constant samples → `CalibrationError("calibration.insufficient")`.
- 5 samples → `CalibrationError("calibration.too_few")`.
- `openness()` returns 0.0 at `ear_closed`, 1.0 at `ear_open`, and clips beyond.
- `perclos_closed` sits below `t_close` — the P80 definition is stricter than
  the blink threshold. Assert the ordering explicitly:
  `ear_closed < perclos_closed < t_close < t_open < ear_open`.
- Injected clock drives `progress` from 0 to 1 without any sleeping.

**Gated integration test** on `recordings/reference_normal.mp4`: EAR stays
within plausible bounds (0.05–0.45), the standard deviation during open phases
is below 0.03, and calibration on that clip succeeds.

---

## Verification

```bash
.venv/Scripts/python.exe -m pytest
```

```bash
.venv/Scripts/python.exe scripts/step3_ear.py --source recordings/reference_normal.mp4 --lang en
```

```bash
.venv/Scripts/python.exe tools/ear_study.py recordings/reference_normal.mp4 --out data/ear_study.csv
```

The study output must show a clear bimodal EAR distribution. If it does not,
stop and report — every later plan rests on that separation existing.

---

## Manual verification by the user

```bash
D:/blink-detection-prototype/.venv/Scripts/python.exe D:/blink-detection-prototype/scripts/step3_ear.py
```

Ask exactly:

1. During calibration, does the countdown appear with the instruction to blink?
   What open/closed values does it report at the end?
2. With eyes open, what does the mean EAR read? Closed?
   (A separation below 0.08 means calibration failed — ask them to redo it.)
3. **Move closer to the camera, then further away.** Does the EAR value stay
   roughly constant? It must — it is a ratio. A value that tracks distance
   means the wrong landmarks are being used.
4. **Look down at your keyboard without closing your eyes.** Does the pose
   warning appear, or does it falsely report "geschlossen"?
5. Does the state flip cleanly at the threshold, or does it flicker?
6. If they wear glasses: does the value get noticeably noisier?

Record their answers — they become the documentation's threshold study.

---

## Documentation — `docs/03_augenoeffnung.md`

Bilingual. Must contain, because the Aufgabe asks for it:

- The formula, with the point diagram and the index table.
- The four displayed values: EAR left, EAR right, mean, open/closed state.
- **The threshold investigation:** the measured distribution, the percentile
  method, the Otsu cross-check, and why hysteresis needs two thresholds rather
  than one. Include the numbers from `tools/ear_study.py`.
- **Influence of camera distance:** the scale-invariance argument plus the
  measured evidence from the user's near/far test.
- **Influence of head movement:** the pose gate, the limits, and the measured
  pitch/EAR correlation.
- Why filtering stops at median-3.

---

## Definition of Done

- [ ] All eight deliverable files exist.
- [ ] `pytest` green, count grown by at least 35.
- [ ] The threshold ordering assertion passes:
      `ear_closed < perclos_closed < t_close < t_open < ear_open`.
- [ ] Scale invariance is proven by a test, not merely asserted in prose.
- [ ] No numeric EAR threshold appears anywhere outside `config.py` /
      `Thresholds.fallback()`.
- [ ] `tools/ear_study.py` produces a CSV with a visibly bimodal distribution.
- [ ] `docs/03_augenoeffnung.md` covers threshold, distance and head movement
      with measured numbers, in both languages.
- [ ] `plans/README.md` row 03 updated, with the calibrated open/closed values
      for this user in the Notes column.

## On completion

```
git add -A && git commit -m "PLAN-03: EAR computation, head pose gate and calibration

Adds scale-invariant eye-openness values (classic and 3-pair robust), median-3
spike filtering, solvePnP head-pose validity gating, and percentile-based
per-user calibration deriving hysteresis and PERCLOS thresholds.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```
