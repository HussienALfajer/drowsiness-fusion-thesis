# CLAUDE.md — Blinzelerkennung Prototyp

Camera-based blink detection & PERCLOS prototype. German training deliverable
(14 "Aufgaben", standalone step demos 0–13). Read this before touching any file.

## Environment — non-negotiable

- Python **3.10.11**, venv at `.venv/`. Always run through
  `.venv/Scripts/python.exe` (Windows, Git Bash). Never call bare `python`.
- Package is installed editable (`pip install -e .`), so `import blinkdetect`
  works everywhere. Never add `sys.path` hacks.
- **MediaPipe is 0.10.35 — the legacy `mp.solutions.face_mesh` API does NOT
  exist any more.** Use only `mediapipe.tasks.python.vision.FaceLandmarker`
  with the model at `models/face_landmarker.task`.
- Runtime deps beyond `opencv-python`, `mediapipe`, `numpy<2`, `Pillow`,
  `pytest` and `pygrabber` (Windows-only camera names, approved by the owner
  on 2026-09-30; pulls in `comtypes`) require asking the user first. Config
  uses stdlib `json`, not YAML.
- The model is loaded as a **byte buffer** (`model_asset_buffer`), never by
  path: MediaPipe's own file opening fails on non-ASCII paths (measured).
  Do not switch back to `model_asset_path`.
- `numpy` is pinned `<2` — MediaPipe breaks on numpy 2.x. Do not unpin.

## Architecture rule (the one that matters)

`src/blinkdetect/` holds **all** logic and knows nothing about Tkinter and
nothing about live cameras. The UI is a thin consumer. Concretely:

- No module under `src/blinkdetect/` (except `ui/`) may import `tkinter`.
- Every stage must be drivable from a recorded video file, so it can be tested
  without a webcam. Every entry point supports `--source <path|index>`.
- `pipeline.py` returns one immutable `Metrics` dataclass per frame. The UI and
  the CSV recorder both consume that same object — no parallel state.

### Module map

| module | responsibility |
|---|---|
| `camera.py` | open/enumerate devices (**`cv2.CAP_MSMF` first, `CAP_DSHOW` as fallback** — see measured facts), `--source` video, DirectShow device names (`list_camera_names`, main thread only), front-camera default, clear German errors |
| `fps.py` | rolling FPS over last 30 frame intervals (driver-reported FPS is 0.0/wrong here — never trust it) |
| `landmarks.py` | FaceLandmarker wrapper → `FaceResult` (points, bbox, face count, blendshapes) |
| `ear.py` | eye index constants, EAR per eye, median-3 filter |
| `pose.py` | `cv2.solvePnP` → yaw/pitch/roll + validity gate |
| `calibration.py` | sample collection → `Thresholds`; `GuidedCalibrator` (eyes, closed mouth, open mouth) → `PersonalCalibration` |
| `blink.py` | 4-state FSM → `BlinkEvent`; long-closure warning during the closure |
| `thresholds.py` | `ThresholdSet`: automatic value + optional manual override per threshold; the single source every machine decides on |
| `head_posture.py` | posture classes relative to the neutral pose (signs measured on `headmove.mp4`) + `HeadDropDetector` (not pose-gated) |
| `yawn.py` | mouth aspect ratio + 3-state FSM → `YawnEvent` (not pose-gated) |
| `perclos.py` | time-weighted sliding window |
| `fatigue.py` | Metrics-only feature windows, available-weight index, level hysteresis and active long-closure override |
| `evaluation.py` | v1/v2 truth, point/interval matching, measured latency/FPS, threshold comparison and robustness tables/chart |
| `pipeline.py` | orchestrates the above → `Metrics` |
| `recorder.py` | streaming CSV writer + `_meta.json` sidecar |
| `overlay.py` | cv2 drawing only, zero computation |
| `worker.py` | capture+process thread → `queue.Queue(maxsize=1)` |
| `ui/app.py` | Tkinter; **only** the main thread touches widgets |
| `ui/camera_picker.py` | modal device picker; scans on a background thread, Start stays locked until the scan has released every device |
| `__main__.py` | `python -m blinkdetect` — the one module allowed to import `ui/`; `scripts/step6_gui.py` delegates to it |

## Measured facts about this machine (do not re-guess these)

Measured with `tools/camera_probe.py` on 2026-08-21. This section is the
record. Treat as ground truth; re-measure if hardware changes.

- Camera index 0, 640x480, YUY2. Driver-reported FPS is `0` (DSHOW) or a
  meaningless enum (MSMF) — always measure.
- **`CAP_MSMF` = 29.7 FPS, `CAP_DSHOW` = 19.9 FPS.** MJPG requests are ignored
  by this driver; lowering resolution to 320x240 does not help. So MSMF is the
  default and DSHOW the fallback.
- MSMF costs ~3.5 s to first frame vs ~1.0 s for DSHOW. The UI must show a
  "Kamera wird geöffnet …" state and must open the camera off the main thread.
- FaceLandmarker inference on a real face: median **10.7 ms**, p95 13.3 ms
  → ~93 FPS of headroom. **The camera is the bottleneck, never the model.**
  Do not optimise the model; do not downscale frames for speed.
- At 30 FPS one frame is 33 ms, so `MIN_CLOSED_MS=70` ≈ 2 frames. Blinks
  shorter than ~70 ms are physically undetectable here — state this as a
  known limitation (README, *Bekannte Grenzen*), do not try to tune around it.
- Face detection rate with a seated user: 100 % (119/119 frames).
- The console hands Python a legacy code page, so `ü` and `–` come out as
  U+FFFD. Every command-line entry point must call
  `blinkdetect.console.enable_utf8_output()` before printing. Never work
  around this by transliterating German text — a test forbids that.

## Signal-processing rules

These are the decisions the prototype lives or dies on. Do not "simplify" them.

1. **Milliseconds, never frame counts.** FPS varies 12–30 depending on light.
   A blink is 100–400 ms. All durations use `time.perf_counter()`.
   `MIN_CLOSED_MS=70`, `MAX_BLINK_MS=500`, `REOPEN_MS=40`, gap bridging 300 ms.
2. **Two thresholds, always (hysteresis).** `T_close` to enter CLOSED,
   `T_open` (higher) to leave it. Derived from calibration, never hardcoded:
   `T_close = EAR_closed + 0.35*sep`, `T_open = EAR_closed + 0.55*sep`.
3. **Median-3 only** in the decision path. Anything longer eats short blinks.
   Extra smoothing is allowed for display values only.
4. **Detect on the unmirrored frame.** Mirror for display only, transforming
   `x_display = W - x`. Mirroring before detection swaps the anatomical eye
   labels. Eye labels are anatomical (the person's left/right), not spatial.
5. **PERCLOS uses its own definition**, separate from the blink threshold:
   normalized openness `p = clip((ear-EAR_closed)/sep, 0, 1)`, closed if
   `p <= 0.20` (P80). Time-weighted: `Σ Δt(closed) / Σ Δt(valid)`.
6. **Invalid frames leave the denominator.** Face lost ≤300 ms → hold last
   state. >300 ms or pose out of range → invalid. Window validity <50% → show
   "—" plus a warning, never a number.
7. **Multiple faces:** track the largest bounding box, report the count.
8. **Calibration accepts shallow blink modes.** `MAX_CLOSED_OPEN_RATIO = 0.72`,
   measured: real blink modes reach 0.645 (glasses, side light), blink-free
   samples start at 0.79 (simulated) / 0.857 (real). Do not lower it back to
   0.5 — that put `glasses_on` on the literature fallback at recall 0.083.
9. **The blink thresholds follow the open eye; PERCLOS never does.**
   `calibration.BaselineTracker` re-derives `t_close`/`t_open` from the 85th
   percentile of the last `baseline_window_s` (30 s) of `OPEN` frames, with
   `ear_closed` fixed and both calibration guards re-applied. PERCLOS
   normalises against the calibration only — a baseline that follows a
   closing eye would hide the drowsiness PERCLOS measures. Only a real
   calibration is tracked, never the literature fallback.
10. **Yawns: milliseconds, counted once at the close, not pose-gated.**
   `MAR >= 0.32` for `min_open_ms=1200`, `close_confirm_ms=250`. The pose gate
   protects the eyes; a yawn tips the head back, so gating would halve it.
   PLAN-12 measures real yawns, speech and laughter without changing the
   defaults. Guided mouth phases can fail when the user moves at the wrong
   time; preserve and report that fallback, never tune to improve a score.
11. **Fatigue reads `Metrics` only.** It must not detect faces, recompute EAR
    or access UI state. Feature windows use media timestamps on files.
    Unavailable features leave the denominator; coverage and available-weight
    gates return UNKNOWN rather than presenting a partial score as complete.
    An active long-closure warning overrides the level to RED immediately,
    including during warm-up, and releases when that warning ends.

## Language policy — the project ships in German *and* English

Decided up front, so nothing has to be retrofitted.

- **Code** (identifiers, comments, docstrings): English. Everywhere, including
  `scripts/` and `tools/`. No exceptions.
- **Runtime text the user sees**: bilingual, switchable at runtime. German is
  the default (`DEFAULT_LANGUAGE = "de"`); the GUI has a DE/EN selector and
  `scripts/` accept `--lang de|en`.
- **`README.md` and `CHANGELOG.md`**: bilingual, German section first,
  English below it under `---`. Never two separate files — they drift apart.
- **There is no `docs/` folder.** It was removed from the repository on
  2026-09-30 by decision of the owner — do not recreate it. The evidence
  behind every number lives in the docstrings next to the constant it
  justifies, in `CHANGELOG.md`, and in the tools that reproduce it
  (`tools/run_matrix.py`, `scripts/step8_eval.py`).
- **`tools/`**: developer diagnostics, English-only output. They are not part
  of the deliverable and do not go through `i18n`.

### How to add user-facing text

1. Add a key to `MESSAGES` in `src/blinkdetect/i18n.py` with **both** `de` and
   `en`. Placeholders must be identical in both — `tests/test_i18n.py` fails
   otherwise, and also fails on a missing translation or a stray brace.
2. Core modules **never** format text. They raise `LocalizedError`
   (`errors.py`) carrying a key plus params, or return the key. Only the GUI
   and `scripts/` own a `Translator` and call it.
3. CSV column headers come from `i18n` too, so an export follows the selected
   language. The `*_meta.json` sidecar records which language was used.

Never hardcode a German or English sentence outside `i18n.py`.

## Other conventions

- Type hints on all public functions. `@dataclass(frozen=True)` for value
  objects. No mutable module-level state.
- CSV: `delimiter=";"`, `encoding="utf-8-sig"`, `newline=""`, decimal comma in
  Excel-DE mode. Metadata goes in a `*_meta.json` sidecar, never as CSV rows.
- Generated output (session CSVs, `testprotokoll.csv`) goes to `data/`, which
  is not versioned. `recordings/*.truth.json` **is** versioned: it is the
  ground truth every protocol number is computed from.

## Packaging (Windows build)

- `packaging/blinkdetect.spec` builds `dist/BlinkDetection/` with PyInstaller
  (`--onedir`, console on). PyInstaller is a build-time tool only, installed
  into the venv on demand — it is not a runtime dependency and is not in
  `requirements.txt`.
- `config.REPO_ROOT` is the **writable** root (next to the .exe when frozen:
  `config/settings.json`, `data/`); `config.RESOURCE_ROOT` is the **read-only**
  bundle root (`sys._MEIPASS` when frozen: `models/`). Never write under
  `RESOURCE_ROOT`, never load the model from `REPO_ROOT`.
- `packaging/diag_model_load.py` is a throwaway diagnostic for a frozen build
  that reports `model.missing`; it is not part of the deliverable.

## Testing

- `.venv/Scripts/python.exe -m pytest` must stay green.
- Every module in the map above ships with a test in `tests/`.
- Tests use **synthetic signals or recorded video** — never a live camera.
  A test that needs a webcam is a broken test.
- `blink.py` tests must cover: normal blink, 3 s closure counted once and not
  as a blink, threshold chatter, sub-70 ms flicker rejected.
- `tests/test_integration.py` holds the project-wide rules: no `tkinter`
  or `blinkdetect.ui` import outside `ui/` (except `__main__.py`), every
  `MESSAGES` key used or listed as dynamic/reserved, no German or English
  sentence in a string literal outside `i18n.py`, no unnamed float in the
  core, no setting named in frames. It parses with `ast` rather than
  grepping — add a rule there, not to a checklist.
- `scripts/run_all_steps.py` runs all fourteen demos against a recording and
  checks each one's output, not only its exit code. Run it after any
  change to shared code.

## Deliverable structure

The 14 Aufgaben have standalone runnable demos in `scripts/step0..13`.
The supervisor runs them individually —
keep them working after every change. They contain no logic, only wiring.

## Where the work is planned

Implementation runs through `plans/`. Each plan is executed in its own
conversation and is written to be completable in one session.

- `plans/README.md` — status tracker, execution protocol, progress log.
- `plans/00-CONTEXT.md` — shared brief: **read it first in every plan session.**
- `plans/PLAN-01…12-*.md` — staged implementation, measurement and hand-over.

If you were asked to "continue the project" without a named plan, open
`plans/README.md` and take the first row that is not ✅.

## Division of labour

Claude writes code and verifies it headless (pytest + `--source` on recorded
video). The user runs the live webcam and the GUI and reports back. Do not
claim live-camera behaviour was verified — it cannot be from here.
