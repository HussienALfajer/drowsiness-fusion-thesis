# PLAN-06 — Graphical user interface

> **Aufgabe 6** — Benutzeroberfläche erstellen.
> Prerequisite: PLAN-05 complete and committed.
> Read `plans/00-CONTEXT.md`, then `CLAUDE.md`, then this file.

## Objective

A Tkinter application that never freezes, never blocks on the camera, and
shows every measurement the pipeline produces. This is the largest plan, and
the one where the two known killers are threading and the 3.5 s MSMF open
latency. Both are solved by design below — follow it rather than improvising.

## Scope

### Deliver

| File | Purpose |
|---|---|
| `src/blinkdetect/worker.py` | `CaptureWorker` — capture + process off the main thread |
| `src/blinkdetect/ui/presenter.py` | pure formatting: `Metrics` → display strings |
| `src/blinkdetect/ui/widgets.py` | `ValuePanel`, `EarGraph`, `StatusBar` |
| `src/blinkdetect/ui/app.py` | `BlinkApp` — the Tk window |
| `scripts/step6_gui.py` | launches the app (also the project's main entry point) |
| `tests/test_worker.py`, `tests/test_presenter.py` | |
| `docs/06_benutzeroberflaeche.md` | bilingual documentation |

### Do NOT do in this plan

- No CSV — PLAN-07 adds the export button. Leave a disabled placeholder button
  labelled from i18n so the layout does not shift later.
- Do not put any computation in `ui/`. If you find yourself writing a
  calculation there, it belongs in `pipeline.py`.
- Do not use `customtkinter` or any other new dependency.
- Do not call `pytest` on Tk widget rendering — see the testing strategy below.

---

## Specification

### `worker.py`

```python
@dataclass(frozen=True)
class WorkerUpdate:
    frame: np.ndarray | None       # BGR, already overlaid and mirrored
    metrics: Metrics | None
    error_key: str | None
    error_params: dict[str, object]
    opening: bool                  # camera still being opened


class CaptureWorker:
    def __init__(self, settings: Settings, source_spec: str | int = 0) -> None: ...
    def start(self) -> None: ...
    def stop(self, timeout: float = 3.0) -> None: ...   # joins the thread
    def latest(self) -> WorkerUpdate | None: ...        # non-blocking
    @property
    def running(self) -> bool: ...
    # forwarded to the pipeline, thread-safe via a lock
    def start_calibration(self) -> None: ...
    def reset_measurement(self) -> None: ...
    def set_perclos_window(self, seconds: float) -> None: ...
    def set_mirror(self, mirror: bool) -> None: ...
```

Rules:

1. **The camera is opened inside the thread**, not in `start()`. `start()`
   returns immediately and the first `WorkerUpdate` carries `opening=True`.
   This is what stops the window from looking dead for 3.5 s under MSMF.
2. **`queue.Queue(maxsize=1)`.** On a full queue, discard the old item and put
   the new one. Dropping a stale frame is always better than accumulating lag.
3. `latest()` drains the queue and returns the newest item, or `None`.
4. Any `LocalizedError` in the thread is converted into a `WorkerUpdate` with
   `error_key` set; the thread then terminates cleanly. **Exceptions must never
   escape the thread** — a dead thread with a silent traceback is the worst
   possible failure mode here.
5. `stop()` sets an event, joins with a timeout, releases the source and closes
   the pipeline. It is idempotent and safe to call when not running.
6. Control methods take a `threading.Lock` because they mutate pipeline state
   the worker thread is reading.

### `ui/presenter.py`

The whole point of this module: **all display logic is pure and testable
without Tk.**

```python
@dataclass(frozen=True)
class DisplayValues:
    ear_left: str
    ear_right: str
    ear_mean: str
    openness: str
    eye_state: str
    blink_count: str
    last_duration: str
    blinks_per_minute: str
    long_closures: str
    perclos: str
    perclos_window: str
    valid_frames: str
    fps: str
    resolution: str
    face_status: str
    status_message: str
    status_level: Literal["ok", "warning", "error"]


def format_metrics(metrics: Metrics | None, t: Translator,
                   resolution: tuple[int, int] | None = None) -> DisplayValues: ...
```

Formatting rules, each of which gets a test:

- Numbers use one decimal for EAR and PERCLOS, zero for counts and ms.
- `None` renders as `—` (em dash), never `0.0` and never `None`.
- `blinks_per_minute` when extrapolated uses `blink.per_minute_estimated`.
- PERCLOS with `reliable=False` renders `—` and sets `status_level="warning"`.
- `status_level` derives from `status_key`: `model.missing`/`camera.*` → error,
  `face.not_detected`/`pose.invalid`/`perclos.unreliable` → warning, else ok.
- `format_metrics(None, t)` returns a complete all-`—` object — the state
  before the first frame arrives must be renderable.

### `ui/widgets.py`

- **`ValuePanel`** — a `ttk.LabelFrame` of label/value rows built from a list
  of `(i18n_key, attribute_name)` pairs, so adding a value is one line.
  Value labels use a monospace font so digits do not jitter.
- **`EarGraph`** — a `tk.Canvas` strip showing the last
  `UiSettings.graph_seconds` (10 s) of EAR, with horizontal lines for `t_open`
  and `t_close` and a shaded hysteresis band between them. Redraw by deleting
  and re-creating items; keep a `deque` of `(timestamp, ear)`.
  This widget is the single most persuasive thing in the demo — the supervisor
  watches a blink cross the threshold in real time. Give it real care.
- **`StatusBar`** — one line, colour-coded by `status_level`
  (ok neutral, warning amber, error red).

### `ui/app.py`

Layout: video on the left, a right column with the value panel, the EAR graph
below the video, controls along the top, status bar at the bottom.

Controls, all labelled from i18n:

| Control | Behaviour |
|---|---|
| Start / Stopp | one toggle button; label follows state |
| Kalibrieren | starts calibration; disabled while it runs |
| Zurücksetzen | resets counters and PERCLOS, **keeps calibration** |
| PERCLOS-Fenster | 30 s / 60 s radio buttons |
| Spiegeln | mirror checkbox, default on |
| Sprache | `ttk.Combobox` DE / EN |
| CSV-Export | present but **disabled** — enabled in PLAN-07 |

The update loop:

```python
def _tick(self) -> None:
    update = self.worker.latest()
    if update is not None:
        self._render(update)
    self.after(15, self._tick)     # ~66 Hz poll against a ~30 Hz producer
```

Mandatory details, each a known failure if missed:

1. **Only the main thread touches widgets.** No exceptions.
2. **Keep the `ImageTk.PhotoImage` as an attribute** (`self._photo = …`).
   A local variable gets garbage-collected and the video flickers or goes black.
3. While `update.opening` is true, show `camera.opening` in the status bar and
   keep the Start button disabled.
4. `error_key` present → show it via the translator at error level, flip the
   button back to "Start", and do not leave a stale frame on screen.
5. Language switching re-renders **every** label immediately, including the
   button texts and the value-panel captions. Keep the widget list so a switch
   is a loop, not a pile of assignments.
6. `protocol("WM_DELETE_WINDOW", …)` calls `worker.stop()` before
   `destroy()`. Closing the window must not leave a live camera or a live
   thread. Verify with `threading.enumerate()` in the shutdown path.
7. The window has a sensible minimum size and the video area keeps its aspect
   ratio when resized.

### `scripts/step6_gui.py`

Flags: `--source`, `--lang`. Calls `enable_utf8_output()`, builds `Settings`,
constructs `BlinkApp`, runs `mainloop()`. Wiring only.

### i18n keys to add

| Key | de | en |
|---|---|---|
| `ui.start` | `Start` | `Start` |
| `ui.stop` | `Stopp` | `Stop` |
| `ui.calibrate` | `Kalibrieren` | `Calibrate` |
| `ui.reset` | `Zurücksetzen` | `Reset` |
| `ui.export_csv` | `CSV-Export` | `Export CSV` |
| `ui.mirror` | `Spiegeln` | `Mirror` |
| `ui.window_30` | `30 s` | `30 s` |
| `ui.window_60` | `60 s` | `60 s` |
| `ui.measurements` | `Messwerte` | `Measurements` |
| `ui.session` | `Sitzung` | `Session` |
| `ui.ready` | `Bereit` | `Ready` |
| `ui.stopped` | `Gestoppt` | `Stopped` |
| `ui.running` | `Messung läuft` | `Measuring` |
| `hud.resolution` | *(exists)* | |

---

## Testing strategy

Tk widgets are not unit-tested — that is why `presenter.py` exists.

**`tests/test_presenter.py`** — pure, fast, no Tk import.
- Every field formats correctly for a fully populated `Metrics`.
- `None` values render `—` across the board.
- `format_metrics(None, t)` returns a complete object.
- Extrapolated BPM uses the estimated key.
- Unreliable PERCLOS renders `—` at warning level.
- `status_level` mapping for each category of `status_key`.
- The same `Metrics` in `de` and `en` differ in labels but agree in numbers.

**`tests/test_worker.py`** — headless, driven by a video file.
- `CaptureWorker` on `recordings/reference_normal.mp4` (skip if absent):
  `start()`, poll `latest()` until a `Metrics` arrives, `stop()`.
- After `stop()`, the worker thread is no longer in `threading.enumerate()`.
- A nonexistent source produces a `WorkerUpdate` with
  `error_key == "camera.file_missing"` and the thread ends cleanly — no
  exception escapes.
- `latest()` returns the newest item and never blocks; with the producer
  outpacing the consumer, queue depth stays at 1.
- `stop()` is idempotent and safe before `start()`.
- Control methods called concurrently with the running thread do not deadlock
  (drive them from a second thread for a second and assert progress continues).

**Smoke test, gated:** `tests/test_app_smoke.py`, skipped unless a display is
available (`tkinter.Tk()` inside `try/except`). It constructs `BlinkApp`,
calls `update_idletasks()` a few times without starting the worker, switches
the language, and destroys the window. This catches layout and attribute
errors that formatting tests cannot.

---

## Verification

```bash
.venv/Scripts/python.exe -m pytest
```

```bash
.venv/Scripts/python.exe -c "import blinkdetect.ui.presenter, blinkdetect.worker; print('ok')"
```

```bash
.venv/Scripts/python.exe -c "import ast,pathlib,sys; [sys.exit(f'tkinter in {p}') for p in pathlib.Path('src/blinkdetect').glob('*.py') if 'tkinter' in p.read_text(encoding='utf-8')]; print('core is tkinter-free')"
```

The last command enforces the architecture rule: nothing in
`src/blinkdetect/*.py` (outside `ui/`) may import Tkinter.

Then run the app against the recorded clip so it can be exercised without a
camera:

```bash
.venv/Scripts/python.exe scripts/step6_gui.py --source recordings/reference_normal.mp4
```

---

## Manual verification by the user

```bash
D:/blink-detection-prototype/.venv/Scripts/python.exe D:/blink-detection-prototype/scripts/step6_gui.py
```

Ask exactly:

1. Press Start. Does the status bar say "Kamera wird geöffnet …" and does the
   window stay responsive (can you still drag it) during those ~3.5 seconds?
2. Does the live image appear, and does the EAR graph scroll smoothly with both
   threshold lines visible?
3. Blink — does the trace visibly dip through the lower threshold, and does the
   counter increment at that moment?
4. Press Stopp, then Start again. Does it recover, or does anything hang?
5. Switch the language to EN. Do **all** labels change, including the buttons?
6. Press Zurücksetzen. Do the counters clear while calibration stays active?
7. Close the window with the X. Does the process fully exit, with no camera
   light still on and no leftover Python process?
8. Unplug or block the camera while running: does an error message appear
   rather than the window freezing?

---

## Documentation — `docs/06_benutzeroberflaeche.md`

Bilingual. Cover: the seven required functions from the Aufgabe and where each
lives in the layout; the threading model with a diagram; why the camera is
opened in the worker thread; why the queue has depth 1; the difference between
Zurücksetzen and Kalibrieren; and the language switch. Include a screenshot
placeholder the user fills in.

---

## Definition of Done

- [ ] All eight deliverable files exist.
- [ ] `pytest` green, count grown by at least 30.
- [ ] No module in `src/blinkdetect/` outside `ui/` imports `tkinter`,
      enforced by the verification command above.
- [ ] The worker survives a missing source without an escaping exception.
- [ ] `stop()` leaves no live thread.
- [ ] All seven Aufgabe-6 functions are present and reachable.
- [ ] The CSV button exists and is disabled.
- [ ] `docs/06_benutzeroberflaeche.md` complete in both languages.
- [ ] `plans/README.md` row 06 updated.

## On completion

```
git add -A && git commit -m "PLAN-06: Tkinter interface with background capture worker

Camera opens inside the worker thread behind an 'opening' state, so the 3.5 s
MSMF latency never blocks the UI. All display formatting lives in a pure
presenter module and is unit-tested without Tk.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```
