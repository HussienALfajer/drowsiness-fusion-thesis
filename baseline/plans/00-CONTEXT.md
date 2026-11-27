# 00 — Shared context brief

> Documentation update (2026-10-02): `docs/` was removed by the owner on
> 2026-09-30; do not recreate it. Historical `docs/` references below describe
> the initial baseline, not current paths. Their current evidence is in
> `README.md`, `CHANGELOG.md`, module docstrings and reproducible tools.
> CLAUDE.md's bilingual README/CHANGELOG policy supersedes the old per-task
> documentation layout; the rest of this shared baseline remains unchanged.

**Read this file first in every plan conversation, then `CLAUDE.md`, then your plan.**
It exists because each plan runs in a fresh session with no memory of the others.
Everything here is established fact, already decided or already measured — do not
re-derive it, do not re-litigate it, do not re-measure it.

---

## 1. What this project is

A German vocational-training task package, `Aufgabenpaket: Prototyp zur
kamerabasierten Blinzelerkennung`, split into eight numbered sub-tasks
("Aufgaben"). A supervisor will run the result and read the documentation.

The prototype must, via webcam:

1. show a live image with resolution and FPS,
2. detect face, eyes and eye landmarks,
3. compute a numeric eye-openness value per eye,
4. detect and count blinks,
5. compute a simplified PERCLOS value,
6. offer a GUI,
7. export measurements as CSV,
8. be tested under varying conditions with a written protocol.

The brief states explicitly that the result need **not** be a medically valid
drowsiness detector. It is a feasibility demonstration. Every document must
carry that disclaimer; it is not a medical device under MDR.

## 2. Scientific basis (settled — do not research alternatives)

- **EAR — Eye Aspect Ratio**, Soukupová & Čech, *Real-Time Eye Blink Detection
  using Facial Landmarks* (2016). Six points per eye; the ratio of eyelid
  height to eye width. Because numerator and denominator both shrink with
  distance, EAR is scale-invariant — camera distance does not affect it.
- **PERCLOS**, Wierwille et al. / NHTSA. The percentage of time within a
  sliding window during which the eyes are closed. The industry variant is
  **P80**: eyes count as closed when the lid covers ≥ 80 % of the pupil.

## 3. Where the difficulty actually is

Face and eye detection are effectively free — MediaPipe gives 478 landmarks at
~11 ms per frame on CPU. **The project succeeds or fails in signal processing.**
Three points decide it, and all three are already resolved in `CLAUDE.md`:

1. **No fixed EAR threshold works for everyone.** Eye shape, glasses, head
   angle and lighting shift the distribution. The answer is per-user
   calibration plus a *relative* threshold derived from it — never a magic
   constant.
2. **Milliseconds, not frame counts.** A blink lasts 100–400 ms. At 30 FPS
   that is 3–12 frames; if FPS drops, a frame-count threshold silently breaks.
   Every temporal threshold is expressed in ms against `time.perf_counter()`.
3. **A long closure must be counted once, and not as a blink.** That requires
   a state machine, not an `if`. Because a long closure is one continuous
   `CLOSED` episode, double counting becomes structurally impossible rather
   than depending on an extra condition somebody might forget.

## 4. Architecture (settled)

`src/blinkdetect/` holds all logic and knows nothing about Tkinter and nothing
about live cameras. The UI is a thin consumer.

```
camera.py  →  landmarks.py  →  ear.py  →  calibration.py  →  blink.py
                    ↓              ↓                            ↓
                 pose.py       (filter)                    perclos.py
                                    ↓
                              pipeline.py  →  Metrics (one per frame)
                                    ↓
                    ┌───────────────┴───────────────┐
               worker.py                      recorder.py
                    ↓
              ui/app.py
```

Two invariants that make everything else possible:

- **Every stage is drivable from a recorded video file**, so it can be tested
  without a webcam. Every entry point supports `--source <path|index>`.
- **`pipeline.py` returns one immutable `Metrics` per frame.** The UI and the
  CSV recorder consume that same object. There is no parallel state anywhere.

## 5. Measured facts about the target machine

Measured on 2026-08-21 with `tools/camera_probe.py`; documented in full in
`docs/00_umgebung.md`. **Treat as ground truth. Do not re-measure.**

| Fact | Value | Consequence |
|---|---|---|
| Camera | index 0, 640x480, YUY2 | — |
| `CAP_MSMF` | **29.7 FPS**, ~3.5 s to first frame | default backend |
| `CAP_DSHOW` | 19.9 FPS, ~1.0 s to first frame | fallback only |
| MJPG request | **ignored** by the driver | do not try again |
| 320x240 | no gain at all | not bandwidth-limited |
| `CAP_PROP_FPS` | `0` (DSHOW) / meaningless enum (MSMF) | always measure FPS ourselves |
| Inference on a real face | median **10.7 ms**, p95 13.3 ms | ~93 FPS of headroom |
| Detection rate, seated user | 100 % (119/119) | baseline is healthy |

**The camera is the bottleneck, never the model.** Do not optimise the model,
do not downscale frames for speed — it would only cost accuracy.

Because MSMF needs ~3.5 s to produce a first frame, the camera must be opened
**off the main thread**, with an "Opening camera …" state shown. Otherwise the
application looks frozen.

**Known physical limit:** at 30 FPS a frame is 33 ms, so with
`MIN_CLOSED_MS = 70` (≈ 2 frames) blinks shorter than ~70 ms cannot be detected
at all. Report this as a limit; do not tune around it.

## 6. Environment (non-negotiable)

- Python **3.10.11**, venv at `.venv/`. Always run `.venv/Scripts/python.exe`,
  never bare `python`. Git Bash on Windows.
- The package is installed editable, so `import blinkdetect` works everywhere.
  **Never add `sys.path` hacks.**
- **MediaPipe is 0.10.35 — `mp.solutions.face_mesh` does not exist.** Every
  tutorial you have seen uses it; they are all out of date. Use only
  `mediapipe.tasks.python.vision.FaceLandmarker` with
  `models/face_landmarker.task`.
- `numpy` is pinned `<2` because MediaPipe breaks on 2.x. Do not unpin.
- New runtime dependencies require asking the user. Config is stdlib `json`,
  not YAML.

## 7. Language policy

The project ships in **German and English**.

- **Code** — identifiers, comments, docstrings — English everywhere, including
  `scripts/` and `tools/`. No exceptions.
- **Runtime text the user sees** — bilingual and switchable. German is the
  default; the GUI has a DE/EN selector, scripts accept `--lang de|en`.
- **`docs/`** — one bilingual file per Aufgabe: German section first (the
  official deliverable), then `---`, then the English section.
- **`tools/`** — developer diagnostics, English-only output, outside i18n.

Mechanics, already built:

- `src/blinkdetect/i18n.py` — `MESSAGES` (key → `{de, en}`), `Translator`,
  `language_from_argv`, `placeholders`.
- `src/blinkdetect/errors.py` — `LocalizedError`, `CameraError`, `ModelError`.
  **The core never formats a sentence.** It raises an error carrying a key plus
  parameters; only the GUI and `scripts/` own a `Translator` and translate.
- `src/blinkdetect/console.py` — `enable_utf8_output()`. Windows hands Python a
  legacy code page, so `ü` and `–` render as U+FFFD. Every command-line entry
  point calls this before printing.

`tests/test_i18n.py` fails on a missing translation, on placeholders that drift
apart between languages, and on transliterated umlauts ("Umgebungspruefung").
That last rule is about **message text only** — file names stay ASCII, so
`docs/03_augenoeffnung.md` is correct and intended.

## 8. What already exists

| Path | Contents |
|---|---|
| `CLAUDE.md` | project rules, module map, measured facts, signal-processing rules |
| `pyproject.toml` | editable package `blinkdetect`, pytest config |
| `requirements.txt` | 28 frozen versions |
| `src/blinkdetect/i18n.py` | 41 bilingual message keys |
| `src/blinkdetect/errors.py` | localized exception hierarchy |
| `src/blinkdetect/console.py` | UTF-8 console bootstrap |
| `scripts/fetch_model.py` | reproducible model download (atomic, sha256) |
| `scripts/step0_check.py` | environment self-test, `--live`, `--lang` |
| `tools/camera_probe.py` | camera diagnostics, `--modes` |
| `tests/test_i18n.py` | 171 tests, all green |
| `docs/00_umgebung.md` | bilingual environment + camera characterisation |

Baseline: `.venv/Scripts/python.exe -m pytest` → **171 passed**.

## 9. Pitfalls already identified (do not rediscover)

| Pitfall | Symptom | Resolution |
|---|---|---|
| `mp.solutions` removed | `AttributeError` on import | Tasks API only |
| numpy 2.x | crash on import | pinned `<2` |
| MSMF open latency | app appears frozen 3.5 s | open off main thread + status |
| Mirroring before detection | left/right eye labels swap | detect on the original frame, mirror only for display (`x_display = W − x`) |
| Frame-count thresholds | break when FPS changes | milliseconds only |
| Over-smoothing | short blinks vanish | median-3 maximum in the decision path |
| Single threshold | counter chatters at the boundary | hysteresis, two thresholds |
| Work on the UI thread | Tkinter freezes | worker thread + `Queue(maxsize=1)` |
| Lost `PhotoImage` reference | black or flickering image | keep it as an attribute |
| `detect_for_video` timestamps | throws if not strictly increasing | `ts = max(last + 1, int(elapsed * 1000))` |
| CSV with `,` and `.` | one mangled column in German Excel | `delimiter=";"`, `utf-8-sig`, `newline=""` |
| Downward gaze | false "closed" | head-pose gate via `solvePnP` |

## 10. Division of labour

**You (Claude Code) cannot see the webcam.** You verify headless: `pytest`, and
running entry points against a recorded video via `--source`. Never claim
live-camera behaviour was verified.

**The user** runs the GUI and the live camera and reports back. Every plan ends
with an explicit, copy-pasteable command for them and the exact question to ask.

## 11. Plan sequence

| Plan | Aufgabe | Delivers |
|---|---|---|
| PLAN-01 | 1 | `config.py`, `fps.py`, `camera.py`, `step1_webcam.py`, `tools/record_clip.py` |
| PLAN-02 | 2 | `landmarks.py`, `overlay.py`, `step2_landmarks.py` |
| PLAN-03 | 3 | `ear.py`, `pose.py`, `calibration.py`, `step3_ear.py` |
| PLAN-04 | 4 | `blink.py`, `step4_blinks.py` |
| PLAN-05 | 5 | `perclos.py`, `pipeline.py`, `step5_perclos.py` |
| PLAN-06 | 6 | `worker.py`, `ui/presenter.py`, `ui/widgets.py`, `ui/app.py` |
| PLAN-07 | 7 | `recorder.py`, export wiring |
| PLAN-08 | 8 | `tools/annotate.py`, `tools/evaluate.py`, test protocol |
| PLAN-09 | — | final integration, hardening, delivery |

Plans are strictly sequential: each assumes the previous one is complete and
committed. Status is tracked in `plans/README.md`.
