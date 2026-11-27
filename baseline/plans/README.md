# Implementation plans — execution tracker

Nine plans that take the prototype from the current baseline to a finished,
documented deliverable. **Each plan is executed in its own Claude Code
conversation** and is written to be completable in one session.

---

## How to execute a plan

Open a **new** Claude Code conversation in `D:\blink-detection-prototype` and
paste exactly this, with the plan file substituted:

```text
Execute plans/PLAN-01-camera-and-fps.md completely.

Read plans/00-CONTEXT.md first, then CLAUDE.md, then the plan.
Follow the plan's specification exactly — the API signatures, thresholds and
file list in it are already decided, do not redesign them.
Do not stop until every box in "Definition of Done" is ticked and every command
under "Verification" passes.
Finish by updating the status row in plans/README.md.
```

Then run the plan's **manual verification** command yourself and report the
result back into that same conversation before closing it.

### Rules that apply to every plan

1. **Sequential.** Do not start a plan before the previous one is done and
   committed. Each builds on the last one's API.
2. **Green at all times.** `.venv/Scripts/python.exe -m pytest` must pass at
   the end of every plan. It never goes red between plans.
3. **Scope discipline.** Each plan has a "Do NOT do" list. Anything outside the
   scope belongs to a later plan, even if it looks trivial to add now.
4. **No new dependencies** without asking the user first.
5. **Headless verification only.** Claude cannot see the webcam. Everything
   claimed as verified must be provable by `pytest` or by running against a
   recorded video with `--source`.
6. **One commit per plan**, message given at the bottom of each plan file.

---

## Status

Legend: ⬜ not started · 🟨 in progress · ✅ done

| # | Plan | Aufgabe | Status | Tests | Date | Notes |
|---|---|---|---|---|---|---|
| 00 | Environment & baseline | — | ✅ | 171 | 2026-08-21 | venv, i18n, errors, console, model, camera characterised |
| 01 | [Camera & FPS](PLAN-01-camera-and-fps.md) | 1 | ✅ | 289 | 2026-08-21 | `Settings` holds every later threshold; `open_source()` gives `--source` everywhere; `Frame` is `eq=False` (ndarray equality is not a bool) |
| 02 | [Face landmarks](PLAN-02-face-landmarks.md) | 2 | ✅ | 383 | 2026-08-21 | Iris measured, not guessed: `468–472` = **right** eye (100 % of 1351 frames); `render_frame()` is the only mirroring site; `FaceResult` is `eq=False` like `Frame`; eye labels anchor outwards or they collide on a distant face |
| 03 | [Eye openness](PLAN-03-eye-openness.md) | 3 | ✅ | 599 | 2026-08-21 | Reference clip calibrates to **open 0.299 / closed 0.080** (robust EAR); Otsu 0.182 lands inside the hysteresis band, so the threshold is the signal's and not the formula's. **The plan's pose model table had its x signs swapped** — as written it fits the mirror solution (yaw wrapping ±180°, roll 178°) at identical reprojection error; corrected and pinned by a test. Two plan claims about the 3-pair EAR are wrong and were replaced by measurements: it is on the *same* scale as the classic one (×1.046, not ×2) and is not less noisy (the three pairs' errors correlate at 0.99). **The live check found two defects the clip could not**: the model is near-planar (0.26), so unseeded `solvePnP` flipped upside down in up to 55 % of noisy frames — now seeded at frontal (0/2400 flips) with |roll|>90° rejected; and gating calibration on `pose.valid` starves it, because closing the eyes alone moves yaw by −5.1° and pitch by +1.9°. **A third live defect**: the plan's global 5th/85th percentiles cannot reach the closed mode at a normal blink rate (2–3 blinks per 10 s = 2–5 % closed frames) — `ear_closed` came out at 0.29 and a wide-open eye read as closed. Now the modes are split (Otsu, below the median) and the percentile is taken inside each; a `closed/open > 0.5` guard rejects a no-blink calibration, which `min_separation` provably cannot |
| 04 | [Blink detection](PLAN-04-blink-detection.md) | 4 | ✅ | 696 | 2026-08-21 | Reference clip: **55 blinks in 45.5 s**, mean 156 ms, 0 long closures (41 / Ø 163 ms / 69.3 per min through `step4_blinks.py`, whose first 10 s go to calibration). That rate is the *recording's*, not a person's — the clip is a deliberate blink-every-0.8 s calibration take, so the plan's "5–40 per minute" band cannot apply and the integration test asserts blink *shape* instead (durations 101–270 ms, min gap 0.47 s, no long closure). **A file must be measured in media time, not `frame.timestamp`**: decoding runs at 85 FPS against the clip's 29.6, so wall time compresses every blink under `min_closed_ms` and finds 3 instead of 55 — `step4_blinks.py::MeasurementClock` picks the clock from the source, and the `Calibrator` must be constructed with that same clock or `elapsed` goes negative and calibration never finishes. The plan's `CLOSING` row order had to be inverted to make the duration boundary inclusive as specified: the hold is confirmed *before* the sample is looked at, otherwise an exactly-70 ms closure is discarded and the collapsed-hysteresis control group produces no phantom blinks either, which would leave test 3 proving nothing |
| 05 | [PERCLOS & pipeline](PLAN-05-perclos-and-pipeline.md) | 5 | ✅ | 840 | 2026-08-21 | Reference clip: **PERCLOS 16.4 %** at both 30 s and 60 s, validity **100 %**, 41 blinks (55 with `--no-calibrate`, PERCLOS 16.8 %). **The plan's 2–15 % band could not be asserted directly, for the same reason PLAN-04's 5–40 blinks/min could not**: the clip blinks at 69/min, and PERCLOS scales with the rate — the rate-free properties are 142 ms of closed time per blink and **4.0 %** when extrapolated to a resting 17/min, which is inside the band; the test asserts those plus `< 30 %` and pins 10–22 % for this recording. Time weighting has a control group: the same physical minute sampled unevenly reads **20.17 % weighted against 2.46 % frame-counted**. Three gaps the spec left open, all decided and tested: the blink FSM is fed **only on valid frames** (feeding it during a downward gaze would manufacture the phantom closures `pose.py` exists to prevent), PERCLOS is **not fed while calibrating** and its window is cleared when a calibration is armed (samples judged by thresholds about to be replaced), and the `calibration` rung of the status priority is a **slot** carrying `calibration.running` / the failed attempt's own error key / `calibration.skipped` — same position, three different sentences. `Calibrator` is constructed with the pipeline's own clock and started on the **first frame**, not in `start_calibration()`. **For PLAN-07:** `Metrics` deliberately carries no wall clock — `timestamp` is monotonic by design — so the ISO/unix columns must be derived inside `recorder.py` from a `perf_counter()`→`time.time()` offset taken at construction; every other column exists. One i18n key beyond the plan's table: `hud.window_toggle`. **The live check found one defect the clip could not**: a German status sentence is 649 px wide against the 612 px a 640 px frame offers, so it was cut off mid-word — `overlay.wrap_lines()` now wraps the HUD to the frame it is drawn on (control group: the same line unwrapped paints to column 639), which fixes every step script at once |
| 06 | [Graphical interface](PLAN-06-gui.md) | 6 | ✅ | 1006 | 2026-08-21 | The window reproduces `step5` exactly on the clip — **41 blinks, PERCLOS 16.5 %, 1044/1044 valid** — because `camera.frame_clock()` is now shared rather than copied per entry point (`step5` imports it too). Three deviations, each measured. **The plan's one-decimal EAR cannot work**: this user's hysteresis pair is 0.170/0.207 and both render as `0.2`, so the whole event the panel exists to show collapses onto one symbol — three decimals, as in `step3`…`step5`. Controls are **deferred requests under a lock** instead of direct calls into the pipeline, so the pipeline is touched by one thread only and the interface never waits on an 11 ms inference; ordering inside one batch is fixed (reset before calibrate) and tested. `calibration.insufficient`/`too_few` are warnings rather than the plan's `ok` — a *refused* calibration means every threshold on screen is somebody else's, while `calibration.skipped` is just the state a session starts in. **A hard environment limit found here**: after `import cv2` a *second* `tkinter.Tk()` in the same process fails unreliably (`Can't find a usable init.tcl` / `invalid command name tcl_findLibrary`) — the application makes exactly one and is unaffected, but `tests/test_app_smoke.py` had to be built around a single module-scoped window with a state snapshot. One API beyond the plan's list: `worker.set_eye_labels()`, because the core owns no `Translator` and the labels have to follow the language selector |
| 07 | [CSV export](PLAN-07-csv-export.md) | 7 | ✅ | 1386 | 2026-08-21 | One session writes **three** files, and the split is Excel's doing rather than tidiness: a metadata row inside the CSV breaks the column detection this Aufgabe is graded on. `recorder.py` has `MetricsRecorder` (23 columns), `BlinkEventRecorder` (`<name>_blinks.csv`, one row per closure) and `SessionMeta` (`<name>_meta.json`); `SessionRecorder` was added beyond the plan's class list because the GUI and `step7_export.py` otherwise each open three files, share one `WallClock` and accumulate the same statistics in two places that would drift. **The recording lives in `CaptureWorker`, not in `ui/app.py`** — the queue is depth 1 and drops ~20 % of frames, so a recorder fed from the drawing side would sooner or later miss the frame a blink completed on. **`Metrics` was not modified**; the two date columns come from `recorder.WallClock`, which *anchors* the wall time read at construction to the first frame written rather than adding a fixed `time.time()-perf_counter()` offset as the plan's note suggested — that offset is right for a camera and dates a clip whose media time starts at 0 to near the machine's boot. `Thresholds` derives **three** thresholds, not four (`t_close`, `t_open`, `perclos_closed`); all six calibration values are in the sidecar. Floats default to `.4f` with a per-column override, because `60,0000 s` and `156,4000 ms` are not measurements. The export button enables on the **first written row**, not on Start — the file is created by the capture thread. A guard test forbids `;` and `"` in every catalogue entry the recorder can put in a cell; without it the plan's naive-split Excel simulation passes on quoting and still fails in Excel. Reference clip: **1351 rows, 41 blink events, PERCLOS 16.4 %, BOM `EF BB BF`**, identical to step5 and the window; `sample_every_n=5` gives 305 rows (271 + 41 blink frames − 7 overlapping) and 42 KB against 184 KB, counts unchanged |
| 08 | [Testing & evaluation](PLAN-08-testing-and-evaluation.md) | 8 | ✅ | 1625 | 2026-08-21 | Baseline clip: **F1 0.988** — 41 TP, **0 FP**, 1 FN over the 35.5 s that remain after calibration, precision 1.000 / recall 0.976, timing offset +50 ms ± 25 ms, detection 100 %, EAR spread while open 0.0209 against a 0.219 separation. The matcher, the metrics and the table live in `src/blinkdetect/evaluation.py`, **beyond the plan's file list**, because `tests/` may not import `tools/` without a `sys.path` hack and `scripts/step8_eval.py` would otherwise be a copy of `tools/run_matrix.py` rather than a wrapper; `recorder._cell` was lifted to `recorder.format_cell`/`write_table` so the two CSVs in this deliverable cannot disagree about a decimal comma. **The calibration window is cut out of both lists** — scoring the whole clip would invent 14 false negatives and a recall of 0.75 for a detector that did nothing wrong. **The reference clip had to be annotated headless**: 1351 frames reviewed on eye-region contact sheets at 1.5x, two spans re-checked at 3x, 56 blinks; the method is in the file's `annotator_note` and named in the protocol, because it is not the real-time SPACE marking the plan describes. `recordings/*.truth.json` is now exempt from `.gitignore` — 2 KB of text is the evidence behind every number in `docs/08`. **The one miss is diagnosed, not excused**: raw EAR 0.0985 at frame 478 is below `t_close` for exactly one frame, so median-3 removes it and `MIN_CLOSED_MS`=70 would refuse it anyway — the documented 30 FPS limit, not a threshold error. The improvement section is measured rather than argued: the learned `eyeBlinkLeft/Right` value peaks at **0.552-0.687 on all 56 annotated blinks and never exceeds 0.322 away from one** (gap +0.230, no overlap), and holds 135 ms at the missed blink. **11 of 12 matrix rows are unmeasured and marked as such** — they need a webcam |
| 09 | [Final integration](PLAN-09-final-integration.md) | — | ✅ | 2099 | 2026-08-21 | `scripts/run_all_steps.py` runs all **9 of 9** demos green in both languages; the window driven headless against the clip reproduces `step5` exactly (**41 blinks, PERCLOS 16.4 %**) because it presses **Kalibrieren**, and reports **55 / 16.8 %** without it — both correct, and the difference is now stated in `docs/06` where the screenshot's 0.151/0.198 sat unexplained next to step5's 0.157/0.201. **The fresh-clone install was done for real**: venv from `requirements.txt`, `pip install -e ".[dev]"`, `fetch_model.py`, `step0_check.py` → `BEREIT`, and `pytest` → **2090 passed, 9 skipped** on a tree with no recordings, which is what makes the README's clone instructions provable rather than plausible. `tests/test_integration.py` turns the six cross-cutting checks into tests that parse the tree with `ast` rather than grep it — the word *failed* is in a dozen docstrings and in `csv.export_failed`, so a grep version would have to be weakened until it caught nothing. **The review found one real defect and two holes in the new harness**: `Settings.load()` sat in front of the `except LocalizedError` in the GUI entry point, so a broken settings file gave a traceback where every `stepN` gives a translated line (reproduced, then fixed); an expectation whose message has no literal piece ≥ 4 characters was silently skipped rather than failed; and `check.ready` is a **substring** of `check.not_ready`, so step 0's output check rode entirely on its exit code — `Step.forbid` and a table test fix both. The unnamed-float rule was widened from function bodies to whole modules: `LIMIT = 0.2 * SPAN` at module scope names `LIMIT`, not `0.2`. `scripts/step6_gui.py` now delegates to `blinkdetect.__main__`, so the packaged and the `stepN` route cannot drift. Delivery checklist in `docs/README.md`: **5 of 8 Aufgaben ✅, 3 ◑** — the near/far distance check, the Excel double-click and eleven of twelve matrix rows all need a webcam or an installed Excel |
| 10 | [Calibration & features](PLAN-10-calibration-and-features.md) | 9, 11 | ✅ | 2975 | 2026-10-01 | Eye path unchanged (reference **0.2996/0.0801**, step5 **41 / 16.4 %**) because counting resumes at the end of the eye phase and `Metrics.calibrating` still means *eye phase only*; the whole sequence is `Metrics.calibration_phase`. Mouth falls back on all nine clips (opening 0.012 on the reference). **Signs measured** on `headmove.mp4`: yaw>0 = person's left (frame 668), pitch>0 = up (frame 299); the clip has no deliberate downward tilt. Comparison (one person): glasses_on F1 0.154→0.979, sidelight 0.828→0.756, slow_blink ~0 for both. **For PLAN-12:** headmove gives three long closures with warnings during the turns (pose-gate interplay, not yet diagnosed). Deviations: the window's minimum height 600→680 px (measured 675); hysteresis is checked only for the eye pair; a recalibration that would invert the pair drops its manual half |
| 11 | [Fatigue index & evaluation harness](PLAN-11-fatigue-index-and-evaluation.md) | 12, 13 (code) | ✅ | 3385 | 2026-10-01 | Six-feature index, traffic light, persisted weights and deferred worker updates; v2 intervals, 1:1 overlap matching, emission/warning latency, throughput, CSV/Pillow PNG. Sweep **13/13**; reference step5 **41 / 16.4 %**, fatigue **40.88**, slow_blink **66.67**. A–E recordings remain PLAN-12; blink point truth has no end latency |
| 12 | [Robustness, evaluation & hand-over](PLAN-12-robustness-evaluation-handover.md) | 10, 13, 14 | ✅ | 3502 | 2026-10-02 | 25 recordings / 17 new v2 annotation-review files; 4 reliable, 1 limited, 20 unreliable/unscorable; 3 missing with reasons, P1 only. Fresh install 3490 passed / 12 skips; sweep 14/14, rebuilt EXE starts. A/E evidence, all 71 Settings fields bilingual, consented 200-frame example. Unsafe eye Auto reset fixed (1→0 blink control), no threshold tuning; v2.0 |

**Phase 2 (plans 10–12)** covers the second task package, Aufgaben 9–14:
personal calibration, robustness study, long closures and head posture,
fatigue index, system evaluation, and hand-over. The six Aufgaben are
grouped into three plans by dependency: 10 builds the features, 11 combines
them and builds the evaluation harness, 12 measures and documents — and is
the only one that needs new recordings. Baseline at the start of phase 2:
v1.5, **2387 tests**. `docs/` no longer exists (CLAUDE.md); the write-up for
every Aufgabe goes into `README.md` and `CHANGELOG.md`, both bilingual.

### How to update this table

At the end of a plan, edit that plan's row only:

- **Status** → ✅
- **Tests** → the number `pytest` reports
- **Date** → the date the plan finished, `YYYY-MM-DD`
- **Notes** → anything a later plan must know: a deviation from the spec, a
  value measured during the work, a limitation discovered. Keep it to one line.

Never edit rows other than your own, and never mark a row ✅ while any
verification command still fails.

---

## Deliverable map

Each Aufgabe produces three artefacts. A plan is not done until all three exist.

| Artefact | Why |
|---|---|
| Modules in `src/blinkdetect/` | the logic, UI-free and camera-free |
| `scripts/stepN_*.py` | a standalone demo the supervisor can run alone |
| `docs/0N_*.md` | bilingual documentation — German section, `---`, English |

`scripts/stepN_*.py` files contain **wiring only, never logic**. They must keep
working after every later change; PLAN-09 re-runs all of them.

---

## Progress log

Append one short entry per completed plan. Newest last.

- **2026-08-21 — Plan 00.** Baseline established. MediaPipe 0.10.35 removed
  `mp.solutions`, so the Tasks API is the only path; model file fetched
  reproducibly. Camera characterised: MSMF 29.7 FPS vs DSHOW 19.9 FPS, MJPG
  requests ignored, driver FPS unusable. Bilingual layer (i18n + LocalizedError
  + UTF-8 console) built and covered by 171 tests.
- **2026-08-21 — Plan 01.** Frame sources done. `CameraSource` proves a backend
  with a real probe frame before accepting it, which is what separates "opens"
  from "works" when Teams holds the device. `VideoFileSource` shares the whole
  interface including `perf_counter()` timestamps, so every later plan is
  testable without a webcam. `config.Settings` now carries all thresholds of
  plans 02–08, so no later module needs a constant of its own. Text is drawn
  with Pillow because Hershey fonts have no umlauts. 171 → 289 tests.
- **2026-08-21 — Plan 02.** MediaPipe is now behind `FaceResult`, and one test
  keeps it that way — no other file in the core may import it. The two
  decisions that would have been expensive to reverse are settled and pinned by
  tests: the iris blocks were *measured* on the reference clip (`468–472` is the
  anatomically **right** eye, 100 % of 1351 frames, cross-checked against the
  ARKit-named blendshapes) instead of copied from a tutorial, and
  `overlay.render_frame()` is the single place in the project that mirrors
  anything — it flips the image and the coordinates together, so the anatomical
  eye labels cannot swap. Measured on the clip: detection rate 100 %, inference
  median 9.9 ms, landmark jitter median 0.20 px. The camera stays the
  bottleneck. The live check found one real defect that the recorded clip could
  not: at a greater distance the two eye labels are wider than the gap between
  the eyes and overwrote each other, so each label now anchors to the outer
  edge of its own eye. 289 → 383 tests.
- **2026-08-21 — Plan 03.** The prototype stops being a landmark demo here: it
  produces a number and a threshold to judge it against. Three things were
  measured rather than assumed, and two of them contradicted the plan. The
  six-point head model as tabulated in the plan pairs each eye corner with the
  *other* eye's model point; because a face is bilaterally symmetric that
  mirror fits at exactly the same 4.69 px reprojection error, so it does not
  fail — it silently returns a head facing away and upside down (yaw wrapping
  across ±180°, roll 178°). Corrected, and `tests/test_pose.py` now recovers
  known angles through a synthetic pinhole camera so the convention cannot
  drift again. The three-pair "robust" EAR is *not* on a different scale from
  the classic one (measured ×1.0461, sd 0.0013) and is *not* less noisy: the
  three lid distances' high-frequency errors correlate at 0.99, because
  MediaPipe moves the whole contour together — which is exactly why the
  decision path filters over time (median-3) instead of over more points.
  The signal itself is healthy: clearly bimodal (valley at 1.7 % of the open
  peak), separation 0.219 against a 0.08 minimum, and Otsu's threshold lands
  *inside* the hysteresis band the percentile method derives — two unrelated
  methods agreeing. Head pose is gated at ±25°/±20° because pitch costs
  0.0165 EAR per degree, 7.5 % of the whole separation; note that closing the
  eyes alone shifts the estimated pitch by 1.9°, so that slope is measured
  over open-eye frames only. Distance invariance is proven by test (×0.25,
  ×3, ×17 change EAR by <1e-6), not argued. 383 → 579 tests.
- **2026-08-21 — Plan 03, live check.** The webcam run found two defects that
  the recorded clip provably could not, and both were in the head pose. First,
  the six model points are near-planar (planarity 0.26, 26 mm of depth against
  ~90 mm of extent), which is the two-fold PnP ambiguity: with 1–2 px of
  landmark noise — what glasses and room light produce — unseeded
  `SOLVEPNP_ITERATIVE` landed in the mirror basin in 27–55 % of frames,
  reporting `roll +179°` for an upright person and `pitch +40°` for a downward
  gaze, i.e. the wrong sign for exactly the case the gate exists to catch. The
  reference clip is clean enough that it never flipped in 150 frames. Fixed by
  seeding the fit at a frontal pose (`useExtrinsicGuess=True`, depth from the
  86.6 mm eye-corner span): 0 flips out of 2400, and no bias — slope 1.0000
  across ±60°. A |roll| > 90° result is now discarded as a failed fit.
  Second, `step3_ear.py` was gating calibration samples on `pose.valid`, which
  is self-defeating: the pose estimate is perturbed by the eyelids themselves
  (closing the eyes moves yaw −5.1°, pitch +1.9°), so near a limit the gate
  drops precisely the closed-eye frames that define `ear_closed` — the live
  `separation 0.048` failure. The gate belongs on the measurement, not on the
  sample it is calibrated against. 579 → 586 tests.
- **2026-08-21 — Plan 03, second live check.** The pose fixes held: roll came
  back to ~0° and a downward gaze finally reported a *negative* pitch (−22°,
  warning shown). But the run exposed a third defect, and this one was in the
  plan's own calibration recipe. Global percentiles cannot find the closed
  mode: a person blinks 15–20 times a minute, so ten seconds contains two or
  three blinks and the eye is shut for 2–5 % of frames — the global 5th
  percentile then lands in the transition between the modes. Live it produced
  `ear_closed = 0.287` and `t_close = 0.320` against an open eye of 0.27–0.32,
  so every frame read `geschlossen`. Simulated at 23 FPS the old estimator
  needed 5+ blinks to work at all. Fixed by splitting the sample into its two
  modes first (`calibration.mode_split`, Otsu restricted to below the median so
  a high tail cannot capture the cut) and taking the percentile inside each
  mode: correct from two blinks on. `min_separation = 0.08` provably cannot
  catch a no-blink calibration — an open-only eye already spans 0.067 — so a
  scale-free `closed/open <= 0.5` guard was added, measured to sit in an empty
  gap (0.22–0.32 good against 0.79–0.84 bad). Reference-clip thresholds barely
  moved (0.0742/0.2960 against 0.0746/0.2936), so the documented study stands.
  586 → 599 tests.
- **2026-08-21 — Plan 03, verified live.** Third run confirms all three fixes
  on the real camera: pose `yaw +1° pitch −2° roll +1°` frontal and `pitch −22°`
  looking down (warning shown), calibration `ear_closed 0.1025 / ear_open
  0.2925`, separation 0.190, thresholds 0.169 / 0.207, open eye at 92 %
  openness, blinks crossing the hysteresis band cleanly with no chatter. Every
  displayed value is internally consistent — the calibration recovered from the
  thresholds reproduces the shown openness exactly. **Calibrated values for
  this user: open 0.293, closed 0.103 (robust EAR, with glasses 0.31–0.34).**
  One item of the manual protocol is still open: the near/far distance test.
  Aufgabe 3 is complete and PLAN-04 can consume these thresholds.
- **2026-08-21 — Plan 04.** The counter exists, and it is a state machine
  rather than an `if`. Three properties are now structural instead of
  conditional: a long closure is one uninterrupted `CLOSED` episode, so it is
  emitted once by construction (150 frames, 149 `None`, one event); no
  transition is defined inside the band between `t_close` and `t_open`, so a
  value dithering there cannot move anything; and every gate is a duration
  against a caller-supplied timestamp, so the detector never reads a clock —
  pinned by a test that parses the module rather than grepping it, because the
  docstring itself names `perf_counter()` in order to say it is not used.
  Both design decisions were given a control group instead of an argument:
  collapsing the hysteresis to one threshold turns 2 s of a motionless
  half-open eye into **10 phantom blinks** against 0, and setting
  `reopen_ms = 0` splits one blink with a 20 ms flicker in it into two — the
  forbidden double count, produced on demand. Frame-rate independence is
  exact, not approximate: the same 200 ms blink reads 200.0 ms at 15, 30 and
  60 FPS. Two deviations from the plan, both forced by measurement. The
  transition table's `CLOSING` rows had to swap order — checking the sample
  before the hold makes an exactly-70 ms closure fall on the wrong side of
  `>=` depending on where the frames happened to land, and it also makes the
  collapsed-hysteresis control group emit nothing, so test 3 would have
  "passed" while proving the opposite of its point. And the gated integration
  test asserts blink *shape*, not rate: the reference clip is a deliberate
  blink-every-0.8 s calibration take at 72 blinks per minute, so the plan's
  5–40 band describes a person and not this recording. The finding that will
  matter to PLAN-05 and PLAN-08 is the clock: `VideoFileSource` stamps frames
  with `perf_counter()` by design, but this machine decodes the clip at 85 FPS
  against its recorded 29.6, so on the wall clock every blink shrinks below
  `min_closed_ms` and **3 of 55 survive**. Media time (`index /
  container_fps`) is mandatory for a file, and the `Calibrator` has to be
  constructed with the *same* clock — mixing the two makes `elapsed` negative
  and the progress bar sits at 0 % for ever, which is exactly how the first
  run of `step4_blinks.py` failed. 599 → 696 tests.
- **2026-08-21 — Plan 05.** The prototype stops being a collection of stages
  here: `pipeline.py` returns one immutable `Metrics` per frame, and from now
  on the HUD and the CSV writer read that object rather than each keeping a
  counter against its own copy of the thresholds — the failure mode where the
  screen says 42 blinks and the export says 41 is now structurally impossible
  rather than merely avoided. PERCLOS is time-weighted, and that is not
  polish: the same physical minute sampled unevenly (100 ms while the eye is
  shut, 10 ms while it is open, which is what a frame rate moving with the
  room light does) reads **20.17 % weighted against 2.46 % frame-counted** —
  the control group is in the test suite, not in an argument. Invalid frames
  leave the denominator entirely, so 30 s of closed eyes followed by 30 s of
  blindness reports 100 % over 30 s of valid time and not 50 %; below 50 %
  validity no number is reported at all, and that boundary is inclusive, which
  is worth one sentence because the 50/50 case is exactly one frame wide.
  P80 is deliberately a *different* threshold from the blink pair and sits
  below both — on the reference clip 0.124 against `t_close` 0.157 — so an eye
  held at 30 % openness is closed for the state machine and open for PERCLOS,
  which a test now demands rather than tolerates. Three things the plan left
  open had to be decided and each one has a reason a later reader can check:
  the blink machine is fed **only on valid frames**, because feeding it during
  a downward gaze would manufacture precisely the phantom closures `pose.py`
  exists to prevent; PERCLOS is not fed while calibrating and its window is
  cleared when a calibration is armed, because every sample in it was judged
  by thresholds that are about to be replaced; and the `calibration` rung of
  the status priority is a slot rather than a key, carrying
  `calibration.running`, a failed attempt's own error key, or
  `calibration.skipped` at one and the same position — `calibration.skipped`
  displayed *during* a running calibration would be actively wrong. The
  `Calibrator` is built with the pipeline's own clock and started on the first
  frame rather than in `start_calibration()`, which is the PLAN-04 defect
  turned into a test. Result on the clip: **PERCLOS 16.4 %** at both windows
  with 100 % validity. That is above the plan's 2–15 % band and correct — the
  band describes a resting person, this clip blinks at 69 per minute, and
  PERCLOS scales with the rate. The rate-free numbers are 142 ms of closed
  time per blink and 4.0 % extrapolated to a resting 17 per minute, which is
  what the integration test asserts, exactly as PLAN-04 had to assert blink
  shape instead of blink rate. 696 → 840 tests.
- **2026-08-21 — Plan 05, live check.** All five manual checks behaved as
  designed on the webcam: PERCLOS 6.6 % over 1267/1267 valid frames at rest; a
  deliberate ten-second closure drove it to 23.0 % and was counted as **one
  long closure and not as a blink**, then decayed as it left the window; with
  the lens covered the warning appeared, `Gültige Bilder` froze at 859 while
  the frame total kept rising, and PERCLOS **held at 34.4 % instead of
  collapsing to zero**; `w` switched the window; and a turned head stopped
  counting frames. Two findings. The HUD one is fixed: a German status
  sentence measures 649 px against the 612 px a 640 px frame offers, so it was
  cut off mid-word — `overlay.wrap_lines()` now wraps to the frame, with the
  unwrapped line painting to column 639 as the control group, and every step
  script benefits. The other is a note rather than a bug: at a **full profile
  the face is lost entirely**, so `face.not_detected` fires and `pose.invalid`
  never gets its turn — the frames stop counting either way, but the pose
  warning is only visible at intermediate angles (roughly 25–50°) where the
  face is still detected. Finally, the calibration in that run was **refused**
  (`Trennung 0.111`, caught by the `closed/open ≤ 0.5` guard, i.e. too few
  fully closed frames in the ten seconds), so the whole session ran on the
  literature fallback 0.30/0.10 with the `*` marker and a permanent warning.
  That is the designed behaviour of a bad calibration and it worked — but it
  means the live run exercised only the *uncalibrated* path. The calibrated
  path is covered by the reference clip and by the test suite; a live
  confirmation of it is still open.
- **2026-08-21 — Plan 06.** The prototype gets a face, and the two things
  that decide whether it is usable are both about threads rather than about
  measurement. The camera is opened **inside** the worker, so the 3.5 s
  `CAP_MSMF` costs are spent behind a "Kamera wird geöffnet …" status while the
  window still drags and resizes; and the queue is depth 1 with the *old* item
  discarded, so a consumer that falls behind loses frames instead of
  accumulating lag — on the clip the thread decodes at ~85 FPS against a 66 Hz
  poll and about a fifth of the frames are dropped, with the EAR trace staying
  continuous because it is pruned by timestamp and not by count. Nothing
  escapes the thread: known failures carry their own key, everything else
  becomes `worker.failed` with the exception text, and both paths are tested
  with `threading.excepthook` installed to prove no traceback was swallowed.
  The control methods do **not** reach into the pipeline from the interface
  thread; they record a request under a lock and the worker applies it before
  its next frame, which makes the pipeline single-threaded by construction
  rather than by discipline. All display logic is a pure function over one
  immutable `Metrics` in `ui/presenter.py`, which is why 50 tests cover the
  formatting without a window existing. Two of the plan's specifics had to be
  overruled with a control group each: **one decimal for EAR** renders this
  user's `t_close 0.170` and `t_open 0.207` as the same `0.2`, so a blink
  becomes invisible in the very panel meant to show it; and a *refused*
  calibration is amber, not neutral, because the session then runs on somebody
  else's thresholds. The end-to-end check is that the window and
  `step5_perclos.py` produce the **same numbers on the same clip** — 41 blinks,
  PERCLOS 16.4/16.5 %, 100 % validity — which is what having one `Metrics` and
  one shared `camera.frame_clock()` is worth. The unwelcome discovery is
  environmental and now documented: once `cv2` is imported, creating a second
  Tcl interpreter in the same process fails unpredictably on this machine, so
  the smoke test builds exactly one window and compares later state against a
  snapshot taken before any test touched it. 840 → 1004 tests.
- **2026-08-21 — Plan 06, live check.** All eight points of the manual list
  behaved as designed on the webcam: the opening state stayed responsive, the
  image ran at 640x480 and 29–30 FPS, blinks crossed the red threshold with the
  counter moving at the same instant, a hand over the lens froze the valid-frame
  count at 294 while the total climbed to 347 and held PERCLOS instead of
  collapsing it, the language switch reached every caption including the eye
  labels drawn on the frame, Stopp/Start produced a visibly new pipeline in the
  log, and the X closed the process with no traceback. Two defects the recorded
  clip could not show, both fixed: with the face lost the panel printed
  `Gesicht: Kein Gesicht erkannt` next to `Augenstatus: offen`, because the
  blink machine is fed on valid frames only and therefore holds its last state
  — the state now follows the same `None`-is-not-zero rule as the EAR it comes
  from; and **Zurücksetzen** was clickable with no worker running, doing
  nothing, so it is now greyed out like **Kalibrieren**. One item stays open and
  is the same one PLAN-05 left open: every live run so far has used the
  literature fallback, so the **calibrated** path still has no live
  confirmation. 1004 → 1006 tests.
- **2026-08-21 — Plan 07.** The prototype stops being a live instrument here
  and starts being a record. Almost every assertion in `tests/test_recorder.py`
  reads the file back from disk and several read it as `bytes`, because the
  failure this Aufgabe is graded on is not a wrong number — it is a correct
  number that Excel puts in the wrong column, shows as text, or renders as
  `Ã¼`, and none of those is visible from inside Python, where the writer looks
  flawless right up to the double-click. The four properties that decide it are
  therefore pinned as bytes: `EF BB BF` at offset 0, `;` between fields, `,`
  inside numbers, and `\r\n` rather than `\r\r\n`. The last of that group is
  the Excel-import simulation — split the raw first data line on `;`, count 23
  — and it needed a guard the plan did not ask for in order to mean anything:
  the `csv` module would *correctly* quote a status sentence containing a `;`
  and a naive importer would tear the row apart anyway, so the separator and
  the quote character are now forbidden in every catalogue entry the recorder
  can put in a cell. Three decisions went against the plan's letter, each for a
  reason a later reader can check. **The recording lives on the capture
  thread**, because the queue is depth 1 and discards what the interface did
  not collect in time — about a fifth of the frames on the reference clip — so
  a recorder fed from `ui/app.py` would lose exactly the frame a blink
  completed on, which is the one row that has to be present for the file's own
  blink count to be reproducible. **The two date columns are anchored, not
  offset**: `Metrics.timestamp` is monotonic by design, and a fixed
  `time.time()-perf_counter()` offset is right for a camera while dating a clip
  whose media time starts at zero to near the machine's boot — so the wall
  clock read at construction is tied to the first frame written and advanced by
  the measurement's own clock. And **`SessionRecorder` was added** beyond the
  four classes the plan names, because the window and `step7_export.py` would
  otherwise each open three files, keep their dates in step and accumulate the
  same frame-rate statistics twice; a sidecar naming a frame count the CSV does
  not contain is a drift nobody would see. Two rules the plan does state are
  structural rather than merely checked: `None` is an **empty cell** and never
  `0`, because a zero for "no face in this frame" is a measurement somebody
  will later average; and a frame carrying a `BlinkEvent` is written
  **regardless of `sample_every_n`**, because a file whose last row says 41
  blinks while it holds 40 closures is not a smaller export but a wrong one —
  measured, `sample_every_n=5` writes 305 rows rather than 271 for exactly that
  reason, and reports the same 41 blinks and the same 16.4 % PERCLOS as the
  complete run. Result on the clip: **1351 rows, 41 blink events, PERCLOS
  16.4 %, calibration 0.300 / 0.080** — the numbers `step5_perclos.py` and the
  window already produce, which is what having one `Metrics` object is worth.
  1006 → 1386 tests.

- **2026-08-21 — Plan 08.** The protocol stops being an opinion. `evaluation.py`
  holds a greedy +/-300 ms matcher, the metrics derived from it and the table
  they are written into; `tools/annotate.py` marks ground truth by keystroke,
  `tools/evaluate.py` scores one clip, `tools/run_matrix.py` and
  `scripts/step8_eval.py` score all of them and generate
  `docs/testprotokoll.csv`. Three properties are structural rather than
  checked. Matching is **one to one**, so two detections inside one mark's
  tolerance are a hit *and* a false alarm and never two hits — a matcher that
  rewarded double firing would hide the exact defect `blink.py`'s hysteresis
  exists to prevent, and that pair of cases is the most important test in
  `tests/test_evaluate.py`. Ground truth is stored in **media time**, because
  this machine replays a clip three times too fast and a wall-clock mark would
  sit elsewhere at every playback speed. And the **calibration window is cut
  out of both lists**, because judging ten blind seconds would manufacture 14
  false negatives on this clip. Result on the reference clip: **F1 0.988,
  precision 1.000, recall 0.976, zero false alarms in 35.5 s**, timing offset
  +50 ms with 25 ms of spread — the offset is systematic and explained, the
  human mark sits at the middle of the closed span and the detection between
  the two threshold crossings. The single miss was re-examined at 3x
  magnification before it was written down and it is real: raw EAR 0.0985 at
  frame 478, below `t_close` for **one frame**, which median-3 removes by
  design and `MIN_CLOSED_MS` would refuse anyway. That is the 30 FPS limit from
  `docs/00`, so the fix cannot be a threshold — and the improvement section
  proposes the one thing that would work, with the measurement behind it: the
  model's own `eyeBlinkLeft/Right` peaks at 0.552-0.687 on every one of the 56
  annotated blinks and never passes 0.322 anywhere else, a gap of +0.230 with
  no overlap, and holds 135 ms exactly where the EAR holds 34 ms. Two
  deviations worth carrying forward: the logic sits in
  `src/blinkdetect/evaluation.py` rather than in `tools/` (tests may not import
  `tools/`, and the two entry points must not be two implementations), and the
  reference annotation was made **frame by frame from contact sheets** rather
  than with the SPACE key, since a webcam session is the user's part — stated
  in the truth file and in the protocol instead of glossed over. **One of
  twelve matrix rows is measured; the other eleven are named as not measured.**
  1386 → 1625 tests.
- **2026-08-21 — Plan 09.** Eight parts become one deliverable, and the value
  of this pass was almost entirely in the seams rather than in the parts. All
  nine demos run green in both languages from one command
  (`scripts/run_all_steps.py`), each judged on its **output** and not only on
  its exit code, with the expectations named as `i18n` keys so the check
  follows `--lang`. The window is driven headless in a child process — the real
  `BlinkApp`, `mainloop()` swapped for an `update()` loop because that one
  returns — and it reproduces `step5_perclos.py` to the digit, **41 blinks and
  PERCLOS 16.4 %**, but only because the driver presses **Kalibrieren**;
  without it the same window reports **55 / 16.8 %**, which is equally correct
  and is what `docs/06`'s screenshot thresholds (0.151/0.198 against step5's
  0.157/0.201) had been silently showing all along. **The fresh-clone install
  was done for real, not asserted**: a tree containing exactly what `git` would
  ship, a new venv from `requirements.txt`, `pip install -e ".[dev]"`,
  `fetch_model.py`, then `step0_check.py` → `BEREIT` and `pytest` → **2090
  passed, 9 skipped** — the skips being precisely the clip-dependent tests,
  which is the evidence behind the README's claim that a clone without
  recordings still verifies itself. The six cross-cutting checks are now
  `tests/test_integration.py` rather than a checklist, and they parse the tree
  with `ast` instead of grepping it: the word *failed* appears in a dozen
  docstrings and in the key `csv.export_failed`, so a grep-based "no English
  sentence outside `i18n.py`" would have to be weakened until it caught
  nothing, while the parsed rule states itself exactly — *string literals that
  are neither docstrings nor message keys*. **`/code-review high` found one
  real defect and two holes in the harness written this session.** The defect
  is old and was carried into the new entry point: `Settings.load()` sat in
  front of the `except LocalizedError`, so a corrupted `config/settings.json`
  gave `python -m blinkdetect` (and therefore `step6_gui.py`) a traceback where
  `step1`…`step5` and `step7` all give the translated one-liner — reproduced by
  breaking the file, then fixed. The two holes were both silent passes: an
  expectation whose message has no literal piece of four characters was
  *skipped* rather than failed, and `check.ready` ("BEREIT") is a **substring**
  of `check.not_ready` ("NICHT BEREIT"), so step 0's output check contributed
  nothing beyond its exit code — now an empty expectation counts as unmet,
  `Step.forbid` names text that must not appear, and a table test proves at
  authoring time that every expectation can match. The unnamed-float rule was
  widened from function bodies to whole modules after the review noted that
  `LIMIT = 0.2 * SPAN` at module scope names `LIMIT` and leaves `0.2` exactly
  as anonymous as it would be inside a function. Two behaviour-preserving
  cleanups earned their place: `scripts/step6_gui.py` now delegates to
  `blinkdetect.__main__` instead of repeating its wiring, so the packaged and
  the `stepN` route cannot drift; and `BlinkApp` exposes `measuring` and
  `last_metrics` read-only, so the sweep drives the window without reaching
  into it. The delivery checklist in `docs/README.md` is filled in as it
  actually stands — **5 of 8 Aufgaben ✅, 3 ◑** — and the three partials share
  one cause: the near/far distance check, the Excel double-click and eleven of
  the twelve matrix rows need a webcam, a person in front of it, or an
  installed Excel. 1625 → 2099 tests.

- **2026-08-22 — Nachtrag zu Plan 09.** Two items that PLAN-09 had recorded as
  "needs a person" turned out to need only patience, and doing them changed the
  deliverable. **`recordings/dim.mp4` had been on disk since the 21st,
  unannotated** — 50.2 s that nobody had scored. It is annotated now, by the
  same headless contact-sheet method as the reference clip: 1502 frames on 26
  sheets, three spans re-checked at 3x, and six **full frames with the landmarks
  drawn on** to confirm the eye points still sit correctly on a blurrier
  recording — they do. Result: **F1 0.954, precision 0.969, recall 0.939, TP 31
  / FP 1 / FN 2**, and the protocol has two of twelve rows instead of one. The
  method is weaker than the reference clip's blind annotation and `docs/08`
  §1.5 says so in as many words. **The clip is not dim**, which is the finding
  of the session: mean brightness **145.9 against 143.9** for the normal clip,
  flat to two grey levels over 50 s, while sharpness drops **508 against 635**
  (−20 %). The camera answered the low light by lengthening the exposure rather
  than raising the gain — which is exactly what `docs/08` §5.3 had *predicted*
  and could not previously check. **The single false alarm is diagnosed rather
  than excused**: the open EAR falls **0.058 (−18 %)** after the calibration
  window, so `t_open` ends up 2.5 standard deviations under the open eye instead
  of six, and a squint (frames 646–651, iris never fully covered — adjudicated
  at 3x) crosses the band. That produced a new improvement, §5.6, and it is now
  the number two item in the README's hand-over list. **Excel was measured
  instead of assumed**: Excel 16.0 driven through COM automation, the grid read
  back. On this en-US machine `--dialect standard --lang en` gives **23 columns,
  a correct header and real numbers**; `excel_de` collapses to a single column
  because Excel splits on the system's `,`; and `standard` with `--lang de`
  keeps the columns but loses the umlauts to the ANSI code page, because
  `standard` is deliberately BOM-free for pandas. The German double-click stays
  unmeasurable here — it needs the OS locale changed, not a permission. Tests
  unchanged at 2099; sweep 9/9.

- **2026-10-01 — Plan 10.** Aufgaben 9 and 11 are in, and the rule that shaped
  the whole plan was "nothing in the eye path may move". The eye calibration
  became phase one of a four-phase `GuidedCalibrator` that feeds the old
  `Calibrator` the same samples and closes it off on the same frame, so the
  reference clip still calibrates to 0.2996 / 0.0801 and `step5` still reports
  41 blinks and 16.4 % — which only works because counting resumes after ten
  seconds while the mouth phases run on, and because `Metrics.calibrating`
  keeps its old meaning (eye phase) with the full sequence carried separately
  in `calibration_phase`; widening `calibrating` would have moved every
  evaluation's scoring span. Every threshold a decision is made on now lives in
  one frozen `ThresholdSet` pushed into the blink, yawn and head-drop machines
  from one place; overrides freeze the baseline tracker, a broken hysteresis is
  refused with a sentence, and a recalibration keeps typed values. The yaw and
  pitch signs were measured on a contact sheet of `headmove.mp4` and pinned by a
  test that decodes four frames — they agree with `pose.py`'s synthetic
  derivation. The fixed-vs-personal table is real but covers **one person**;
  a synthetic three-eye test shows the mechanism (narrow eye: fixed recall
  0.333, personal 1.000) and says it is evidence for the method only. One
  finding handed on: `headmove.mp4` produces three warned long closures during
  the head turns. 2387 → 2975 tests; sweep 11/11.

- **2026-10-01 — Plan 11.** The six-feature rule-based fatigue index uses the
  specified anchors and relative weights, timestamp-weighted validity windows,
  30 valid seconds of warm-up after eye calibration, availability/weight gates,
  four-point downward hysteresis and an immediate, transient RED override for
  the active long-closure warning. The scorer reads the existing Metrics;
  detectors are unchanged. The window displays the light, text level, integer
  index and six contribution bars. Its modal weight editor previews shares,
  rejects all-zero weights, resets defaults and persists through Settings.save;
  one deferred worker request rebuilds the scorer while retaining its windows.
  Nine CSV columns are appended (43 total); sidecars retain level changes and
  maximum. V2 truth round-trips interval events while v1 stays unchanged; L/Y/H
  toggle intervals, with unfinished EOF/save intervals rejected. Evaluation
  keeps the blink point matcher, uses greedy largest-overlap 1:1 interval
  matching, stores emission and first-warning times, and labels processing FPS
  separately from recording FPS. CSV/Markdown and the bilingual Pillow chart
  are tested; a populated German chart was visually checked. **Schema limit:**
  blink point truth has no true start/end pair, so its latency is relative to
  the marked point and after-end latency is blank, explicitly documented;
  interval events carry both. Every Verification command passed: **3385 tests**,
  **13/13 demos**, reference step5 **41 blinks / 16.4 % PERCLOS**, reference
  fatigue maximum **40.88** (yellow), slow_blink **66.67** (red). The reference's
  deliberate ~69/min rate saturates its rate component; no anchor was tuned.
  Step 13 writes CSV/PNG, lists **A, B, C, D, E** as missing and exits 0. README
  explains every weight and all seven combination problems in both languages;
  CHANGELOG v1.7 records the change. No live-camera claim or new recordings;
  those remain the user's manual check and PLAN-12. 2975 → 3385 tests.

- **2026-10-02 — Plan 12.** Completed robustness, system evaluation and hand-over on all 25 available recordings. Added 17 v2 annotation-review files using raw-eye candidate contact sheets, full-face overviews and interval-boundary sheets; fixed 10-Hz crops for dark/far dropouts. Script schedules were navigation only. The compressed `dark` eyes remain unscorable even with gamma 0.25: face detection 94.400%, bridge 1.333%, event scores blank, not fake zero-FP truth. `person2_normal` and `person3_normal` unavailable (1 person only); `two_people` not recorded. `closures` is 70 s, with six actual long closures instead of copying the five scripted ones. Old v1 event marks unchanged; handwritten numerical findings added.

  The 46-column robustness CSV has 25 rows: 4 reliable, 1 limited, 20 unreliable/unscorable under the prescribed bounds. Personal/fixed comparison has 48 rows over 24 scorable P1 clips: micro-F1 0.801→0.813 (+0.011), glasses_on 0.154→0.979 but E 0.927→0.789. No multi-person claim. Actual post-20-s speech/laughter MAR 0.305/0.319 stays below 0.320/0.488; zero yawn FP there, one each from delayed calibration openings around 18–20 s. E head drops 1 TP/1 FN/0 FP; reading controls zero FP, first E gesture only 1.45 s, strong motion one FP. Weight 10 remains provisional. A/B violate green/at-most-yellow through false RED; C/E reach RED through closure override with max index 47.772/60.455; D's RED accompanies false squint closures. Full A–E max/level times and 20 event rows, latency and processing FPS are bilingual in README; final E throughput 20.043 FPS versus 29.758 capture FPS under load, not a real-time guarantee.

  All five verification commands passed: main pytest **3502 passed** (final full rerun 416.17 s), full sweep **14/14** (4380 s, GUI 65.0 s, step8 1471.7 s, step10 1569.4 s, step13 592.8 s), explicit step10 DE, step9 --compare DE and step13 DE. Full-directory verification ceilings 8/10/13 are 2400 s rather than 600 s for this inventory; no detector timing changes. Fresh local no-hardlink clone, independent venv, pip requirements/editable-dev installation, independently fetched SHA-checked model and step0 BEREIT performed for real; current files overlaid without private recordings before **3490 passed, 12 recording-dependent skips**. Its consented sample export reproduced 200 rows/seven blinks.

  Manual high-depth review since v1.5-equivalent `5cd492c` substitutes for unavailable `/code-review high`. Defect fixed: clearing one manual eye override could invert T_CLOSE/T_OPEN to 0.400/0.210; a 200 ms closure at 30 FPS changed from one blink with valid 0.400/0.500 to zero. Reset now refuses inversion, recalibration releases both halves atomically, regression tests cover both directions and unchanged pipeline state. Calibration timing, pose/squint alarms and reference bias/classification remain deferred with measured reasons; no thresholds tuned. PyInstaller 6.22.2 rebuilt, bundled fatigue/head_posture/thresholds/yawn verified, actual EXE launched headlessly with --source and clean exit 0; no live-camera inference claim.

  README and CHANGELOG updated in both languages, CLAUDE updated to 14 tasks and fatigue rules, context only receives the docs-folder contradiction note. Both 71-field Settings tables are AST-enforced. User consent allows only `examples/sample_clip.mp4` (6.746 s, 1,046,254 bytes), generated 200-row/43-column CSV, event CSV and sidecar; chart copied and visually checked. Generated data/review helpers and remaining face videos stay ignored. Definition of Done fully checked; completed commit and annotated v2.0 tag, no push.
