# PLAN-10 — Personal calibration, long closures and head posture

> Aufgaben **9** (personenbezogene Kalibrierung) and **11** (längeres
> Augenschließen und Kopfhaltung).
> Prerequisite: v1.5 committed (yawn detection exists), `pytest` green at 2387.
> Read `plans/00-CONTEXT.md`, then `CLAUDE.md`, then this file.
> **`CLAUDE.md` wins where the two disagree** — in particular there is no
> `docs/` folder any more; the Aufgabe write-up goes into `README.md`
> (bilingual) and `CHANGELOG.md`.

## Objective

Today the eye thresholds are personal but the mouth threshold is a constant
(`YawnSettings.mar_threshold = 0.32`), calibration only starts when somebody
presses **Kalibrieren**, the thresholds are invisible in the window, a long
closure is only a counter, and the head pose is used for nothing except a
validity gate. After this plan:

1. Every session starts with a **guided calibration** — eyes, closed mouth,
   open mouth, neutral head pose — and derives every threshold from it.
2. The derived thresholds are **shown in the window and can be overridden by
   hand**, one by one, and reset back to automatic.
3. A **long closure** is an event with start time, duration and a running
   count, and a **warning** fires while an eye stays closed longer than an
   adjustable limit.
4. The head posture is **classified** (straight / turned left / turned right /
   tilted down / tilted up) relative to the person's own neutral pose, and a
   **sustained head drop** is counted as an event.
5. A tool compares **fixed against personal thresholds** on every annotated
   recording and writes the result as CSV.

## Scope

### Deliver

| File | Purpose |
|---|---|
| `src/blinkdetect/calibration.py` | extended: guided phases, `MouthThresholds`, `NeutralPose`, `PersonalCalibration` |
| `src/blinkdetect/head_posture.py` | **new**: `HeadPosture` enum, `PostureClassifier`, `HeadDropDetector`, `HeadDropEvent` |
| `src/blinkdetect/thresholds.py` | **new**: `ThresholdSet` (auto value + optional manual override per threshold) |
| `src/blinkdetect/blink.py` | long-closure warning state, `closure_ms` of the closure in progress |
| `src/blinkdetect/yawn.py` | threshold comes from `ThresholdSet`, no longer read from settings directly |
| `src/blinkdetect/config.py` | new fields, see *Settings* |
| `src/blinkdetect/pipeline.py` | new `Metrics` fields (appended with defaults, as the mouth fields were) |
| `src/blinkdetect/recorder.py` | new CSV columns; head-drop and yawn rows in the event CSV; overrides in `_meta.json` |
| `src/blinkdetect/worker.py` | deferred requests `set_override(name, value)` / `clear_override(name)` |
| `src/blinkdetect/ui/app.py`, `ui/presenter.py`, `ui/widgets.py` | calibration prompts, threshold panel, posture + warning display |
| `src/blinkdetect/i18n.py` | every new sentence, `de` + `en` |
| `src/blinkdetect/evaluation.py` | `compare_thresholds()` — fixed vs personal on annotated clips |
| `scripts/step9_calibration.py` | Aufgabe 9 demo |
| `scripts/step11_features.py` | Aufgabe 11 demo |
| `scripts/run_all_steps.py` | both new steps added, with output checks |
| `tests/test_head_posture.py`, `tests/test_thresholds.py`, extended `test_calibration.py`, `test_blink.py`, `test_yawn.py`, `test_pipeline.py`, `test_recorder.py`, `test_evaluation.py`, `test_app_smoke.py` | see *Tests* |

### Do NOT do in this plan

- No fatigue index, no traffic light — that is PLAN-11.
- No new recordings and no robustness write-up — that is PLAN-12. Work with
  the nine clips in `recordings/` and synthetic signals.
- Do not change the blink FSM's timing constants or the hysteresis formula.
- Do not gate the yawn detector on pose (CLAUDE.md rule 10 stands).
- Do not let the baseline tracker touch PERCLOS (CLAUDE.md rule 9 stands).

---

## Specification

### 1. Guided calibration (Aufgabe 9)

The existing eye calibration (10 s of open eyes with natural blinks, modes
split by Otsu) is kept **unchanged** and becomes phase 1 of four:

| Phase | Duration setting | Prompt key | Collected |
|---|---|---|---|
| `EYES` | `signal.calibration_seconds` (10 s) | `calibration.phase.eyes` — look at the screen, blink normally | EAR samples (existing), yaw/pitch samples |
| `MOUTH_CLOSED` | `calibration.mouth_closed_s` (3 s) | `calibration.phase.mouth_closed` — relax, mouth closed | MAR samples |
| `MOUTH_OPEN` | `calibration.mouth_open_s` (3 s) | `calibration.phase.mouth_open` — open the mouth wide, as for a yawn | MAR samples |
| `DONE` | — | `calibration.done` | — |

Between phases there is a `calibration.phase_gap_s` (1.0 s) gap whose samples
are discarded: the person needs time to read the prompt and move.

**Mouth thresholds.** `MouthThresholds.from_samples(closed, open)`:

- `mar_closed` = median of the `MOUTH_CLOSED` samples,
- `mar_open` = 90th percentile of the `MOUTH_OPEN` samples (the widest part of
  a deliberate opening, not its ramp),
- `yawn_threshold = mar_closed + calibration.yawn_factor * (mar_open - mar_closed)`,
  `yawn_factor = 0.6`.
- Guard: if `mar_open - mar_closed < calibration.min_mouth_separation` (0.15)
  the mouth calibration is refused with `calibration.mouth_insufficient`, and
  the fixed `YawnSettings.mar_threshold` (0.32) is used — the same shape as the
  eye calibration's literature fallback. Record which one is active.

Interpretation to state in the README: the Aufgabe asks for "normal
geöffneter Mund". A normally opened mouth (speaking) must **not** be a yawn, so
the calibration asks for the wide opening a yawn has and puts the threshold
at 60 % of the way there. Whether speech stays below it is measured in
PLAN-12 on the `talking`/`laughing` recordings — until then, say so.

**Neutral pose.** `NeutralPose` = median yaw and median pitch over the `EYES`
phase. Posture classification (§3) is relative to it, because people sit
at different heights relative to the camera. If fewer than 50 % of `EYES`
frames have a pose, the neutral pose is `(0, 0)` and flagged as fallback.

**At program start.** New setting `ui.calibrate_on_start = True`: the GUI arms
a calibration on the first frame of every Start, without a button press. The
**Kalibrieren** button stays and restarts the whole guided sequence.
`step9_calibration.py` and `step11_features.py` calibrate by default
(`--no-calibrate` to skip, as in the existing steps). A clip that has no
mouth phases simply fails the mouth guard and falls back — that is expected
for the nine existing recordings and must be reported, not crash.

`PersonalCalibration` is the frozen result: `eyes: Thresholds`,
`mouth: MouthThresholds | None`, `neutral: NeutralPose`, plus
`eyes_fallback`, `mouth_fallback`, `pose_fallback` booleans.

### 2. Threshold panel with manual override (Aufgabe 9)

`thresholds.ThresholdSet` is a frozen mapping from a `ThresholdName` enum to
`(auto: float, manual: float | None)`. `value(name)` returns `manual` if set,
otherwise `auto`. The editable names:

| Name | Auto source | Used by |
|---|---|---|
| `T_CLOSE` | `Thresholds.t_close` (tracked baseline) | blink FSM |
| `T_OPEN` | `Thresholds.t_open` (tracked baseline) | blink FSM |
| `PERCLOS_CLOSED` | `Thresholds.perclos_closed` | PERCLOS |
| `YAWN_MAR` | `MouthThresholds.yawn_threshold` or the fixed 0.32 | yawn FSM |
| `LONG_CLOSURE_WARN_MS` | setting | warning (§4) |
| `HEAD_DROP_DEG` | setting | head-drop detector (§3) |

Rules:

- A manual value **freezes** that threshold: the `BaselineTracker` may no
  longer move `T_CLOSE`/`T_OPEN` while either is overridden. A person who
  typed a number expects to see that number.
- `T_OPEN` must stay `> T_CLOSE`; an override that violates hysteresis is
  refused with a translated warning, not clamped silently.
- A new calibration **keeps** manual values and replaces only the auto values;
  the panel shows both so the difference is visible.
- Overrides are not written to `settings.json` (they belong to one person in
  one session) but are recorded in `_meta.json` with the auto value next to
  them.

GUI: a `ttk.LabelFrame` "Grenzwerte / Thresholds" with one row per name:
label, auto value (read-only, three decimals for EAR, integers for ms/deg),
a `ttk.Spinbox` for the manual value, and a "↺ auto" button. A small tag
per row shows `auto` / `manuell` / `Literatur` (fallback). Changes go through
`worker.set_override()` as deferred requests under the existing lock — the
pipeline is still touched by one thread only.

### 3. Head posture and head drop (Aufgabe 11b)

`head_posture.PostureClassifier(settings: PostureSettings)`,
`update(pose: HeadPose | None, neutral: NeutralPose) -> HeadPosture`:

- `dyaw = yaw - neutral.yaw`, `dpitch = pitch - neutral.pitch`.
- `TURNED_LEFT` / `TURNED_RIGHT` when `|dyaw| >= turn_deg` (15°),
  `TILTED_DOWN` / `TILTED_UP` when `|dpitch| >= tilt_deg` (12°),
  otherwise `STRAIGHT`. If both apply, the larger of `|dyaw|/turn_deg` and
  `|dpitch|/tilt_deg` wins.
- Hysteresis: leaving a non-straight class needs the deviation to fall below
  the threshold minus `hysteresis_deg` (3°).
- `None` pose → `HeadPosture.UNKNOWN`.
- **Left/right are anatomical** (the person's left), like the eye labels.
  The sign of yaw for "person turns to their left" must be **measured** on
  `recordings/headmove.mp4` (contact sheet of the extreme frames), pinned by a
  test, and noted in the `head_posture.py` docstring. Same for the sign of
  pitch for "down". Do not assume either.

`HeadDropDetector(settings)`, `update(posture, dpitch, timestamp) -> HeadDropEvent | None`:

- A drop starts when `dpitch` is downward beyond `HEAD_DROP_DEG` (default
  `head_drop_deg = 15.0`) and is **counted once, at its end**, if it lasted
  at least `head_drop_min_ms` (2000). Shorter dips (glancing at the keyboard)
  are not events. The end needs `head_drop_release_ms` (300) above the
  threshold, mirroring the yawn machine.
- Not pose-gated (the pose gate would invalidate exactly these frames), but a
  lost face > `blink.gap_bridge_ms` **interrupts** the drop without counting
  it.
- `HeadDropEvent(start, end, duration_ms, max_pitch_deg)`.

Metrics additions: `posture: HeadPosture`, `head_drop_active: bool`,
`head_drop_count: int`, `head_drop_event: HeadDropEvent | None`,
`dyaw`, `dpitch`.

The Aufgabe asks to **investigate** whether a sustained head drop is a usable
fatigue feature. In this plan: implement it, and write down in the
`head_posture.py` docstring and the README the argument for and against
(nodding off vs reading, phone, keyboard; pose gate interaction). The
measurement is PLAN-12's.

### 4. Long closures (Aufgabe 11a)

The blink FSM already classifies a closure `> max_blink_ms` (500) as a long
closure and counts it once. Add:

- `BlinkDetector.closure_ms` of the closure in progress is exposed in
  `Metrics.closure_ms` (0.0 when open).
- `Metrics.long_closure_warning: bool` — true while `closure_ms >=
  LONG_CLOSURE_WARN_MS` (default setting `blink.long_closure_warn_ms =
  1000.0`, editable in the panel). It fires **during** the closure, not at the
  reopen: a warning that arrives when the eyes are open again is useless.
- `Metrics.last_long_closure: BlinkEvent | None` and the existing
  `long_closure_count`.
- The event CSV (`<name>_blinks.csv` — rename the *display* concept to
  "events" but keep the file name for compatibility) gains yawn and head-drop
  rows via its existing `type` column: `blink`, `long_closure`, `yawn`,
  `head_drop`, each with ISO start time, duration and, for long closures,
  whether the warning was reached.
- A status line `status.long_closure_warning` with the running duration, at
  the priority just below "no face".

Two thresholds, deliberately separate: `max_blink_ms` (500) decides what is
**classified** as a long closure; `long_closure_warn_ms` (1000) decides when
the **warning** fires. Say why in the README: the first is physiology, the
second is a user choice.

### 5. Fixed vs personal thresholds (Aufgabe 9, Ergebnis)

`evaluation.compare_thresholds(clips) -> list[ComparisonRow]` runs every
annotated clip twice:

- **fixed**: `Thresholds.fallback()` (literature EAR) for the whole clip, no
  calibration, no baseline tracking;
- **personal**: guided calibration on the clip's first seconds, tracking on.

Both scored with the existing matcher over the same post-calibration span
(cut the calibration window out of **both**, or the comparison favours
fixed). Row: clip, condition, person (from `truth.json` field `person`,
default `"P1"`), mode, TP, FP, FN, precision, recall, F1.

Output `data/threshold_comparison.csv` via `recorder.write_table` and a
markdown table printed by `step9_calibration.py --compare`.

**Honesty rule**: all nine existing clips show **one person**. The table must
carry a `persons` count, and the README must say that "different persons" is
not yet shown until PLAN-12 adds `person2_*`/`person3_*`. A synthetic test
(§Tests) demonstrates the mechanism with three simulated eye shapes; that is
evidence for the method, not for real people.

### Settings

Append with defaults (old `settings.json` files must still load):

```
calibration.mouth_closed_s = 3.0
calibration.mouth_open_s = 3.0
calibration.phase_gap_s = 1.0
calibration.yawn_factor = 0.6
calibration.min_mouth_separation = 0.15
posture.turn_deg = 15.0
posture.tilt_deg = 12.0
posture.hysteresis_deg = 3.0
posture.head_drop_deg = 15.0
posture.head_drop_min_ms = 2000.0
posture.head_drop_release_ms = 300.0
blink.long_closure_warn_ms = 1000.0
ui.calibrate_on_start = True
```

Each new constant gets a docstring saying where its value comes from
(literature, measurement, or "initial choice, measured in PLAN-12"). The
`test_integration.py` rules (no unnamed float, no setting in frames) apply.

### Demos

- `scripts/step9_calibration.py --source <clip> [--compare] [--lang de|en]`:
  runs the guided calibration on the clip and prints every derived threshold
  with its source (auto / fallback); `--compare` prints the fixed-vs-personal
  table for all annotated clips.
- `scripts/step11_features.py --source <clip> [--lang de|en]`: plays the clip
  with posture, closure timer, warning and head-drop count in the HUD; prints
  a summary: long closures (count, each with time and duration), warnings,
  head drops, posture time shares.

Both wiring only, `enable_utf8_output()`, `--source`, `--lang`, translated.

---

## Tests

- `test_calibration.py`: synthetic MAR phases → exact `mar_closed`,
  `mar_open`, threshold; separation guard → fallback; gap samples discarded;
  neutral pose median; <50 % pose → fallback; eye phase results identical to
  before on the reference clip (regression: **open 0.299 / closed 0.080**).
- `test_thresholds.py`: override wins; clear restores auto; override freezes
  the baseline tracker; `T_OPEN <= T_CLOSE` refused; recalibration keeps
  manual values.
- `test_head_posture.py`: each of the five classes from synthetic angles;
  relative to a non-zero neutral pose; hysteresis (no chatter at 15°±1°);
  combined yaw+pitch picks the larger; head drop of 2.5 s counted once at the
  end; 1.5 s not counted; face loss interrupts; sign convention pinned on
  `headmove.mp4` (skip if the clip is absent).
- `test_blink.py`: warning true from 1000 ms of a 3 s closure until reopen,
  never during a 400 ms blink; 3 s closure still counted once and not as a
  blink (existing rule).
- `test_yawn.py`: detector uses the override when set.
- `test_evaluation.py`: `compare_thresholds` on three synthetic "persons"
  (open EAR 0.22 / 0.30 / 0.36, same closed shape): the fixed threshold must
  lose recall on the narrow eye or gain FP on the wide one, the personal one
  must not — the test asserts the direction, not a magic number.
- `test_recorder.py`: new columns present in both languages; yawn/head-drop
  rows in the event file; overrides in `_meta.json`.
- `test_app_smoke.py`: panel shows six rows; typing a value sends one
  override request; "auto" clears it.
- `test_i18n.py` and `test_integration.py` stay green unchanged.

## Verification

```bash
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe scripts/step9_calibration.py --source recordings/reference_normal.mp4 --lang de
.venv/Scripts/python.exe scripts/step9_calibration.py --compare --lang en
.venv/Scripts/python.exe scripts/step11_features.py --source recordings/headmove.mp4 --lang de
.venv/Scripts/python.exe scripts/step11_features.py --source recordings/slow_blink.mp4 --lang en
.venv/Scripts/python.exe scripts/run_all_steps.py
```

Expected: reference clip still gives **41 blinks, PERCLOS 16.4 %** through
step5 (nothing in the eye path may move); the mouth guard falls back on every
old clip and says so; `slow_blink.mp4` shows long closures with times; the
sweep is green with the two new steps.

## Manual verification by the user

```bash
.venv/Scripts/python.exe -m blinkdetect
```

Ask the user to report:

1. Did the guided calibration start by itself, and were the three prompts
   readable and long enough?
2. The six values in the threshold panel, and whether `YAWN_MAR` says `auto`.
3. Close the eyes for ~3 s: did the warning appear at about 1 s, and was one
   long closure counted after reopening?
4. Turn left, right, look down, up: did the posture label follow, with the
   correct side?
5. Let the head sink for ~3 s: was one head drop counted?
6. Type a manual `T_CLOSE` a bit lower: does the tag say `manuell`, and does
   "↺ auto" restore it?

## Documentation

README, German section first, English after `---`:

- **Kalibrierung** — the four phases, the formulas, the guards and fallbacks,
  auto vs manual, and the fixed-vs-personal table with its one-person caveat.
- **Längeres Augenschließen** — classification vs warning threshold.
- **Kopfhaltung** — five classes, neutral pose, anatomical sides, head drop
  and the open question PLAN-12 answers.
- Parameter table rows for every new setting.

CHANGELOG: section **v1.6**, both languages, with the test count.

## Definition of Done

- [ ] `pytest` green; count recorded.
- [ ] Reference clip unchanged: 41 blinks, PERCLOS 16.4 % (step5).
- [ ] Yaw and pitch sign conventions measured on `headmove.mp4` and pinned.
- [ ] `step9_calibration.py` and `step11_features.py` run in both languages
      and are part of `run_all_steps.py` with output checks.
- [ ] `data/threshold_comparison.csv` produced; README states the person count.
- [ ] Threshold panel works headless in the smoke test.
- [ ] README and CHANGELOG updated in both languages.
- [ ] `plans/README.md` row 10 ✅, progress-log entry written.

## On completion

```
git add -A && git commit -m "PLAN-10: guided calibration, threshold panel, long closures and head posture

Four-phase calibration derives eye, mouth and neutral-pose thresholds; the
window shows every threshold with a manual override. Long closures carry
time, duration and a live warning; head posture is classified relative to the
neutral pose and a sustained head drop is counted once.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
