# PLAN-11 — Fatigue index, traffic light and the event evaluation harness

> Aufgabe **12** (gemeinsamer Müdigkeitsindex) and the **code** of Aufgabe
> **13** (Evaluierung des Gesamtsystems). The measurements of Aufgabe 13 need
> new recordings and are PLAN-12's.
> Prerequisite: PLAN-10 complete and committed.
> Read `plans/00-CONTEXT.md`, then `CLAUDE.md`, then this file. `CLAUDE.md`
> wins where they disagree; there is no `docs/` folder.

## Objective

Every feature now exists on its own: PERCLOS, blink rate, blink duration,
long closures, yawns, head posture and head drops. This plan combines them
for the first time into **one rule-based fatigue value from 0 to 100** with a
**traffic light**, makes the weighting configurable in the program, and
builds the harness that compares automatically detected events against
hand-marked reference events for **all** event types, not only blinks.

## Scope

### Deliver

| File | Purpose |
|---|---|
| `src/blinkdetect/fatigue.py` | **new**: `FatigueSettings` use, `FeatureWindow`, `FatigueScorer`, `FatigueResult`, `FatigueLevel` |
| `src/blinkdetect/config.py` | `FatigueSettings` (weights, anchors, windows, level bounds) |
| `src/blinkdetect/pipeline.py` | `Metrics.fatigue: FatigueResult` (appended with default) |
| `src/blinkdetect/recorder.py` | columns: index, level, the six sub-scores; level changes in `_meta.json` summary |
| `src/blinkdetect/ui/*` | traffic-light widget, index value, sub-score bars, weights dialog |
| `src/blinkdetect/i18n.py` | new keys, `de` + `en` |
| `src/blinkdetect/evaluation.py` | truth format v2, interval matching, latency, throughput, `EventEvaluation`, `write_evaluation_csv`, `render_summary_png` |
| `tools/annotate.py` | keys for long closure, yawn, head drop (interval marking) |
| `scripts/step12_fatigue.py` | Aufgabe 12 demo |
| `scripts/step13_evaluation.py` | Aufgabe 13 demo (runs on whatever `seq_*` clips exist) |
| `scripts/run_all_steps.py` | both added |
| `tests/test_fatigue.py`, extended `test_evaluation.py`, `test_pipeline.py`, `test_recorder.py`, `test_app_smoke.py`, `test_annotate.py` if present | see *Tests* |

### Do NOT do in this plan

- No machine learning, no fitted weights. The Aufgabe asks for a **simple
  rule-based** value first; say in the README that fitting weights needs
  labelled drowsy data this project does not have.
- No new runtime dependency — the summary chart is drawn with **Pillow**
  (already a dependency), not matplotlib.
- No recording, no annotation of new clips, no robustness write-up (PLAN-12).
- Do not change any detector. The index only **reads** `Metrics`.

---

## Specification

### 1. Features and sub-scores

Each feature is turned into a sub-score `s ∈ [0, 1]` by a linear ramp between
a **normal** anchor (score 0) and a **severe** anchor (score 1), clipped.
All anchors, windows and weights live in `FatigueSettings`, with a docstring
per value naming its source. Initial values:

| Feature | Measured over | normal → 0 | severe → 1 | Weight | Source of the anchors |
|---|---|---|---|---|---|
| PERCLOS (P80) | existing 60 s window | 0.075 | 0.15 | **30** | Wierwille / Dinges: 0.15 is the usual "drowsy" cut |
| Long closures | count in last 120 s | 0 | 3 | **20** | a closure > 500 ms is already abnormal; 3 in 2 min is unambiguous |
| Mean blink duration | blinks in last 60 s | 150 ms | 400 ms | **15** | alert 100–200 ms; drowsy blinks lengthen (Schleicher et al. 2008) |
| Yawns | count in last 300 s | 0 | 3 | **15** | yawns are rare, so the window must be long |
| Head drops | count in last 300 s | 0 | 2 | **10** | nodding off; weak alone because reading looks the same |
| Blink rate | existing per-minute rate | 20 /min | 35 /min | **10** | rises with fatigue but also with dry air, screens, talking |

**Weights are relative, not percentages that must sum to 100.** The index is

```
index = 100 * Σ w_i * s_i / Σ w_i        over the available features only
```

A feature is **unavailable** when its window has less than
`fatigue.min_feature_coverage` (0.5) valid time, or, for the blink features,
when fewer than `fatigue.min_blinks` (3) blinks were seen. Unavailable
features leave numerator **and** denominator (same principle as CLAUDE.md
rule 6). If the available weight is below `fatigue.min_weight_share` (0.5)
of the total, the index is `None` and shown as "—" with a warning, never a
number.

**Warm-up**: no index until `fatigue.warmup_s` (30 s) of valid time after
calibration. Before that, `FatigueLevel.UNKNOWN` and a status line.

**Override** — the one non-additive rule: while `Metrics.long_closure_warning`
is true (eyes closed ≥ the warning threshold right now), the level is **at
least RED**, whatever the average says. Averaging dilutes a single decisive
signal; a driver whose eyes are shut for 2 s is not "yellow" because they
did not yawn. Report it as `FatigueResult.override = "long_closure"` so the
CSV shows why the light is red.

### 2. Levels and traffic light

| Index | Level | Light | Meaning (i18n key) |
|---|---|---|---|
| 0–30 | `GREEN` | green | `fatigue.green` — keine auffälligen Müdigkeitsmerkmale |
| 31–60 | `YELLOW` | yellow | `fatigue.yellow` — erste bzw. zunehmende Müdigkeitsmerkmale |
| 61–100 | `RED` | red | `fatigue.red` — deutliche Müdigkeitsmerkmale |
| `None` | `UNKNOWN` | grey | `fatigue.unknown` |

Bounds `fatigue.yellow_from = 31`, `fatigue.red_from = 61` are settings.
**Hysteresis** `fatigue.level_hysteresis = 4` points: leaving a level
downwards needs the index 4 below its lower bound, so an index hovering at 30
does not flash green/yellow every frame. Raising a level is immediate.

`FatigueResult` (frozen): `index: float | None`, `level: FatigueLevel`,
`components: tuple[FeatureScore, ...]` (name, raw value, sub-score, weight,
available), `override: str | None`.

### 3. Configurable weights in the program

- Weights and anchors are in `settings.json` (`fatigue` section) — already
  "configurable", but the Aufgabe says *im Programm*.
- GUI: a **"Gewichtung…" / "Weights…"** button opens a modal dialog with one
  `ttk.Spinbox` (0–100, integer) per feature, a live preview of the resulting
  shares in %, "Standard" (reset to defaults) and "Speichern" (save to
  `settings.json` through `Settings.save()`). A weight of 0 switches a
  feature off. All-zero is refused with a translated message.
- The main window shows: big traffic light (Canvas circle), the index as an
  integer, and six small horizontal bars (sub-score × weight share) so the
  user can see **which** feature drives the value. The light's colours come
  from one palette constant; the level is also written as text, so colour is
  never the only carrier (accessibility).
- The change is sent to the worker as a deferred request; the scorer is
  rebuilt with the new settings, its windows kept.

### 4. Documenting the weighting (Aufgabe 12, Ergebnis)

README section **Müdigkeitsindex / Fatigue index**, both languages, must
contain:

1. The table above with the **reason** for every weight — PERCLOS highest
   because it is the only feature with a validated drowsiness literature;
   long closures next because they are the most direct sign; blink rate
   lowest because it has the most non-fatigue causes.
2. The **problems of combining**, each with what the implementation does
   about it or that it does nothing:
   - **Correlated features** — PERCLOS, long closures and blink duration all
     come from the same EAR signal, so one eye problem (glasses glare,
     squint) is counted three times. Their weights together are 65 of 100;
     say so.
   - **Different time scales** — PERCLOS reacts in seconds, yawns in minutes.
     The windows differ on purpose; the index therefore lags on some
     features.
   - **Missing features** — renormalisation over available weight hides that
     a feature is missing; the UI greys the bar and the coverage rule stops
     the index when too much is missing.
   - **Averaging dilutes** a single decisive sign → the long-closure override.
   - **Non-fatigue causes** — talking raises blink rate, reading lowers the
     head, laughing opens the mouth. Measured in PLAN-12.
   - **Personal baselines** — anchors are population values; only the eye
     and mouth thresholds are personal (PLAN-10). A per-person baseline for
     blink rate would need minutes of alert data first.
   - **No ground truth for "tired"** — the index is not validated; the
     disclaimer (not a medical device) applies.

The weight rationale is also in `fatigue.py`'s module docstring next to the
constants (CLAUDE.md: evidence lives next to the number).

### 5. Evaluation harness (code for Aufgabe 13)

**Truth format v2** (`recordings/<clip>.truth.json`), backwards compatible —
v1 files (a `blinks` list of timestamps) keep loading unchanged:

```json
{
  "version": 2,
  "clip": "seq_C_long_closures.mp4",
  "sequence": "C",
  "person": "P1",
  "fps": 29.7,
  "frame_count": 1800,
  "annotator_note": "...",
  "blinks": [1.20, 3.41],
  "long_closures": [[12.3, 14.9]],
  "yawns": [[40.1, 45.6]],
  "head_drops": [[70.0, 73.5]]
}
```

**Matching.** Blinks keep the existing point matcher. Interval events
(long closure, yawn, head drop) match one-to-one when the detected interval
**overlaps** the truth interval, extended by `evaluation.interval_tolerance_s`
(0.5 s) on both sides; greedy by largest overlap. Unmatched truth = FN,
unmatched detection = FP.

**Latency** per matched event = time the detector **reported** it minus the
true start. For blinks and yawns that is the emission frame (at the end, by
design — it includes the event's own duration; report it, and also report
`latency_after_end` = emission − true end, which is the processing delay).
For long closures also the **warning latency** = first frame with
`long_closure_warning` − true start (expected ≈ `long_closure_warn_ms`).

**Throughput.** Average **processing** rate in frames per second =
frames processed ÷ wall time of the run (`perf_counter`), measured while
decoding the file as fast as possible. Report it next to the clip's own
recording FPS; they are different quantities and the table must label them
so. The camera-bound live rate (29.7 FPS) comes from CLAUDE.md, not from
this number.

**Output.** `evaluation.run_event_evaluation(clips) -> list[EventEvaluation]`,
one row per clip × event type: sequence, clip, event type, truth count,
TP (korrekt erkannt), FN (nicht erkannt), FP (Fehlalarme), recall
(Erkennungsrate), precision, F1, mean/median latency, processing FPS, plus
the maximum fatigue index and the time spent in each level. Written with
`recorder.write_table` to `data/evaluation.csv` (dialect from `--dialect`,
headers from i18n).

**Summary.** `evaluation.markdown_summary()` for the README, and
`evaluation.render_summary_png(rows, path)` — a grouped bar chart (recall and
precision per sequence × event type) drawn with Pillow, labelled in the
chosen language, saved to `data/evaluation.png`.

**Annotation.** `tools/annotate.py` gains: `L` toggles a long-closure
interval, `Y` a yawn interval, `H` a head-drop interval (press at start, press
at end; an open interval at EOF is an error, not silently dropped); SPACE
stays a blink. Writes v2. Headless annotation by contact sheet (the method
used for the reference clip) remains allowed and must be named in
`annotator_note`.

### Demos

- `scripts/step12_fatigue.py --source <clip> [--lang] [--weights perclos=30,yawn=15,...]`:
  plays the clip with the traffic light in the HUD, then prints the time
  line of level changes, maximum index, and the final component table.
  `--weights` overrides for this run only (no save).
- `scripts/step13_evaluation.py [--dir recordings] [--lang] [--dialect]`:
  evaluates every `seq_*` clip with a v2 truth file, writes
  `data/evaluation.csv` and `data/evaluation.png`, prints the table, and
  **lists the sequences A–E still missing** (like `run_matrix` lists missing
  conditions). With no sequences present it exits 0 and says so — the sweep
  must stay green before PLAN-12.

---

## Tests

`tests/test_fatigue.py` — synthetic `Metrics` streams, no video:

- all features at normal anchors → index 0, GREEN; all at severe → 100, RED.
- a single feature at severe with default weights → exactly its weight share
  (PERCLOS alone = 30 → GREEN; PERCLOS + long closures = 50 → YELLOW).
- a feature below coverage is excluded from numerator and denominator.
- available weight < 50 % → `None`, UNKNOWN.
- warm-up: `None` before 30 s valid time.
- long-closure override → RED while the warning is true, falls back after.
- hysteresis: index oscillating 29↔32 changes level once, not per frame.
- weights all 0 → refused; weight 0 → feature ignored.
- time-weighted windows use `timestamp`, not frame count (12 vs 30 FPS
  streams of the same minute give the same index).

`tests/test_evaluation.py` additions:

- v1 truth still loads; v2 round-trips.
- interval matcher: overlap, tolerance edge, two detections for one truth
  (1 TP + 1 FP), one detection spanning two truths (1 TP + 1 FN).
- latency and latency-after-end on a synthetic stream with known delays.
- CSV in both languages and both dialects; PNG file created and non-empty.
- `step13` with an empty directory exits 0 and names A–E as missing.

Plus: pipeline carries `fatigue`; recorder columns; smoke test of the
weights dialog (change a weight → one request; save writes `settings.json`
in a temp dir); annotate key handling if it is tested today.

## Verification

```bash
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe scripts/step12_fatigue.py --source recordings/reference_normal.mp4 --lang de
.venv/Scripts/python.exe scripts/step12_fatigue.py --source recordings/slow_blink.mp4 --lang en
.venv/Scripts/python.exe scripts/step13_evaluation.py --lang de
.venv/Scripts/python.exe scripts/run_all_steps.py
```

Expected: the reference clip blinks at ~69/min on purpose (see PLAN-04 note),
so its blink-rate sub-score is high — state it, do not tune the anchor to
hide it. `slow_blink.mp4` must reach a higher index than the reference clip.
Step 13 reports the missing sequences and exits 0.

## Manual verification by the user

```bash
.venv/Scripts/python.exe -m blinkdetect
```

Ask the user:

1. Sitting normally for one minute: which colour, which index?
2. Eyes closed for 2 s: did the light go red immediately and come back?
3. Open "Gewichtung…", set PERCLOS to 0, save: did the bars and the index
   change, and is the value still there after a restart?

## Documentation

README (both languages): **Müdigkeitsindex** as specified in §4, the
traffic-light table, how to change the weights; **Evaluierung** — the truth
format v2, how to annotate, how to run step 13 (results follow in PLAN-12).
CHANGELOG **v1.7**.

## Definition of Done

- [x] `pytest` green; count recorded: **3385 passed**.
- [x] Index, level, override and sub-scores in `Metrics`, CSV and window.
- [x] Weights editable in the window and saved to `settings.json`.
- [x] Weight rationale and combination problems written in README and in
      `fatigue.py`.
- [x] Truth v2 + interval matcher + latency + throughput + CSV + PNG, tested.
- [x] `step12` and `step13` in `run_all_steps.py` with output checks: **13/13**.
- [x] Reference clip still 41 blinks / PERCLOS 16.4 % through step5.
- [x] `plans/README.md` row 11 ✅, progress-log entry written.

Verified 2026-10-01: every Verification command exits 0. Reference fatigue
maximum 40.88 (yellow), slow_blink 66.67 (red). Step 13 explicitly lists missing
A–E sequences and writes the empty CSV/PNG. Blink truth contains points, not
endpoints: blink latency uses the marked point, and latency-after-end is absent
rather than inferred from the detector; interval events have both latencies.
This schema limitation is documented in README, CHANGELOG and script output.
Live-camera manual verification remains the user's separate check above.

## On completion

```
git add -A && git commit -m "PLAN-11: fatigue index with traffic light and event evaluation harness

Rule-based 0-100 index over six features with configurable weights, level
hysteresis and a long-closure override. Truth format v2 with interval events,
latency and throughput, evaluation CSV and a Pillow summary chart.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
