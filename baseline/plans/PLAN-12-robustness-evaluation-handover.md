# PLAN-12 — Robustness study, system evaluation and hand-over

> Aufgaben **10** (Robustheit), the **measurements** of **13** (Evaluierung)
> and **14** (Abschluss und Dokumentation), plus the measured answers PLAN-10
> left open (different persons, head drop as a feature, yawn threshold vs
> speech).
> Prerequisite: PLAN-11 complete and committed, **and the recordings listed
> in the appendix exist in `recordings/`**. Check that first; if clips are
> missing, run the plan on what exists and list the gaps — never invent a
> row.
> Read `plans/00-CONTEXT.md`, then `CLAUDE.md`, then this file. `CLAUDE.md`
> wins; there is no `docs/` folder.

## Objective

Measure the finished system instead of arguing about it, write down where it
works and where it does not, and leave the repository in a state where
another person can install, run and extend it without help.

This plan writes **little new code**. Its output is measurements, tables and
documentation. Every number in the README must be reproducible by one command.

## Scope

### Deliver

| File | Purpose |
|---|---|
| `recordings/*.truth.json` | v2 annotations for every new clip |
| `src/blinkdetect/evaluation.py` | robustness columns (see Part 1), if not already produced by PLAN-11 |
| `tools/run_matrix.py` | extended `PLANNED_CONDITIONS`, new columns |
| `scripts/step10_robustness.py` | Aufgabe 10 demo — wrapper around the matrix |
| `data/robustness.csv`, `data/threshold_comparison.csv`, `data/evaluation.csv`, `data/evaluation.png` | generated, not versioned |
| `examples/` | **new, versioned**: sample CSV output and how to get a sample clip (Part 4) |
| `README.md` | robustness overview, evaluation results, full hand-over sections |
| `CHANGELOG.md` | v2.0 |
| `CLAUDE.md` | module map and "8 Aufgaben" → 14, new modules and rules |
| `.gitignore` | exempt `examples/*.csv` / `examples/*.json` |
| `tests/test_readme.py` | **new**: the README parameter table covers every `Settings` field |

### Do NOT do in this plan

- No new features and no threshold tuning to make a table look better. A
  weak row is a finding; write down why, and put the fix under *Vorschläge*.
- Exception: a **defect** found by a measurement (a crash, a wrong sign, a
  double count) is fixed, with a regression test, and named in the CHANGELOG.
- Do not version any video of a person without the user's explicit yes
  (Part 4).

---

## Part 0 — Inventory

List `recordings/`, compare against the appendix, and print which clips and
which truth files are missing. Annotate every new clip (v2) before measuring
anything: the user with `tools/annotate.py`, or headless by contact sheet as
for the reference clip — name the method in `annotator_note`.

## Part 1 — Robustness study (Aufgabe 10)

Extend `PLANNED_CONDITIONS` to the full list in the appendix. For **every**
clip, one row in `data/robustness.csv` with exactly the questions the
Aufgabe asks:

| Column | How it is measured |
|---|---|
| face detection works | detection rate (% frames with a face), and bridged share |
| eye state works | EAR separation (open mode − closed mode) and spread while open; "yes" if separation ≥ `min_separation` and the spread is < 25 % of it |
| blinks correct | TP / FP / FN, recall, precision, F1 against the truth |
| yawns correct | TP / FP / FN against the truth (0 truth → FP only) |
| false alarms | FP blinks, FP long closures, FP yawns, FP head drops, time in RED on a clip where the person is alert |
| conspicuous values | automatic: max MAR, min EAR while open, pitch/yaw range, share of pose-invalid frames, max fatigue index; plus one free-text note per clip written by hand after looking at the numbers |

Then the **overview** the Aufgabe asks for — a table in the README with one
row per condition and a verdict:

- ✅ **zuverlässig** — F1 ≥ 0.90, no false yawn/long-closure/head-drop alarm,
- ◑ **eingeschränkt** — works with a named problem (e.g. blinks fine, pose
  gate drops 30 % of frames),
- ❌ **nicht zuverlässig** — F1 < 0.75 or a false alarm that would turn the
  light red.

The bounds are stated above the table. Each ◑/❌ row gets one sentence of
cause, taken from the conspicuous values, not guessed.

`scripts/step10_robustness.py [--dir] [--lang] [--dialect]` runs this and
prints the overview; it lists missing conditions and exits 0 when clips are
missing.

## Part 2 — Open questions from PLAN-10 and PLAN-11

Answer each with a number, in the README and the CHANGELOG:

1. **Fixed vs personal thresholds across persons.** Re-run
   `step9_calibration.py --compare` now that `person2_*` / `person3_*` exist.
   Report F1 per person and mode, and the difference. If only one extra
   person was available, say "2 persons" — do not call it a study.
2. **Yawn threshold vs speech and laughter.** Max MAR during `talking` and
   `laughing` against each person's calibrated `YAWN_MAR`; FP yawns on those
   clips. If speech crosses the threshold, record it as a limit and propose
   the fix (e.g. factor 0.7 or a minimum duration) under *Vorschläge*, do not
   silently change the default.
3. **Head drop as a fatigue feature.** Compare `seq_E_combined` (deliberate
   drops) against `gaze_down` and `talking` (reading-like head-down without
   fatigue): head-drop events, FP. Conclude in one paragraph whether the
   feature is usable, and whether its weight (10) should stay.
4. **Fatigue index on the sequences.** Max index and time per level for A–E.
   Expected: A green; B at most yellow; C and E red; D yellow or red. Report
   what happened, including when it did not match the expectation.

## Part 3 — System evaluation (Aufgabe 13)

Run `scripts/step13_evaluation.py` on `seq_A` … `seq_E`. The README section
**Evaluierung des Gesamtsystems** contains:

- the sequence definitions (appendix, table B),
- how the reference was marked (tool or contact sheet, by whom),
- the result table: per sequence × event type — korrekt erkannt,
  nicht erkannt, Fehlalarme, Erkennungsrate, precision, mean latency,
  processing FPS,
- the chart `data/evaluation.png` is regenerated by the command, and a copy
  is placed at `examples/evaluation.png` so the README can show it,
- a short reading of the numbers: what the latencies mean (blinks and yawns
  are reported at their end by design), where the misses come from.

## Part 4 — Hand-over (Aufgabe 14)

The README must let a stranger start and extend the project alone. Check each
item against the current README and fill only what is missing or stale:

| Item | Where / how |
|---|---|
| Installationsanleitung | clone → venv → `pip install -r requirements.txt` → `pip install -e ".[dev]"` → `scripts/fetch_model.py` → `step0_check.py`. **Perform it for real in a fresh directory**, as PLAN-09 did, and record the pytest count |
| Python-Pakete und Versionen | a table of the direct dependencies with the pinned versions from `requirements.txt` (opencv-python, mediapipe 0.10.35, numpy<2, Pillow, pygrabber, pytest) and **why** each pin exists |
| Programmstart | GUI (`python -m blinkdetect`, `--source`), the Windows package, and all step demos `step0`…`step13` in one table with a one-line purpose each |
| wichtigste Programmteile | the module map, updated with `thresholds.py`, `head_posture.py`, `fatigue.py`, and the data-flow diagram from `00-CONTEXT.md` §4 extended by the new stages |
| Parameter und Grenzwerte | **one table covering every field of `Settings`**: name, default, unit, meaning, source (literature / measured / choice). `tests/test_readme.py` parses `config.py` and fails if a field is missing from the table in either language |
| Beispieldateien für die Videoanalyse | see below |
| Beispiel einer CSV-Ausgabe | `examples/sample_session.csv`, `examples/sample_session_blinks.csv`, `examples/sample_session_meta.json`, generated by `step7_export.py` from a clip, cut to ~200 rows, plus a rendered excerpt (header + 3 rows) in the README |
| bekannte Probleme und Grenzen | existing *Bekannte Grenzen* plus everything Parts 1–3 found |
| Vorschläge | ranked, each tied to a measured weakness (e.g. blendshape fusion from PLAN-08, per-eye FSMs, learned weights once labelled drowsy data exists, personal blink-rate baseline) |

**Example video.** Recordings show a face and are not versioned. Ask the
user in chat whether **one short clip (≤ 10 s, ≤ 3 MB)** may be committed as
`examples/sample_clip.mp4`. If yes: cut it from `reference_normal.mp4` with
OpenCV, commit it, and make the README's examples use it. If no: the README
explains how to record one with `tools/record_clip.py` and every example
command uses `--source 0` or a placeholder path. Either way the examples
must work as written.

Update `CLAUDE.md`: 14 Aufgaben, step demos 0–13, module map rows for the new
modules, rules for the fatigue index (reads `Metrics` only; override rule;
unavailable features leave the denominator). Update `plans/00-CONTEXT.md`
only where it now contradicts the code (`docs/` note), nothing else.

## Part 5 — Final sweep

```bash
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe scripts/run_all_steps.py
.venv/Scripts/python.exe scripts/step10_robustness.py --lang de
.venv/Scripts/python.exe scripts/step9_calibration.py --compare --lang de
.venv/Scripts/python.exe scripts/step13_evaluation.py --lang de
```

Then `/code-review high` on the diff since v1.5; resolve or defer findings
with a reason. Rebuild the Windows package once (`packaging/blinkdetect.spec`)
and start it headless with `--source` to prove the new modules are bundled.

---

## Definition of Done

- [x] Every clip in the appendix present and annotated, or listed as missing
      in the README with the reason.
- [x] `data/robustness.csv` + overview table with verdicts and causes.
- [x] The four questions of Part 2 answered with numbers.
- [x] `data/evaluation.csv` + chart for A–E, table in README.
- [x] Fresh-directory install performed for real; count recorded.
- [x] README parameter table complete, enforced by `tests/test_readme.py`.
- [x] `examples/` with sample CSV output (and the clip if the user agreed).
- [x] README, CHANGELOG, CLAUDE.md updated in both languages where required.
- [x] `pytest` green, sweep green, Windows package starts.
- [x] `plans/README.md` row 12 ✅, progress-log entry written.

## On completion

```
git add -A && git commit -m "PLAN-12: robustness study, system evaluation and hand-over documentation

Robustness matrix over all recorded conditions with verdicts, fixed vs
personal thresholds across persons, evaluation of sequences A-E with
latency and throughput, and README sections that let a new developer
install, run and extend the prototype alone.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git tag -a v2.0 -m "Prototyp Müdigkeitserkennung - Abgabe Phase 2"
```

---

## Appendix — recordings the user makes

Record with:

```bash
.venv/Scripts/python.exe tools/record_clip.py <name> --seconds <n>
```

**Every clip starts with the guided calibration routine (≈ 20 s):** 10 s
looking at the screen and blinking normally, 1 s pause, 3 s mouth closed and
relaxed, 1 s pause, 3 s mouth opened wide as for a yawn, then the condition.
The `--seconds` values below include those 20 s. Sit at the usual distance
(~60 cm) unless the condition says otherwise.

### Table A — robustness conditions (Aufgabe 10)

Already present and reusable (no mouth phases, so mouth calibration falls
back — that is fine for eye rows): `reference_normal`, `dim`, `sidelight`,
`headmove`, `distance_150`, `glasses_on`, `glasses_off`, `slow_blink`,
`occlusion`.

| # | File name | Seconds | What to do after calibration |
|---|---|---|---|
| 1 | `dark` | 50 | room lights off, only the screen lit; blink normally. (`dim` turned out not to be dim) |
| 2 | `distance_40` | 50 | sit ~40 cm from the camera, blink normally |
| 3 | `distance_100` | 50 | sit ~100 cm away, blink normally |
| 4 | `headmove_strong` | 50 | turn and nod the head clearly and continuously, blink normally |
| 5 | `gaze_lr` | 50 | eyes only (head still): 5 s left, 5 s right, repeat |
| 6 | `gaze_ud` | 50 | eyes only: 5 s up, 5 s down (as if at the keyboard), repeat |
| 7 | `gaze_down` | 50 | read something on the desk for 20 s, head lowered like when reading |
| 8 | `talking` | 60 | talk continuously (read a text aloud) |
| 9 | `laughing` | 50 | laugh several times, naturally |
| 10 | `yawning` | 60 | yawn 3 times, ~10 s apart (a forced yawn is fine) |
| 11 | `closures` | 60 | 5 short closures (~0.5 s) and 5 long ones (~2 s), alternating, ~4 s apart |

### Table B — evaluation sequences (Aufgabe 13)

| Seq | File name | Seconds | Script |
|---|---|---|---|
| A | `seq_A_alert` | 80 | attentive, look around the screen normally, blink naturally |
| B | `seq_B_frequent_blinks` | 80 | blink clearly more often than normal (~1 per second) |
| C | `seq_C_long_closures` | 90 | 6 closures of 1.5–3 s, spaced ~10 s apart |
| D | `seq_D_yawns` | 110 | 4 yawns, ~20 s apart |
| E | `seq_E_combined` | 140 | mix: slow blinks, 2 long closures, 2 yawns, 2 head drops (let the head sink for ~3 s) |

### Table C — other persons (Aufgabe 9 comparison)

Only with each person's consent; the clips stay local and unversioned.

| File name | Seconds | What to do |
|---|---|---|
| `person2_normal` | 60 | calibration routine, then 40 s normal blinking |
| `person3_normal` | 60 | same, a third person; ideally one with glasses or a different eye shape |

**Total**: 18 clips, about 20 minutes of recording. After recording, run
`tools/annotate.py <clip>` for each (SPACE = blink, L = long closure start/end,
Y = yawn start/end, H = head drop start/end), or tell Claude to annotate them
headless.
