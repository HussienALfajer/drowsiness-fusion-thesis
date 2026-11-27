# PLAN-08 — Testing, ground truth and evaluation

> **Aufgabe 8** — Test durchführen.
> Prerequisite: PLAN-07 complete and committed.
> Read `plans/00-CONTEXT.md`, then `CLAUDE.md`, then this file.

## Objective

Most submissions answer this Aufgabe with impressions: "detection was stable",
"a few false positives". This plan replaces impressions with **numbers**. The
tooling built here lets any claim in the test protocol be reproduced by
re-running one command against a recorded clip — which is the difference
between a demo and an engineering result.

## Scope

### Deliver

| File | Purpose |
|---|---|
| `tools/annotate.py` | manual ground-truth marking on a recorded clip |
| `tools/evaluate.py` | detected vs. ground truth → TP/FP/FN, precision, recall, F1 |
| `tools/run_matrix.py` | batch-evaluates every clip and emits the protocol table |
| `scripts/step8_eval.py` | thin wrapper so Aufgabe 8 has its own entry point |
| `tests/test_evaluate.py` | tests for the matching algorithm itself |
| `docs/08_testprotokoll.md` | bilingual protocol, filled with real results |
| `docs/testprotokoll.csv` | the results table, committed |

### Do NOT do in this plan

- Do not change detection behaviour to make numbers look better. If the
  evaluation exposes a weakness, record it in the protocol's improvement
  section — that section is a graded part of the Aufgabe.
- No new runtime dependencies. Charts, if any, use matplotlib, which is already
  present as a MediaPipe dependency, and only in `tools/`.

---

## Specification

### `tools/annotate.py`

```
.venv/Scripts/python.exe tools/annotate.py recordings/<clip>.mp4
```

Plays the clip in an OpenCV window. The operator presses **SPACE** at each
blink they see. Requirements:

- Records the **video timestamp** (`frame_index / fps`), not wall-clock time,
  so annotations stay valid on replay at any speed.
- `←` / `→` step one frame, `SPACE` marks, `BACKSPACE` removes the last mark,
  `p` pauses, `q` saves and quits.
- A visible marker list and the running count on screen.
- Writes `recordings/<clip>.truth.json`:
  `{"clip": …, "fps": …, "frame_count": …, "blinks": [t1, t2, …], "annotated_at": …, "annotator_note": …}`
- Re-running on an already-annotated clip loads the existing marks for
  correction rather than overwriting them blindly.

Annotating in slow motion is easier and more accurate — support `--speed 0.5`.

### `tools/evaluate.py`

```
.venv/Scripts/python.exe tools/evaluate.py recordings/<clip>.mp4 [--tolerance 0.3]
```

Runs the full pipeline over the clip, loads the `.truth.json`, and matches.

**Matching algorithm — implement exactly this, it is what the tests cover:**

Greedy nearest-neighbour with a tolerance window (default ±300 ms):

1. Sort both lists by time.
2. For each ground-truth blink, find unmatched detections within the tolerance.
3. Pair with the nearest one; mark both consumed.
4. Leftover detections → **false positives**. Leftover truth → **false negatives**.

Each ground-truth blink can match at most one detection and vice versa. Compare
detection times at the *midpoint* of the closure, which is what a human marks.

Reported metrics:

| Metric | Definition |
|---|---|
| TP / FP / FN | from the matching above |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | harmonic mean |
| Count error | detected − truth, absolute and percent |
| Mean timing offset | mean and std of (detected − truth) for TPs |
| Detection rate | percentage of frames with a face |
| EAR stability | std of EAR during open phases |
| Mean FPS | measured over the clip |
| PERCLOS | final value over the clip |

Output: a human-readable block plus `--json` for machine consumption.

### `tools/run_matrix.py`

Runs `evaluate.py` over every clip in `recordings/` that has a `.truth.json`,
and writes `docs/testprotokoll.csv` with one row per condition, plus a Markdown
table printed to stdout for pasting into the protocol. Clips are named by
condition (`normal`, `dim`, `sidelight`, `headmove`, `distance_40`, …) and the
name becomes the row label.

### The test matrix

The Aufgabe names the conditions. The user records one clip per row:

| Clip name | Condition | What it stresses |
|---|---|---|
| `normal` | normal indoor light, 70 cm, still | baseline |
| `dim` | dim light | exposure time, FPS drop, landmark noise |
| `sidelight` | light from one side | left/right EAR asymmetry |
| `headmove` | continuous head movement | pose gate, EAR projection |
| `distance_40` | ~40 cm | landmark precision when close |
| `distance_100` | ~100 cm | landmark precision when far |
| `distance_150` | ~150 cm | detection limit |
| `glasses_on` | with glasses | reflections, landmark jitter |
| `glasses_off` | without glasses | comparison baseline |
| `slow_blink` | deliberately slow blinks | `MAX_BLINK_MS` boundary |
| `occlusion` | hand partly covering the face | detection loss, gap bridging |
| `two_people` | second person in frame | largest-face selection |

Every clip is 45–60 s. `distance_*` clips serve the EAR-vs-distance claim from
PLAN-03 as well.

For each row the protocol must answer the six questions from the Aufgabe:
face detected? eyes detected? blinks counted correctly? false alarms? how
stable is the eye-openness value? do GUI and CSV export work?

### `scripts/step8_eval.py`

Thin wrapper around `tools/run_matrix.py` with `--lang`, so Aufgabe 8 has a
`stepN` entry point like every other Aufgabe.

---

## Tests — `tests/test_evaluate.py`

Test the matcher on synthetic lists, with no video involved. It is a small
algorithm and easy to get subtly wrong.

- Perfect match: identical lists → TP = n, FP = FN = 0, F1 = 1.0.
- All detections shifted by 100 ms (inside tolerance) → still all TP.
- All detections shifted by 500 ms (outside tolerance) → all FP and FN.
- One extra detection → one FP, precision drops, recall stays 1.0.
- One missed blink → one FN, recall drops, precision stays 1.0.
- **Two detections inside the tolerance of one truth** → one TP and one FP,
  never two TPs. This is the double-count case and the most important test here.
- **Two truths inside the tolerance of one detection** → one TP and one FN.
- Empty truth and empty detections → metrics defined, no `ZeroDivisionError`
  (define precision and recall as 0.0 when the denominator is 0, and say so).
- Unsorted input lists give the same result as sorted ones.
- Tolerance boundary: exactly at the tolerance counts as a match; one
  millisecond beyond does not.

Also test the truth-file schema: `annotate.py`'s writer and `evaluate.py`'s
reader round-trip through a temporary file.

---

## Verification

```bash
.venv/Scripts/python.exe -m pytest
```

```bash
.venv/Scripts/python.exe tools/evaluate.py recordings/normal.mp4
```

```bash
.venv/Scripts/python.exe tools/run_matrix.py
```

Report the actual F1 for the baseline clip. If it is below 0.90 under normal
light, stop and investigate before filling in the protocol — that is a real
defect, not a documentation problem.

---

## Manual verification by the user

This plan needs more from the user than any other. Give them the list up front.

**Step 1 — record the clips.** One command per row of the matrix:

```bash
D:/blink-detection-prototype/.venv/Scripts/python.exe D:/blink-detection-prototype/tools/record_clip.py normal --seconds 50
```

Tell them: blink naturally, do not perform for the camera, and roughly count
how many times they blinked so the annotation can be sanity-checked.

**Step 2 — annotate each clip:**

```bash
D:/blink-detection-prototype/.venv/Scripts/python.exe D:/blink-detection-prototype/tools/annotate.py recordings/normal.mp4 --speed 0.5
```

**Step 3 — evaluate:**

```bash
D:/blink-detection-prototype/.venv/Scripts/python.exe D:/blink-detection-prototype/tools/run_matrix.py
```

Then ask:

1. Which condition gives the worst F1, and what does the failure look like —
   missed blinks or phantom blinks?
2. In dim light, what FPS does the clip report? (If it drops below 15, short
   blinks are being lost for the physical reason documented in `docs/00`.)
3. Does the GUI still behave correctly at 150 cm, or does detection break down?
4. Did the CSV export work for each session?

The user does not have to record all twelve clips to finish this plan, but the
protocol must state which conditions were actually measured and which were not.
An honest gap beats an invented row.

---

## Documentation — `docs/08_testprotokoll.md`

Bilingual, and the most important document in the deliverable. Structure:

1. **Method** — how clips were recorded, how ground truth was annotated, the
   matching algorithm and the ±300 ms tolerance, and why annotation is done in
   slow motion.
2. **Results table** — the matrix, one row per condition, with the metrics.
   Generated by `run_matrix.py`, so it is reproducible rather than typed.
3. **Per-condition observations** — the six required questions answered for
   each condition, in prose.
4. **Known limits** — blinks under ~70 ms undetectable at 30 FPS; EAR
   unreliable beyond ±25° yaw; glasses reflections raise landmark noise;
   measurement targets one person only.
5. **Necessary improvements** — the Aufgabe asks for this explicitly, so make
   it concrete and prioritised: what would you change, why, and what evidence
   from the table supports it. Draw candidates from what the numbers actually
   show — for example fusing MediaPipe's `eyeBlinkLeft/Right` blendshapes with
   EAR if head movement dominates the errors, or an infrared-friendly exposure
   setting if the dim-light row is the worst.
6. **Reproduction** — the exact commands.

State plainly which rows are measured and which are estimated. A protocol that
admits a gap is trustworthy; one that quietly fills it is not.

---

## Definition of Done

- [ ] All seven deliverable files exist.
- [ ] `pytest` green, count grown by at least 20.
- [ ] All ten matcher scenarios pass, including both double-count cases.
- [ ] At least the `normal` clip is recorded, annotated and evaluated, with the
      real F1 written into the protocol.
- [ ] `docs/testprotokoll.csv` is generated by `run_matrix.py`, not hand-typed.
- [ ] The improvement section is specific and grounded in the measured table.
- [ ] Conditions that were not measured are explicitly marked as such.
- [ ] `docs/08_testprotokoll.md` complete in both languages.
- [ ] `plans/README.md` row 08 updated, with the baseline F1 in the Notes.

## On completion

```
git add -A && git commit -m "PLAN-08: ground-truth annotation and quantitative evaluation

Adds a SPACE-key annotator writing video-relative blink timestamps, a greedy
+/-300 ms matcher producing precision/recall/F1, and a batch runner that
generates the test protocol table from the recordings.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```
