# PLAN-09 — Final integration, hardening and delivery

> No single Aufgabe — this plan makes the eight parts one coherent deliverable.
> Prerequisite: PLAN-08 complete and committed.
> Read `plans/00-CONTEXT.md`, then `CLAUDE.md`, then this file.

## Objective

Eight plans built eight parts, each verified in isolation. This plan verifies
them **together**, closes the gaps that only appear at the seams, and produces
something a supervisor can clone, run and read without asking a question.

## Scope

### Deliver

| File | Purpose |
|---|---|
| `README.md` | rewritten as the front door of the project |
| `docs/README.md` | index of the nine documents |
| `scripts/run_all_steps.py` | runs every step demo headless against a clip |
| `src/blinkdetect/__main__.py` | `python -m blinkdetect` launches the GUI |
| `docs/09_architektur.md` | bilingual architecture overview |
| `CHANGELOG.md` | one section per plan |

### Do NOT do in this plan

- No new features. If something is missing, record it under "Known limits" or
  in the improvement section of `docs/08`.
- Do not refactor working modules for elegance. Behaviour-preserving cleanups
  only, and only where a real defect is found.

---

## Part 1 — Regression sweep

Run every entry point built so far against the reference clip and confirm each
still works. Later plans changed shared code; this is the first time all eight
are exercised in one pass.

```bash
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe scripts/step0_check.py
.venv/Scripts/python.exe scripts/step1_webcam.py  --source recordings/normal.mp4 --lang de
.venv/Scripts/python.exe scripts/step2_landmarks.py --source recordings/normal.mp4 --lang en
.venv/Scripts/python.exe scripts/step3_ear.py     --source recordings/normal.mp4 --lang de
.venv/Scripts/python.exe scripts/step4_blinks.py  --source recordings/normal.mp4 --lang en
.venv/Scripts/python.exe scripts/step5_perclos.py --source recordings/normal.mp4 --lang de
.venv/Scripts/python.exe scripts/step6_gui.py     --source recordings/normal.mp4
.venv/Scripts/python.exe scripts/step7_export.py  --source recordings/normal.mp4 --lang de
.venv/Scripts/python.exe scripts/step8_eval.py
```

`scripts/run_all_steps.py` automates the headless subset of this, so the sweep
is one command from here on. Any step that fails is fixed in this plan.

## Part 2 — Cross-cutting checks

Each of these has an automated check; add them as tests where practical.

1. **Architecture:** no module in `src/blinkdetect/` outside `ui/` imports
   `tkinter`; no module in `src/blinkdetect/` imports from `scripts/` or
   `tools/`.
2. **Language completeness:** every `MESSAGES` key is either used somewhere in
   `src/` or `scripts/`, or explicitly listed as reserved. Unused keys are dead
   weight; missing ones show as `<key>` on screen. Write this as a test that
   greps the source tree.
3. **No stray literals:** no German or English sentence outside `i18n.py`.
   Check with a word list (`Kamera`, `Gesicht`, `Auge`, `Fehler`, `Blinzler`,
   `detected`, `failed`) across `src/` and `scripts/`.
4. **Settings coverage:** every threshold used at runtime traces back to
   `config.Settings`. Grep for bare float literals in `src/blinkdetect/*.py`
   and justify or relocate each one.
5. **Clean shutdown:** after the GUI closes, no non-daemon threads remain and
   no `VideoCapture` is held.
6. **Fresh-clone install:** in a temporary directory, create a new venv from
   `requirements.txt`, `pip install -e .`, run `fetch_model.py`, then
   `step0_check.py`. This proves the README instructions actually work. Do it
   for real — it is the single most common thing that turns out to be broken.

## Part 3 — Documentation pass

- **`README.md`** — rewrite as the front door: what it is and what it is not
  (no medical device), a screenshot, install in four commands, how to run the
  GUI, how to run each Aufgabe demo, the project layout, the technical basis
  with citations, known limits, and a short privacy note (all processing local,
  no video stored by default, CSV contains numeric values only). Bilingual, or
  German with an English section — match the `docs/` convention.
- **`docs/README.md`** — a table linking `00`…`09` with one line each and the
  Aufgabe it satisfies.
- **`docs/09_architektur.md`** — the data-flow diagram from
  `plans/00-CONTEXT.md` §4, the module table, the threading model, and the four
  design decisions worth defending in a review: MSMF over DSHOW, milliseconds
  over frame counts, hysteresis over a single threshold, and a core that
  formats no text.
- **Consistency sweep:** every `docs/0N` file has both language sections, the
  same heading structure, and no leftover placeholder. Numbers quoted in one
  document must match the others — especially FPS, inference time and the
  calibration values.
- **`CHANGELOG.md`** — one section per plan with its date and headline change.

## Part 4 — Review and hardening

Run the repository's own review tooling and act on what it finds:

```
/code-review high
```

Fix genuine defects. Do not accept refactors that only change style.

Then walk the pitfall table in `plans/00-CONTEXT.md` §9 and confirm each one is
still handled — several were fixed early and could have regressed since:

- mirroring still happens only for display,
- `detect_for_video` timestamps still strictly increase,
- `PhotoImage` is still held as an attribute,
- the CSV still starts with a BOM,
- no threshold is expressed in frames.

## Part 5 — Delivery checklist

Verify the deliverable against the original task package, Aufgabe by Aufgabe:

| Aufgabe | Requirement | Evidence |
|---|---|---|
| 1 | webcam opens, image shown, resolution + FPS, quit key, clear error | `step1`, `docs/01` |
| 2 | face, eye points, both eyes, status, FPS + 5 documented points | `step2`, `docs/02` |
| 3 | EAR left/right/mean, open/closed, threshold study, distance & head movement | `step3`, `docs/03` |
| 4 | count, state, last duration, blinks/min, current value, no double count | `step4`, `docs/04` |
| 5 | PERCLOS %, window, valid frames, no-face warning + 3 documented points | `step5`, `docs/05` |
| 6 | start/stop, live image, values, blinks, PERCLOS, status, reset | `step6`, `docs/06` |
| 7 | CSV with the ten named values, triggered from the UI, opens in Excel | `step7`, `docs/07` |
| 8 | six conditions tested, six questions answered per condition | `step8`, `docs/08` |

Tick each only with the evidence open in front of you. A requirement that is
half-met is recorded as half-met.

## Part 6 — Hand-over

Produce a short hand-over section at the end of `README.md`:

- how to re-run everything from a clean machine,
- where the measured numbers came from and how to reproduce them,
- what is deliberately out of scope,
- the three most valuable next steps, drawn from `docs/08`'s improvement
  section — for example EAR/blendshape fusion, an adaptive baseline that tracks
  slow EAR drift, or per-eye independent state machines.

---

## Definition of Done

- [ ] `pytest` fully green; final count recorded in `plans/README.md`.
- [ ] `scripts/run_all_steps.py` completes without error.
- [ ] All eight step demos run against a recorded clip.
- [ ] The fresh-clone install was performed for real and succeeded.
- [ ] All six cross-cutting checks pass, automated where practical.
- [ ] `README.md`, `docs/README.md`, `docs/09_architektur.md` and
      `CHANGELOG.md` exist and are bilingual.
- [ ] Every `docs/0N` file has both language sections and consistent numbers.
- [ ] `/code-review high` findings are resolved or explicitly deferred with a
      reason.
- [ ] The Aufgabe checklist in Part 5 is filled in with evidence.
- [ ] `plans/README.md` row 09 marked ✅ and the progress log has a final entry.

## On completion

```
git add -A && git commit -m "PLAN-09: final integration, documentation and delivery

Full regression sweep across all eight step demos, cross-cutting architecture
and language checks, fresh-clone install verification, and the complete
bilingual documentation set.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

Then tag the deliverable:

```
git tag -a v1.0 -m "Prototyp zur kamerabasierten Blinzelerkennung - Abgabe"
```
