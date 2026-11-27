# CLAUDE.md — Drowsiness-index fusion thesis

Thesis project: *Entwicklung und Evaluation eines kamerabasierten
Müdigkeitsindex durch Fusion visueller Merkmale*. The assignment text is
summarised in `plans/00-CONTEXT.md`; read that first in every session.

The thesis focuses on **data analysis, feature fusion and scientific
evaluation**. Feature extraction already exists (`baseline/`) and is **not**
redeveloped — that is an explicit constraint of the assignment.

## Repository layout

| path | what | rule |
|---|---|---|
| `baseline/` | verbatim copy of `blink-detection-prototype` at commit `a6aeaa8` (v2.0): package `blinkdetect`, its 3502 tests, recordings, truth files | **frozen.** Never edit. Has its own `CLAUDE.md`, which applies inside it. Bugs found there are documented as findings in the thesis, not fixed silently |
| `src/drowsyfusion/` | the thesis code: feature cache, feature windows, fusion approaches, experiments, evaluation, API | all new logic lives here |
| `frontend/` | React + TypeScript + Vite UI | thin consumer of the API, no science in it |
| `thesis/` | LaTeX thesis, German | figures/tables under `thesis/generated/` are **produced by code**, never edited by hand |
| `experiments/` | JSON experiment configs | every number in the thesis comes from a config here |
| `data/` | caches, results (not versioned) | reproducible from configs |
| `plans/` | staged implementation plans + tracker | one plan per conversation |

## Environment

- Python **3.10.11**, venv at `.venv/`. Always `.venv/Scripts/python.exe`.
- `baseline` is installed editable (`pip install -e "baseline[dev]"`), so
  `import blinkdetect` works. This package (`pip install -e ".[dev]"`) gives
  `import drowsyfusion`.
- All baseline constraints still hold: MediaPipe 0.10.35 Tasks API only,
  `numpy<2`, model loaded as a byte buffer. `blinkdetect` resolves its model
  and recordings relative to `baseline/`.
- Approved dependencies (owner, 2026-11-27): everything in
  `baseline/requirements.txt`, plus `pandas`, `scipy`, `scikit-learn`,
  `pyarrow`, `fastapi`, `uvicorn`, `httpx` (tests), `matplotlib`. Frontend:
  Node 24 / npm, React, TypeScript, Vite, Tailwind, Apache ECharts. Anything
  else: ask first.
- Node: `npm` inside `frontend/` only.

## Architecture rules

1. **Two layers, one direction.** `drowsyfusion` may import `blinkdetect`;
   never the reverse. The only place frames meet MediaPipe is
   `drowsyfusion.extract` (offline) and `drowsyfusion.live` (camera), both of
   which call `blinkdetect.pipeline.BlinkPipeline`.
2. **Extract once, fuse many times.** Every recording is run through the
   baseline pipeline once and cached as a per-frame Parquet table
   (`data/cache/<dataset>/<clip>.parquet`). Fusion, sweeps and statistics run
   on the cache only — a sweep must never decode video.
3. **Fusion approaches share one interface** (`drowsyfusion.fusion.Fuser`):
   feature vector in, index in `[0, 100]` or `None` out, plus per-feature
   contributions. Every approach is deterministic given its config and seed.
4. **The baseline index is approach #1 and is reproduced exactly.** A test
   replays the cache through `WeightedLinearFuser` and asserts equality with
   `blinkdetect.fatigue.FatigueScorer` on every recording. That test is the
   control group that makes every comparison meaningful.
5. **Media time, never wall time, for files.** Same rule as the baseline.
6. **No tuning on the evaluation data.** Any fitted parameter (weights,
   fuzzy sets, logistic coefficients) is fitted with leave-one-recording-out
   or leave-one-subject-out. A result produced otherwise is labelled
   *in-sample* in the thesis.
7. **No invented ground truth.** The baseline has one person (P1) and staged
   drowsiness. Truth is: v2 event annotations, staged scenario labels, KSS
   self-reports (own study) or dataset labels (UTA-RLDD etc.). Each result
   states which truth it used.

## Language policy

- Code, comments, docstrings, configs, plans, commit messages: English.
- UI text: German default, English switchable (`frontend/src/i18n/`).
- Thesis: German. `README.md`: German first, English below `---`.

## Testing

- `.venv/Scripts/python.exe -m pytest` (root) runs the thesis tests and must
  stay green. Tests use the feature cache, synthetic signals or a short clip
  — never a live camera.
- The baseline suite is run separately and must stay at 3502 passed:
  `cd baseline && ../.venv/Scripts/python.exe -m pytest`.
- `npm run build` and `npm run lint` in `frontend/` must pass.

## Division of labour

Claude writes code and verifies it headless (pytest, cache, recorded video,
built frontend). The owner runs the live camera, records new data, collects
KSS self-reports and requests dataset licences. Do not claim live-camera or
visual-UI behaviour was verified unless it was checked in the browser pane.

## Literature

Every reference in `thesis/references.bib` must be verified (DOI or
publisher page) before it is cited. Never cite from memory.
