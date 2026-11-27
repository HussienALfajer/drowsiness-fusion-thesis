# 00 — Shared context for every plan session

Read this, then `CLAUDE.md`, then the plan you are executing.

## The assignment (summary of the supervisor's PDF, 2026-11-18)

**Title:** Development and evaluation of a camera-based drowsiness index
through visual feature fusion (*Entwicklung und Evaluation eines
kamerabasierten Müdigkeitsindex durch Fusion visueller Merkmale*).

**Features named:** PERCLOS, blink frequency and duration, prolonged eye
closure, yawning, head posture.

**Research questions**

- RQ1 Which camera-based features are suitable for a combined index?
- RQ2 How can they be combined and weighted into one index?
- RQ3 How do feature combinations, weightings and temporal analysis windows
  affect the index's behaviour?
- RQ4 How do fusion approaches compare in stability, sensitivity and
  robustness?

**Scope of work → plan mapping**

| # | Work package | Plans |
|---|---|---|
| 1 | Literature review: drowsiness detection, features, fusion methods | 09 |
| 2 | Analysis/preparation of available features, review of existing calculations | 01, 02 |
| 3 | Develop and implement several approaches to compute a combined index | 03 |
| 4 | Investigate combinations, weightings, temporal windows | 04 |
| 5 | Systematic evaluation and comparison: statistics, plausibility, stability, robustness | 05 |
| 6 | Assessment and discussion: properties, limitations, further development | 09 |
| — | Professional UI (owner's requirement) | 06, 07 |
| — | Data beyond P1 (owner's choice: all sources) | 08 |
| — | Integration and hand-over | 10 |

**Explicitly out of scope:** redeveloping the computer-vision methods.

## What the baseline already gives us (measured, 2026-11-27)

- Per-frame `blinkdetect.pipeline.Metrics`: EAR (L/R/mean), openness,
  eye state, blink/long-closure events with durations, blinks/min, PERCLOS
  P80 (time-weighted, validity-gated), head pose (yaw/pitch/roll + validity),
  MAR, yawn events, head-drop events, posture class, calibration state, and
  the baseline fatigue result.
- One fusion approach: `blinkdetect.fatigue.FatigueScorer` — weighted linear
  mean of six clipped sub-scores (PERCLOS 30, long closure 20, blink duration
  15, yawn 15, head drop 10, blink rate 10), renormalised over available
  features, coverage/weight-share gates, level hysteresis (31/61, −4), RED
  override during a long closure. Weights are literature-chosen, not fitted.
- 25 recordings of one person (P1) with v1/v2 truth; sequences A–E are staged
  scenarios (alert, frequent blinks, long closures, yawns, combined).
- Known weaknesses that motivate the thesis (from the baseline README):
  alert sequence A peaks at index 42.5 (yellow) with a false RED; 12 false
  long closures in D from squints; three EAR-derived features carry 65 % of
  the weight and their correlation was never measured; yawn/head-drop windows
  (300 s) are longer than every recording (80–141 s); one person, staged
  drowsiness, no drowsiness labels.

## Owner decisions (2026-11-27)

- New repository `D:\drowsiness-fusion-thesis`, baseline copied verbatim
  into `baseline/`.
- UI: FastAPI backend + React/TypeScript frontend, local, in the browser.
- Data: all sources — existing recordings with label-free property
  evaluation, an adapter for a public dataset (UTA-RLDD first) once the owner
  has a licence, and a KSS self-report recording tool for an own study.
- Thesis text: LaTeX, German, figures generated from code.
