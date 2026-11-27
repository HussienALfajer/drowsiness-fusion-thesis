# PLAN-02 — Feature analysis & review of existing calculations

**Work package 2, RQ1.** Answers *which features are suitable* with
measurements, and reviews the baseline's feature calculations.

## Deliverables

- `src/drowsyfusion/analysis/features.py`
  - Descriptive statistics per feature × recording × scenario (n, missing
    share, mean, median, IQR, p5/p95).
  - Redundancy: Spearman and Kendall correlation matrices on the 1 s
    feature series (core + extended), with block-bootstrap 95 % CIs
    (block = window length, so autocorrelation is respected).
  - Mutual information between features (sklearn `mutual_info_regression`).
  - Availability: share of time each feature is available, by scenario.
  - Discriminability (label-free and staged): effect size (Cliff's delta,
    Cohen's d) between `alert` (A, controls) and staged drowsy segments
    (C closures, D yawns, E combined), with bootstrap CIs. Reported as
    *staged* evidence, never as drowsiness validation.
  - Temporal properties: lag to reflect a staged event (first time the
    feature crosses its normal anchor after the truth interval starts).
- `src/drowsyfusion/analysis/review.py` — review of baseline calculations,
  each a measured check with a verdict, e.g.:
  - `blink_rate` uses `blinks_per_minute` (baseline running window) rather
    than `blink_window_s`: measure the difference.
  - yawn/head-drop windows (300 s) exceed every recording: measure the
    effective window and the bias in counts per minute.
  - long closures and PERCLOS both count the same closed time: quantify the
    shared variance.
  - sensitivity of PERCLOS to the false long closures in D (squints).
- `experiments/02_feature_analysis.json` and
  `python -m drowsyfusion run experiments/02_feature_analysis.json`
  writing CSV tables and figures to `thesis/generated/02/` (matplotlib,
  thesis style: serif, 10 pt, colour-blind-safe palette, PDF + PNG).
- A short `findings.md` under `thesis/generated/02/` listing each finding
  with the number that supports it (input for the thesis chapter).

## Definition of Done

- [x] Correlation heatmap, availability chart, effect-size forest plot,
      per-scenario distributions generated reproducibly.
- [x] Every review item has a number and a verdict.
- [x] Tests on synthetic series with known correlation/effect size.

## Verification

```
.venv/Scripts/python.exe -m drowsyfusion run experiments/02_feature_analysis.json
.venv/Scripts/python.exe -m pytest
```

Commit: `PLAN-02: feature analysis and review of baseline calculations`
