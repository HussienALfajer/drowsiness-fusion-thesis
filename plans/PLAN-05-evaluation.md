# PLAN-05 — Evaluation & statistics

**Work package 5, RQ4.** Defines how a fusion configuration is judged, with
and without drowsiness labels, and compares approaches statistically.

## Metrics (`src/drowsyfusion/evaluation/`)

**Plausibility**
- Scenario ordering: Kendall τ between staged expectation
  (control/A < B < D < C < E) and per-recording index statistic (median,
  p90, time-in-yellow/red).
- Monotonicity under injection: insert synthetic events (extra long closure,
  +5 % PERCLOS, a yawn) into a cached alert recording; the index must not
  decrease. Share of violations.
- False alarm burden on alert/control recordings: time above yellow/red,
  false RED episodes per hour.

**Stability**
- Within-segment variability in stationary segments (std, MAD).
- Level flip rate per minute; total variation per minute.
- Test–retest proxy: split-half agreement within a recording.

**Sensitivity**
- Response latency to staged events (truth intervals from v2 annotations).
- Effect size alert vs. staged drowsy (Cliff's delta) with bootstrap CI.
- With labels (PLAN-08): ROC-AUC, PR-AUC, balanced accuracy at the
  level thresholds, Spearman ρ with KSS, calibration curve.

**Robustness** (perturbation suite on the cache, seeded)
- Gaussian noise on EAR/MAR/pose before re-deriving features;
- random frame drops (5–40 %) and FPS reduction (30 → 15 → 10);
- face-loss bursts; feature dropout (each feature removed);
- injected false events at the rates measured in the baseline robustness
  study (e.g. false long closures in D).
- Metric: index deviation (MAE, max) and level agreement (Cohen's κ)
  against the unperturbed run.

## Statistics

- Bootstrap (recording-level block bootstrap) 95 % CIs for every metric.
- Comparing approaches across recordings: Friedman test + Nemenyi post-hoc,
  critical-difference diagram; pairwise Wilcoxon signed-rank with Holm
  correction; effect sizes reported next to p-values.
- Multi-criteria summary: normalised scores per criterion, Pareto front of
  stability vs. sensitivity vs. robustness; no single "winner" without the
  trade-off shown.

## Deliverables

- `experiments/05_compare_fusers.json`, `05_robustness.json`.
- Figures/tables in `thesis/generated/05/`: CD diagram, radar/parallel
  coordinates per approach, robustness degradation curves, Pareto front,
  LaTeX tables (`booktabs`).

## Definition of Done

- [x] Every metric unit-tested on synthetic series with known answers.
- [x] Full comparison of all fusers (best config per fuser from PLAN-04,
      chosen leave-one-recording-out) with CIs and tests.
- [x] Results reproducible from the two configs.

## Verification

```
.venv/Scripts/python.exe -m drowsyfusion run experiments/05_compare_fusers.json
.venv/Scripts/python.exe -m drowsyfusion run experiments/05_robustness.json
.venv/Scripts/python.exe -m pytest
```

Commit: `PLAN-05: evaluation metrics, robustness suite and statistical comparison`
