# PLAN-04 — Experiment engine: combinations, weightings, windows

**Work package 4, RQ3.** A declarative engine that sweeps configurations on
the cache and stores tidy results.

## Deliverables

- `src/drowsyfusion/experiments/` — config schema (JSON, validated),
  runner, result store (`data/results/<experiment>/<run_id>.parquet` +
  `manifest.json` with git commit, config hash, seed, duration).
- Sweep generators:
  - **Feature subsets:** all 63 non-empty subsets of the six core features;
    leave-one-out and add-one-in paths; optionally extended features.
  - **Weightings:** literature default; equal; one-at-a-time ±50 %;
    Dirichlet samples (n configurable, seeded); data-driven
    (redundancy-adjusted from PLAN-02, fitted from PLAN-08 data).
  - **Windows:** grid per feature, e.g. PERCLOS {30, 60, 120, 180} s,
    blink {30, 60, 120} s, events {60, 120, 300} s; plus "all windows equal".
  - **Smoothing / mapping:** EMA τ, hysteresis width.
- Global sensitivity analysis of the index to weights and windows:
  Morris elementary effects and variance-based (Sobol, Saltelli sampling)
  implemented with numpy/scipy only.
- Parallel execution over configs (process pool), resumable, progress.
- Configs: `experiments/04_subsets.json`, `04_weights.json`,
  `04_windows.json`, `04_sensitivity.json`.
- Figures to `thesis/generated/04/`: subset ranking, weight-sensitivity
  tornado, Sobol indices bar chart, window heatmaps (metric vs PERCLOS
  window × event window), index trajectories for selected configs on A–E.

## Definition of Done

- [ ] A full sweep of the four configs runs from cache in under 30 min.
- [ ] Re-running a finished experiment is a no-op; changing the config
      invalidates only affected runs.
- [ ] Tests: generator counts (63 subsets, Dirichlet sums to 1, seeding),
      Sobol on an analytic function (Ishigami) within tolerance.

## Verification

```
.venv/Scripts/python.exe -m drowsyfusion run experiments/04_subsets.json
.venv/Scripts/python.exe -m drowsyfusion run experiments/04_sensitivity.json
.venv/Scripts/python.exe -m pytest
```

Commit: `PLAN-04: experiment engine with subset, weight, window and sensitivity sweeps`
