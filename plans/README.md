# Implementation plans — execution tracker

Each plan is executed in its **own** Claude Code conversation opened in
`D:\drowsiness-fusion-thesis`, with this prompt:

```text
Execute plans/PLAN-NN-<name>.md completely.

Read plans/00-CONTEXT.md first, then CLAUDE.md, then the plan.
Do not stop until every box in "Definition of Done" is ticked and every
command under "Verification" passes. Finish by updating the status row
in plans/README.md and committing with the message given in the plan.
```

## Rules for every plan

1. **Sequential** unless the plan says it can run in parallel.
2. **Green at all times:** root `pytest`, baseline `pytest` (3502), and from
   PLAN-07 on `npm run build` in `frontend/`.
3. **`baseline/` is never edited.** Defects found there become findings.
4. **Every number in the thesis is produced by an experiment config** in
   `experiments/` and a command named in the plan.
5. **Headless verification only**; UI plans also check in the browser pane.
6. **One commit per plan.**

## Status

Legend: ⬜ not started · 🟨 in progress · ✅ done

| # | Plan | Work package | Status | Tests | Date | Notes |
|---|---|---|---|---|---|---|
| 00 | Repository & baseline copy | — | ✅ | 3502 (baseline) + 3 | 2026-11-27 | Baseline `a6aeaa8` copied verbatim with 25 recordings and model; reproduces step5 exactly (41 blinks, PERCLOS 16.4 %) |
| 01 | [Feature cache & datasets](PLAN-01-feature-cache.md) | 2 | ✅ | 29 + 3502 (baseline) | 2026-11-27 | All 25 recordings cached (6.3 MB Parquet, 69 columns) in ~75 s wall with 12 processes; re-run is a no-op in 2.0 s, all of it import time. **Control group holds exactly:** at the baseline's windows, `windows.core_features` equals the baseline's raw value and availability of all six features on **every in-segment frame of all 25 recordings** (rtol 1e-9), and the cache reproduces the published maxima 40.881 / 42.454 / 66.667. Two facts `Metrics` does not carry are captured by wrapping the pipeline's own `PerclosCalculator.update` and `BlinkDetector.update` instances (baseline unmodified): which frames fed PERCLOS (and with what verdict) and which fed the blink machine — without them PERCLOS and the rate cannot be recomputed for other windows. Blink rate is reported per minute for any window; extended candidates (duration median/p90, amplitude, AVR *proxy*, EAR/pitch/yaw spread, event rates over observed time) are in `windows.extended_features` for PLAN-02 |
| 02 | [Feature analysis & review](PLAN-02-feature-analysis.md) | 2 | ⬜ | | | |
| 03 | [Fusion approaches](PLAN-03-fusion-approaches.md) | 3 | ⬜ | | | |
| 04 | [Experiment engine: combinations, weights, windows](PLAN-04-experiments.md) | 4 | ⬜ | | | |
| 05 | [Evaluation & statistics](PLAN-05-evaluation.md) | 5 | ⬜ | | | |
| 06 | [Backend API & live engine](PLAN-06-backend-api.md) | UI | ⬜ | | | |
| 07 | [Frontend](PLAN-07-frontend.md) | UI | ⬜ | | | can start after 06's API contract is committed |
| 08 | [External dataset & KSS study](PLAN-08-data-acquisition.md) | data | ⬜ | | | needs the owner: licence request, participants |
| 09 | [Thesis (LaTeX, German)](PLAN-09-thesis.md) | 1, 6 | ⬜ | | | chapters can be drafted from PLAN-02 on |
| 10 | [Integration & hand-over](PLAN-10-handover.md) | — | ⬜ | | | |

## Dependency graph

```
00 → 01 → 02 ─┐
         └→ 03 → 04 → 05 → 09 → 10
              └→ 06 → 07 ─────┘
   08 (owner-driven, any time; re-run 04/05 when data arrives)
```
