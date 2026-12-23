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
| 02 | [Feature analysis & review](PLAN-02-feature-analysis.md) | 2 | ✅ | 52 + 3502 (baseline) | 2026-11-27 | `python -m drowsyfusion run experiments/02_feature_analysis.json` (~80 s, byte-identical on re-run) writes 10 CSV tables, 7 figures (PDF+PNG), `review.json` and a code-generated `findings.md` (17 findings) to `thesis/generated/02/`. 1335 in-segment 1 s samples from 25 recordings. CIs: two-stage bootstrap (recordings resampled within scenario, circular 60 s blocks within a recording) — the plain moving-block form was dropped because it under-weights the ends of a recording and produced CIs that excluded the point estimate. MI on ranks with random tie-breaking (window series are piecewise constant). **Review:** R1 blink-rate estimator `minor` (sub-score diff ≤ 0.011); R2 300 s windows never full, on average 10 % observed `confirmed`; R3 75.7 % of PERCLOS closed time lies in long closures `confirmed`; R4 53 false long closures in 16/17 v2 recordings, in D they move the PERCLOS sub-score by 0.30 `confirmed`; R5 EAR features **not** rank-redundant (effective 2.63 of 3) `not_confirmed`; R6 five of six anchors exceeded in ≥ 25 % of P1's alert samples `confirmed`. Truth: staged labels + v2 events only |
| 03 | [Fusion approaches](PLAN-03-fusion-approaches.md) | 3 | ✅ | 147 + 3502 (baseline) | 2026-12-23 | `drowsyfusion.fusion`: one `Fuser` = normaliser (anchors, z-score, percentile) + rule + smoothing (none, EMA, median) + level map; batch and step-wise paths are the same code. **Control group holds:** `linear` equals the baseline index (atol 1e-9), level and override on every frame of all 25 recordings, and is bit-identical when fed the baseline's own raw values. Six unsupervised rules (linear, power mean incl. min/max/geometric, decorrelated inverse/PCA, Mamdani, naive Bayes prior/data mode, Dempster-Shafer in closed form checked against sequential combination); logistic and tree refuse staged labels and refuse subjects they were trained on. Fitted stages exclude the scored recording. `FeatureVector` carries `valid_time` in addition to the plan's fields (the baseline's warm-up gate needs it). Mamdani claims no monotonicity (max aggregation + centroid); measured in PLAN-05 |
| 04 | [Experiment engine: combinations, weights, windows](PLAN-04-experiments.md) | 4 | ✅ | 158 + 3502 (baseline) | 2026-12-23 | `drowsyfusion.experiments`: generators (63 subsets x 6 rules, 2000 Dirichlet weightings, one-at-a-time, window grids with fixed or rate-scaled anchors, smoothing, warm-up), resumable result store keyed by config + cache + scoring-code hash, own Morris and Sobol/Saltelli (checked against Ishigami), `numbers.json` for the thesis. All rankings are **in-sample** on staged labels of P1; only 40 % of the in-segment time is scored and 23 of 25 recordings (16 alert, 7 staged). Linear rule on all six features: AUC 0.79, rank 17 of 56 comparable subsets; best subset without PERCLOS and blink rate (LDGK, 0.93). 95 % of random weightings lie between AUC 0.47 and 0.93; literature weights sit at the 58th percentile. The long-closure window and weight dominate the variance (Sobol total 0.51 / 0.48). Full run of all four configs about 8 min, re-run computes nothing |
| 05 | [Evaluation & statistics](PLAN-05-evaluation.md) | 5 | ✅ | 179 + 3502 (baseline) | 2026-12-23 | Twelve systems (six rules, default and selected by nested leave-one-recording-out over 357 candidates) on 16 alert and 7 staged recordings of P1. **No approach separates significantly better than the baseline rule**: AUC 0.68 to 0.88, every paired difference to the baseline (0.79) has a 95 % interval containing 0; Friedman p = 0.055 (default) and 0.005 (selected; there selected fuzzy ranks above selected Bayes and Dempster-Shafer, not above the baseline). Selection lowers the alert time at yellow or above for the linear rule from 44 % to 27 %. Monotone rules never violate monotonicity under injection; Mamdani does in 5.5 % of the samples. Robustness: 1794 disturbed replays through the frozen baseline pipeline (undisturbed replay equals the cache in every column); false long closures hurt most (3/min: MAE 10.4 points, kappa 0.56), 20 % lost frames hardly (1.2 points). No approach is best in every criterion; the Pareto set has seven systems. Not covered: disturbed calibration, other people |
| 06 | [Backend API & live engine](PLAN-06-backend-api.md) | UI | ✅ | 205 + 3502 (baseline) | 2026-12-23 | Online features and index equal the offline cache row by row (tested on seq_E); the live engine was tested on a recorded clip, **never on a camera**. Server binds to 127.0.0.1, checks Host and Origin; recordings need confirmed consent and a pseudonym. Baseline clips are converted to H.264 once for the browser (data/preview/) |
| 07 | [Frontend](PLAN-07-frontend.md) | UI | ✅ | 205 + 23 (Vitest) + 3502 (baseline) | 2026-12-23 | Six pages (Live, Recordings, Fusion Lab, Experiments, Evaluation, About), German and English, dark and light. Driven end to end in a real browser on a recorded clip (**no live camera**): calibration, study recording with KSS, own session replay and deletion, slider to new index in the lab 107 to 158 ms (target 300 ms), chart export, experiment re-run. Checked at 1366x768 and 1920x1080. One critique round; its findings were fixed (event counts per window instead of per minute, reason for a red level shown, study mode hides the index, zero weights explained). Screenshots in `thesis/generated/ui/` show the person blurred, because the repository is public |
| 08 | [External dataset & KSS study](PLAN-08-data-acquisition.md) | data | ✅ | 218 (1 skipped: the fuzzy rule claims no monotonicity) + 23 (Vitest) + 3502 (baseline) | 2026-12-23 | **Data status: only P1 is present; no licensed dataset, no participant.** Adapters for UTA-RLDD and DROZY tested on synthetic folders (UTA-RLDD does not document its folder layout, so the adapter states what it expects and says what it misses); `python -m drowsyfusion datasets` shows what is there. Public videos use the baseline's automatic calibration over the first 60 s; a video that is drowsy throughout then takes the drowsy eye as its norm. Labelled evaluation incl. logistic regression and trees, leave-one-subject-out, tested on synthetic subjects. `study/protocol.md` (German, with consent text) is a draft the owner must clear with the university. Open for the owner: request the datasets, clear the study, record participants |
| 09 | [Thesis (LaTeX, German)](PLAN-09-thesis.md) | 1, 6 | ✅ | 240+ (see 10) | 2026-12-23 | `python -m drowsyfusion thesis-assets --pdf` builds the thesis (German, about 70 pages) without errors, undefined references or overfull lines. Every number comes from `thesis/generated/` through `\Z{…}`; a test rejects typed digits and stale assets. All references were checked against their DOI or publisher page. A critique round led to an added experiment (`05_checks`): **recording length alone separates staged from alert recordings with AUC 0.94**, with equal length the baseline falls from 0.79 to 0.72, and long closures alone fall from 0.88 to 0.74 without falsely detected closures. The text states both. Open: title page fields, declaration, relation of P1 and prototype authorship are placeholders for the author |
| 10 | [Integration & hand-over](PLAN-10-handover.md) | — | ⬜ | | | |

## Dependency graph

```
00 → 01 → 02 ─┐
         └→ 03 → 04 → 05 → 09 → 10
              └→ 06 → 07 ─────┘
   08 (owner-driven, any time; re-run 04/05 when data arrives)
```
