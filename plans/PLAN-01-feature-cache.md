# PLAN-01 — Feature cache & dataset registry

**Work package 2 (preparation).** Turns every recording into a cached,
tabular feature stream so that all later plans run without decoding video.

## Deliverables

- `src/drowsyfusion/datasets.py` — `Dataset` protocol + `Recording`
  (id, dataset, subject, path, truth path, label set). Implementation
  `BaselineRecordings` over `baseline/recordings/*.mp4` (subject `P1`,
  scenario label from the file name: `seq_A_alert` → `alert`, etc.; neutral
  conditions → `control`). Registry `get_dataset(name)`.
- `src/drowsyfusion/extract.py` — runs `BlinkPipeline` on a recording with
  guided calibration started on the first frame (exactly as
  `baseline/scripts/step13_evaluation.py` does), media-time clock, and writes
  one row per frame to `data/cache/<dataset>/<recording>.parquet`.
  Columns (snake_case, SI units, `NaN` for missing): `t`, `frame`,
  `face_detected`, `bridged`, `frame_valid`, `pose_valid`, `ear_left`,
  `ear_right`, `ear_mean`, `openness`, `is_closed`, `eye_state`, `yaw`,
  `pitch`, `roll`, `mar`, `blink_end` (bool), `blink_duration_ms`,
  `long_closure_end`, `long_closure_duration_ms`, `long_closure_warning`,
  `yawn_end`, `yawn_duration_ms`, `head_drop_end`, `head_drop_duration_ms`,
  `blinks_per_minute`, `perclos_pct`, `perclos_valid_ratio`, `calibrating`,
  `calibration_phase`, `baseline_index`, `baseline_level`, `baseline_override`.
  Parquet metadata: baseline commit, blinkdetect version, settings hash,
  calibration result, source FPS, frame count.
- Cache invalidation: a cache is stale when the settings hash, baseline
  commit or source file size/mtime differs.
- CLI `python -m drowsyfusion extract [--dataset baseline] [--force]` with a
  progress line per recording; parallel over recordings (`--jobs`, default
  `os.cpu_count()//2`, each worker its own `FaceLandmarker`).
- `src/drowsyfusion/windows.py` — **window feature computation independent
  of the baseline's fixed windows**: given a cache table and a
  `WindowSpec(perclos_s, blink_s, long_closure_s, yawn_s, head_drop_s,
  step_s)`, return a time series of the six raw features plus each feature's
  coverage, evaluated every `step_s` (default 1 s) of media time. PERCLOS is
  recomputed from `openness` with the baseline's P80 rule and time weighting
  so that its window can vary; events are counted from `*_end` rows.
- Also expose additional candidate features for RQ1, computed from the
  cache: blink-duration median and p90, eye-closure velocity proxy
  (mean |ΔEAR|/Δt at blink onset), EAR std while open, yawn rate, pitch
  variance, nodding count (pitch oscillation). Mark them `extended=True`.

## Specification notes

- The six "core" features must equal the baseline's raw values when the
  `WindowSpec` equals the baseline defaults — tested on every recording
  (tolerance 1e-9 for counts, 1e-6 for ratios).
- Calibration time is part of the cache (rows flagged), never dropped at
  extraction; analysis decides what to exclude.

## Definition of Done

- [ ] All 25 baseline recordings cached; a second run is a no-op (< 2 s).
- [ ] `windows.py` reproduces the baseline raw features at default windows on all 25.
- [ ] Tests: schema, staleness, media time, window maths on synthetic tables
      (known PERCLOS, known event counts at window edges).
- [ ] Root pytest and baseline pytest green.

## Verification

```
.venv/Scripts/python.exe -m drowsyfusion extract --dataset baseline
.venv/Scripts/python.exe -m pytest
```

Commit: `PLAN-01: feature cache, dataset registry and variable windows`
