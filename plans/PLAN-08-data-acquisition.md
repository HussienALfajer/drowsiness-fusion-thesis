# PLAN-08 — External dataset & own KSS study

Labelled drowsiness data beyond the staged P1 recordings. Parts of this plan
need the owner (licence request, participants, consent); Claude builds the
tooling and runs the analysis.

## A. Public dataset adapter (UTA-RLDD first)

- Owner requests access and downloads; Claude never downloads licensed data
  itself. Location configured in `config/datasets.json` (not versioned).
- `datasets.UtaRldd`: subjects, folds, labels (alert 0 / low-vigilant 5 /
  drowsy 10 as provided), video paths. Verify the label scheme against the
  dataset's own documentation before coding it.
- Extraction through PLAN-01 (`--dataset uta_rldd --jobs N`), resumable;
  videos are long, so run in the background and report throughput.
- Calibration on these videos: the guided calibration cannot run (no
  instructions to the subject); use the baseline's automatic calibration
  over the first minute and report how often it falls back.
- Optional second adapters (DROZY with KSS, NTHU-DDD) behind the same
  protocol if the owner obtains them.

## B. Own study tooling

- Study protocol document (`study/protocol.md`, German): purpose, consent
  form text, procedure (e.g. 3 sessions × 20 min at different times of day),
  KSS every 5 min, data protection (local storage, pseudonymised IDs,
  deletion on request). The owner checks it against the university's
  ethics rules.
- Study mode in the UI (PLAN-07): participant ID, session schedule, KSS
  prompt, recording to `data/sessions/`.

## C. Supervised experiments once labels exist

- Re-run PLAN-04/05 with labels; enable `LogisticFuser`/`TreeEnsembleFuser`;
  leave-one-subject-out only; report per-subject results, not just pooled.

## Definition of Done (tooling part, without owner data)

- [ ] Adapter tested on a tiny synthetic folder with the dataset's layout.
- [ ] Study protocol and consent text drafted.
- [ ] Clear status of which data is present, recorded in the tracker.

Commit: `PLAN-08: dataset adapters and KSS study tooling`
