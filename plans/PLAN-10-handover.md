# PLAN-10 — Integration & hand-over

## Deliverables

- One-command reproduction: `python -m drowsyfusion reproduce` → extract
  (cached), all experiments, all thesis assets, thesis PDF if TeX present.
- Fresh-clone check: new venv, `pip install -e baseline[dev] -e .[dev]`,
  `npm ci && npm run build`, both test suites, reproduction — done for real
  in a temporary directory, timings recorded.
- `README.md` (German first, English below `---`): what it is, setup,
  starting the app, reproducing the thesis, data provenance, limitations.
- `CHANGELOG.md` bilingual, version 1.0.
- Optional Windows launcher (`start.bat` / PyInstaller one-dir) that starts
  the server and opens the browser.
- Final review: `/code-review` on the full tree; fix real findings.

## Definition of Done

- [x] All suites green; fresh clone reproduces every thesis figure.
- [x] Thesis PDF built; README checked against the actual commands.

Commit: `PLAN-10: integration, reproduction pipeline and hand-over`
