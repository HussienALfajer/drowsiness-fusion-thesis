# PLAN-07 — Frontend

A polished, distinctive research application: a live monitor and a lab for
exploring the thesis results. Load the `ui-ux-pro-max` and `dataviz` skills
before designing; produce a short design brief (palette, type, spacing,
motion) in `frontend/DESIGN.md` first, then build.

## Stack

React 18 + TypeScript (strict) + Vite, Tailwind CSS, Apache ECharts
(`echarts-for-react`), React Router, TanStack Query for the API, Zustand for
UI state, lucide icons, generated API types from PLAN-06. ESLint + Prettier.
Vitest + Testing Library for component tests.

## Design direction

Calm, clinical-scientific instrument look: dark default with a light theme,
one accent colour, traffic-light colours reserved for the drowsiness level
only, generous whitespace, tabular numerals, smooth but restrained motion.
German default, English switchable; all text in `src/i18n/{de,en}.ts`.
Accessible (WCAG AA contrast, keyboard navigation).

## Pages

1. **Live** — camera view with optional landmark overlay; large index gauge
   with level and confidence; one small trajectory per enabled fuser
   (comparison in real time); six feature bars with coverage; event ticker
   (blinks, long closures, yawns, head drops); calibration wizard; KSS
   prompt every N minutes (study mode); record button.
2. **Recordings** — list with dataset/subject/scenario filters; detail view
   with synchronised video player and multi-track timeline (EAR, MAR,
   pitch, features, truth intervals, detected events, index per fuser).
3. **Fusion Lab** — pick a recording and a fuser; sliders for weights,
   windows, smoothing, thresholds; index recomputes instantly via
   `/api/fuse`; side-by-side with baseline; contribution stacked area.
4. **Experiments** — subset ranking, weight/window heatmaps, Sobol bars,
   run/re-run with progress.
5. **Evaluation** — the PLAN-05 comparison: CD diagram, radar per fuser,
   robustness curves, Pareto front; every chart exportable as PNG/SVG.
6. **About** — method summary, data provenance, limitations (not a medical
   device).

## Definition of Done

- [x] `npm run build`, `npm run lint`, `npm test` pass.
- [x] Checked in the browser pane against `serve --source <clip>`: every
      page loads, live view streams, Fusion Lab updates < 300 ms, both
      languages, both themes, 1366×768 and 1920×1080. Screenshots in
      `thesis/generated/ui/`.

Commit: `PLAN-07: React frontend — live monitor, recordings, fusion lab, experiments, evaluation`
