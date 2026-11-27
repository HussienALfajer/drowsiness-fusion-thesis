# PLAN-09 — Thesis (LaTeX, German)

**Work packages 1 and 6.** Can be drafted incrementally from PLAN-02 on;
this plan finishes it.

## Build

- `thesis/main.tex`, KOMA-Script `scrreprt`, `babel` ngerman, `biblatex`
  + `biber` (author-year or numeric — ask the owner for the university's
  template first and use it if one exists), `booktabs`, `siunitx` with
  German decimal comma, `cleveref`, `glossaries` for abbreviations.
- `latexmk` build; check whether a TeX distribution is installed and tell
  the owner what to install if not (MiKTeX or TeX Live).
- Figures and tables are `\input`/`\includegraphics` from
  `thesis/generated/`, produced by the experiment configs. A script
  `python -m drowsyfusion thesis-assets` regenerates all of them.

## Chapters

1. Einleitung — Motivation, Fragestellungen RQ1–RQ4, Aufbau.
2. Grundlagen und Stand der Forschung — physiology of drowsiness; ground
   truth measures (KSS, PVT, EEG); camera features (PERCLOS, EAR, blink
   dynamics, yawning/MAR, head pose/nodding); fusion levels and methods
   (weighted sums, fuzzy logic, Bayesian, Dempster–Shafer, machine
   learning); public datasets; research gap.
3. Ausgangssystem und Merkmalsanalyse — the baseline, review of the
   calculations, PLAN-02 results (RQ1).
4. Fusionsansätze — the seven approaches, normalisation, smoothing,
   level mapping (RQ2).
5. Versuchsdesign und Evaluationsmethodik — data, truth sources, metrics,
   statistics, perturbation suite.
6. Ergebnisse — combinations/weights/windows (RQ3), comparison (RQ4).
7. Diskussion — properties of the index, limitations (one person, staged
   drowsiness, annotation by one non-blinded annotator, population anchors),
   threats to validity.
8. Fazit und Ausblick.
Appendix: configuration listings, full tables, UI screenshots, study
protocol.

## Literature rule

Every reference is looked up (DOI/publisher page) and verified before it
enters `references.bib`; the bib entry carries the DOI or URL. No citation
from memory. Candidate anchors to verify include Wierwille et al. on PERCLOS,
Dinges & Grace (PERCLOS, 1998), Soukupová & Čech (EAR, 2016), Schleicher et
al. (2008, blink duration), Åkerstedt & Gillberg (KSS, 1990), Ghoddoosian
et al. (UTA-RLDD, 2019), Massoz et al. (DROZY, 2016) — confirm each.

## Definition of Done

- [ ] `latexmk` builds without errors or undefined references.
- [ ] Every number in the text is from `thesis/generated/` (no hand-typed
      results); a check script greps for digits in prose outside macros.
- [ ] Every bib entry verified.

Commit: `PLAN-09: thesis text, figures and verified bibliography`
