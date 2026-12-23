# Änderungen

## 1.0.0 (2026-12-23)

Erste vollständige Fassung.

- **Merkmale:** Zwischenspeicher der Messwerte je Bild, sechs Kernmerkmale und
  zehn Ergänzungen über einstellbare Zeitfenster; Prüfung der Berechnungen des
  Ausgangssystems.
- **Fusion:** gewichtetes Mittel, Potenzmittel, redundanzbereinigtes Mittel,
  Fuzzy-Regeln, naiver Bayes und Dempster-Shafer, dazu zwei überwachte Verfahren
  mit Schutz vor Datenlecks; drei Normierungen, Glättung und Stufen mit
  Hysterese.
- **Versuche:** Merkmalskombinationen, Gewichte, Zeitfenster, globale
  Sensitivität, Vergleich mit geschachtelter Auswahl, Robustheit, Gegenproben zur
  Länge der Aufnahmen und zu falsch erkannten Lidschlüssen.
- **Oberfläche:** laufende Messung, Aufnahmen, Fusionslabor, Versuche und
  Bewertung; Deutsch und Englisch, hell und dunkel.
- **Studie:** Leseprogramme für UTA-RLDD und DROZY, Aufzeichnung mit
  Selbstauskunft, Studienprotokoll.
- **Arbeit:** vollständiger Text; alle Ergebniszahlen stammen aus den Versuchen.
- `python -m drowsyfusion reproduce` berechnet alles neu, `start.bat` startet das
  Programm.

---

# Changelog

## 1.0.0 (2026-12-23)

First complete version.

- **Features:** per-frame feature cache, six core features and ten additions
  over adjustable time windows; review of the original system's calculations.
- **Fusion:** weighted mean, power mean, redundancy-corrected mean, fuzzy rules,
  naive Bayes and Dempster-Shafer, plus two supervised methods guarded against
  data leakage; three normalisations, smoothing and levels with hysteresis.
- **Experiments:** feature subsets, weights, time windows, global sensitivity,
  comparison with nested selection, robustness, counter-checks for recording
  length and falsely detected closures.
- **Interface:** live measurement, recordings, fusion lab, experiments and
  evaluation; German and English, light and dark.
- **Study:** readers for UTA-RLDD and DROZY, session recording with
  self-ratings, study protocol.
- **Thesis:** complete text; every result number comes from the experiments.
- `python -m drowsyfusion reproduce` recomputes everything, `start.bat` starts
  the program.
