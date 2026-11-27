# Kamerabasierter Müdigkeitsindex durch Fusion visueller Merkmale

Abschlussarbeit: Entwicklung und Evaluation eines kombinierten
Müdigkeitsindex aus PERCLOS, Blinzelfrequenz und -dauer, langem
Augenschließen, Gähnen und Kopfhaltung.

**Stand:** Projektgerüst. Die Merkmalsextraktion ist aus dem Prototyp
`blink-detection-prototype` (v2.0, Commit `a6aeaa8`) unverändert nach
`baseline/` übernommen; alle 3502 Tests laufen dort grün. Die Arbeit selbst
(Fusion, Experimente, Evaluation, Oberfläche, Text) folgt den Plänen in
`plans/`.

## Einrichtung (Windows, Python 3.10)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r baseline\requirements.txt
.venv\Scripts\python.exe -m pip install -e "baseline[dev]" -e ".[dev]"
.venv\Scripts\python.exe baseline\scripts\fetch_model.py
.venv\Scripts\python.exe -m pytest
```

## Aufbau

| Ordner | Inhalt |
|---|---|
| `baseline/` | eingefrorene Merkmalsextraktion (`blinkdetect`) mit Aufnahmen und Referenzannotationen |
| `src/drowsyfusion/` | Merkmalscache, Fusionsansätze, Experimente, Evaluation, API |
| `frontend/` | Weboberfläche (React, TypeScript) |
| `experiments/` | Experimentkonfigurationen, aus denen jede Zahl der Arbeit entsteht |
| `thesis/` | Text der Arbeit (LaTeX, Deutsch) |
| `plans/` | Umsetzungspläne und Fortschritt |

---

# Camera-based drowsiness index through visual feature fusion

Thesis project: development and evaluation of a combined drowsiness index
from PERCLOS, blink frequency and duration, prolonged eye closure, yawning
and head posture.

**Status:** scaffold. Feature extraction is copied unchanged from the
`blink-detection-prototype` (v2.0, commit `a6aeaa8`) into `baseline/`, where
all 3502 tests pass. The thesis work (fusion, experiments, evaluation, UI,
text) follows the plans in `plans/`.

## Setup (Windows, Python 3.10)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r baseline\requirements.txt
.venv\Scripts\python.exe -m pip install -e "baseline[dev]" -e ".[dev]"
.venv\Scripts\python.exe baseline\scripts\fetch_model.py
.venv\Scripts\python.exe -m pytest
```

## Layout

| folder | content |
|---|---|
| `baseline/` | frozen feature extraction (`blinkdetect`) with recordings and reference annotations |
| `src/drowsyfusion/` | feature cache, fusion approaches, experiments, evaluation, API |
| `frontend/` | web UI (React, TypeScript) |
| `experiments/` | experiment configs every number in the thesis comes from |
| `thesis/` | thesis text (LaTeX, German) |
| `plans/` | implementation plans and progress |
