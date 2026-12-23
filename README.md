# Kamerabasierter Müdigkeitsindex durch Fusion visueller Merkmale

Abschlussarbeit: *Entwicklung und Evaluation eines kamerabasierten
Müdigkeitsindex durch Fusion visueller Merkmale.* Aus dem Kamerabild werden
sechs Merkmale gemessen (PERCLOS, lange Lidschlüsse, Blinzeldauer, Gähnen,
Kopfnicken, Blinzelrate) und auf sechs verschiedene Arten zu einem Index von 0
bis 100 verbunden. Das Repository enthält das Programm, alle Versuche, die
Weboberfläche und den Text der Arbeit.

> **Was die Ergebnisse bedeuten.** Alle 25 Aufnahmen zeigen eine Person, die
> Müdigkeit **gespielt** hat. Die Zahlen beschreiben, wie sich die Verfahren
> verhalten. Sie belegen nicht, dass der Index echte Müdigkeit erkennt. Das
> Programm ist kein Medizinprodukt und nicht für den Einsatz am Steuer gedacht.

## Einrichtung (Windows, Python 3.10, Node 20 oder neuer)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r baseline\requirements.txt
.venv\Scripts\python.exe -m pip install -e "baseline[dev]" -e ".[dev]"
.venv\Scripts\python.exe baseline\scripts\fetch_model.py
npm --prefix frontend ci
npm --prefix frontend run build
```

`fetch_model.py` lädt das Gesichtsmodell von Google (etwa 4 MB).

## Programm starten

`start.bat` doppelt anklicken, oder:

```powershell
.venv\Scripts\python.exe -m drowsyfusion serve
```

Danach <http://localhost:8765> öffnen. Der Server ist nur von diesem Computer
erreichbar, und Bilder verlassen ihn nicht. Mit `--source 0` beginnt sofort eine
Messung mit der ersten Kamera, mit `--source aufnahme.mp4` eine mit einem Video.

| Seite | Zweck |
|---|---|
| Live | Messung mit Kamera oder Video, alle sechs Verfahren nebeneinander, Aufzeichnung für die Studie |
| Aufnahmen | Zeitverlauf einer Aufnahme mit Merkmalen, Ereignissen und Index |
| Fusionslabor | Gewichte, Fenster, Normierung, Regel und Glättung verändern und vergleichen |
| Experimente, Bewertung | Ergebnisse der Versuche ansehen |

## Ergebnisse und Arbeit neu berechnen

```powershell
.venv\Scripts\python.exe -m drowsyfusion reproduce
```

Der Befehl liest die Aufnahmen aus, führt alle Versuche aus `experiments/`
durch, schreibt Zahlen, Tabellen und Abbildungen nach `thesis/generated/` und
baut `thesis/main.pdf`. Für die PDF-Datei wird LaTeX mit `latexmk` und `biber`
gebraucht (TinyTeX, MiKTeX oder TeX Live); ohne LaTeX endet der Befehl vor diesem
Schritt. Nur Zahlen, Textprüfung und PDF:
`python -m drowsyfusion thesis-assets --pdf`.

**Die Videos sind nicht im Repository**, weil sie eine Person zeigen. Ohne sie
sind die Ergebnisse einsehbar, aber nicht neu berechenbar. Wer die Videos hat,
legt sie nach `baseline/recordings/`.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest
cd baseline; ..\.venv\Scripts\python.exe -m pytest; cd ..
npm --prefix frontend test
npm --prefix frontend run lint
```

## Daten

| Datensatz | Stand |
|---|---|
| `baseline` | 25 Aufnahmen einer Person, gespielte Müdigkeit. Annotationen von einem KI-Werkzeug, nicht verblindet, nicht unabhängig geprüft |
| `uta_rldd`, `drozy` | Leseprogramme vorhanden, Daten nicht. Sie müssen bei den Anbietern beantragt werden; Pfade in `config/datasets.json` eintragen (Vorlage: `config/datasets.example.json`) |
| `own` | eigene Aufzeichnungen mit Selbstauskunft (KSS) nach `study/protocol.md`; bisher keine |

`python -m drowsyfusion datasets` zeigt, was vorhanden ist.

## Grenzen

- Eine Person, gespielte Müdigkeit, kurze Aufnahmen: Nichts davon lässt sich auf
  andere Menschen übertragen.
- Die gestellt müden Aufnahmen sind länger als die wachen. Schon die Länge trennt
  beide Gruppen, die Kennwerte sind deshalb eher zu günstig.
- Kein Verfahren ist nachweisbar besser als das gewichtete Mittel des
  Ausgangssystems.
- Die Messung mit einer echten Kamera wurde nicht mit Personen erprobt, nur mit
  abgespielten Videos.
- Lernende Verfahren sind umgesetzt, aber mangels Daten nicht bewertet.

## Aufbau

| Ordner | Inhalt |
|---|---|
| `baseline/` | unveränderte Merkmalsextraktion (`blinkdetect`) aus dem Prototyp `blink-detection-prototype` (v2.0, Commit `a6aeaa8`) mit Referenzannotationen |
| `src/drowsyfusion/` | Merkmalsspeicher, Fusionsansätze, Versuche, Auswertung, API |
| `frontend/` | Weboberfläche (React, TypeScript) |
| `experiments/` | Konfigurationen, aus denen jede Zahl der Arbeit entsteht |
| `study/` | Protokoll für eine Studie mit Selbstauskunft |
| `thesis/` | Text der Arbeit (LaTeX) und erzeugte Ergebnisse |
| `plans/` | Umsetzungspläne und Fortschritt |

---

# Camera-based drowsiness index through visual feature fusion

Thesis project: development and evaluation of a camera-based drowsiness index.
Six features are measured in the camera image (PERCLOS, long closures, blink
duration, yawning, head nodding, blink rate) and combined into an index from 0
to 100 in six different ways. The repository holds the program, every
experiment, the web interface and the thesis text (German).

> **What the results mean.** All 25 recordings show one person who **acted**
> drowsy. The numbers describe how the methods behave. They do not show that
> the index detects real drowsiness. The program is not a medical device and
> not meant for use while driving.

## Setup (Windows, Python 3.10, Node 20 or later)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r baseline\requirements.txt
.venv\Scripts\python.exe -m pip install -e "baseline[dev]" -e ".[dev]"
.venv\Scripts\python.exe baseline\scripts\fetch_model.py
npm --prefix frontend ci
npm --prefix frontend run build
```

`fetch_model.py` downloads the face model from Google (about 4 MB).

## Start the program

Double-click `start.bat`, or:

```powershell
.venv\Scripts\python.exe -m drowsyfusion serve
```

Then open <http://localhost:8765>. The server can only be reached from this
computer and images never leave it. `--source 0` starts measuring with the
first camera at once, `--source recording.mp4` with a video.

| page | purpose |
|---|---|
| Live | measure with a camera or video, all six methods side by side, record sessions for the study |
| Recordings | timeline of one recording with features, events and index |
| Fusion lab | change weights, windows, normalisation, rule and smoothing, and compare |
| Experiments, Evaluation | browse the results |

## Recompute the results and the thesis

```powershell
.venv\Scripts\python.exe -m drowsyfusion reproduce
```

This reads the recordings, runs every experiment in `experiments/`, writes
numbers, tables and figures to `thesis/generated/` and builds
`thesis/main.pdf`. The PDF needs LaTeX with `latexmk` and `biber` (TinyTeX,
MiKTeX or TeX Live); without LaTeX the command stops before that step. Only
numbers, text check and PDF: `python -m drowsyfusion thesis-assets --pdf`.

**The videos are not in the repository** because they show a person. Without
them the results can be read but not recomputed. If you have them, put them in
`baseline/recordings/`.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest
cd baseline; ..\.venv\Scripts\python.exe -m pytest; cd ..
npm --prefix frontend test
npm --prefix frontend run lint
```

## Data

| dataset | state |
|---|---|
| `baseline` | 25 recordings of one person, acted drowsiness. Annotated by an AI tool, not blinded, not independently checked |
| `uta_rldd`, `drozy` | readers exist, data do not. Request them from their providers and enter the paths in `config/datasets.json` (template: `config/datasets.example.json`) |
| `own` | own sessions with self-ratings (KSS) following `study/protocol.md`; none so far |

`python -m drowsyfusion datasets` shows what is present.

## Limitations

- One person, acted drowsiness, short recordings: nothing here transfers to
  other people.
- The staged recordings are longer than the alert ones. Length alone separates
  the two groups, so the reported values are rather too favourable.
- No method is demonstrably better than the weighted mean of the original
  system.
- Measuring with a real camera has not been tried with people, only with
  played-back videos.
- Learning methods are implemented but not evaluated for lack of data.

## Layout

| folder | content |
|---|---|
| `baseline/` | unchanged feature extraction (`blinkdetect`) from `blink-detection-prototype` (v2.0, commit `a6aeaa8`) with reference annotations |
| `src/drowsyfusion/` | feature cache, fusion approaches, experiments, evaluation, API |
| `frontend/` | web interface (React, TypeScript) |
| `experiments/` | configs every number in the thesis comes from |
| `study/` | protocol for a study with self-ratings |
| `thesis/` | thesis text (LaTeX, German) and generated results |
| `plans/` | implementation plans and progress |
