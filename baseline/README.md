# Prototyp zur kamerabasierten Blinzelerkennung

*Deutsch (verbindliche Fassung) · [English version below](#camera-based-blink-detection-prototype)*

Erkennt über eine Webcam, ob die Augen geöffnet oder geschlossen sind, zählt
Blinzler, berechnet einen vereinfachten PERCLOS-Wert und erkennt lange
Mundöffnungen als mögliches Gähnen. Webcam oder aufgenommenes Video; alle
Messwerte lassen sich als CSV exportieren. Oberfläche, Demoskripte und Exporte sind
zweisprachig (Deutsch/Englisch, zur Laufzeit umschaltbar).

## Was das ist — und was nicht

**Das ist** eine Machbarkeitsdemonstration im Rahmen der Ausbildung: 14
Aufgabenpakete, von der Kameraanbindung bis zum ausgewerteten Testprotokoll,
jedes einzeln lauffähig.

**Das ist kein Medizinprodukt** und keine medizinisch belastbare
Müdigkeitserkennung. PERCLOS ist hier ein *vereinfachter* Kennwert; er wird
nicht gegen einen klinischen Goldstandard validiert, und aus keinem der
angezeigten Werte darf eine Aussage über Fahrtüchtigkeit, Gesundheit oder
Arbeitsfähigkeit abgeleitet werden. Das Verfahren fällt nicht unter die MDR.

## Einrichtung (Windows, Python 3.10)

```bash
py -3.10 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pip install -e ".[dev]"
.venv/Scripts/python.exe scripts/fetch_model.py
```

`requirements.txt` enthält die eingefrorenen Versionen, mit denen alle Zahlen
dieses Projekts gemessen wurden. `fetch_model.py` lädt `models/face_landmarker.task`
(3.758.596 Bytes) reproduzierbar herunter und prüft die SHA-256-Summe; die
Modelldatei wird bewusst nicht versioniert.

Danach die Selbstprüfung ausführen:

```bash
.venv/Scripts/python.exe scripts/step0_check.py --live
```

Sie muss `ERGEBNIS: BEREIT` melden. Prüft Versionen, Modelldatei,
MediaPipe-Graph, Kameras und — mit `--live` — ein kurzes echtes Kamerabild.

> **numpy bleibt auf `<2`.** MediaPipe stürzt mit numpy 2.x beim Import ab.
> Ebenso existiert `mp.solutions.face_mesh` ab MediaPipe 0.10.3x nicht mehr;
> verwendet wird ausschließlich die Tasks-API.

## Anwendung starten

```bash
.venv/Scripts/python.exe -m blinkdetect
```

Ablauf: **Start** drücken (die Kamera wird im Hintergrund geöffnet, das dauert
mit MSMF etwa 3,5 s). Danach beginnt die **geführte Kalibrierung** von selbst:
den Anweisungen über dem Bild folgen — zehn Sekunden normal blinzeln, dann
drei Sekunden Mund geschlossen, drei Sekunden Mund weit offen (siehe
*Kalibrierung*). Bis die Augenphase vorbei ist, arbeitet die Sitzung mit
Literaturwerten und sagt das auch; **Kalibrieren** wiederholt die Folge.
Aufgezeichnet wird ab **Start**; **Exportieren** legt die drei Dateien dort ab,
wo Sie sie haben möchten.

**Kamera wählen** zeigt jede angeschlossene Kamera mit Vorschaubild und
Gerätenamen (z. B. „Surface Camera Front“); ein Klick auf das richtige Bild
speichert die Wahl in `config/settings.json`, **Neu suchen** findet eine eben
angesteckte USB-Kamera. Solange nichts gewählt wurde, startet das Programm mit
der Kamera, deren Name sie als Frontkamera ausweist — die Infrarotkamera von
Windows Hello wird dabei nie gewählt.

**Videodatei öffnen** wertet eine Aufnahme (MP4, AVI, MOV, MKV, WMV, M4V)
statt der Kamera aus, in Aufnahmezeit statt Rechenzeit. Die Ergebnisse bleiben
nach dem Ende stehen, der CSV-Export nennt den Dateinamen in der Spalte
**Quelle**. **Kamera wählen** schaltet zurück auf die Kamera.

`Esc` oder `Q` schließt das Fenster.

Gegen eine Aufnahme über die Kommandozeile:

```bash
.venv/Scripts/python.exe -m blinkdetect --source recordings/reference_normal.mp4
.venv/Scripts/python.exe -m blinkdetect --lang en
```

## Die Aufgaben einzeln ausführen

Jede Aufgabe hat eine eigenständig lauffähige Demo, alle mit `--lang de|en`.
Messdemos akzeptieren `--source <Pfad|Index>`, Matrixdemos `--dir`;
`q` oder `Esc` beendet ein geöffnetes Fenster. Vor jeden Befehl gehört
`.venv/Scripts/python.exe`.

| Aufgabe | Befehl | Zeigt |
|---|---|---|
| 0 | `scripts/step0_check.py` | Umgebung, Modell, Graph und Kamera-Verfügbarkeit |
| 1 | `scripts/step1_webcam.py` | Livebild, Auflösung, gemessene Bildrate |
| 2 | `scripts/step2_landmarks.py` | Gesicht, beide Augen, Augenlandmarken |
| 3 | `scripts/step3_ear.py` | EAR links/rechts/Mittel, offen/geschlossen |
| 4 | `scripts/step4_blinks.py` | Zähler, Zustand, letzte Dauer, Blinzler/min |
| 5 | `scripts/step5_perclos.py` | PERCLOS, Zeitfenster, gültige Bilder |
| 6 | `scripts/step6_gui.py` | die vollständige Oberfläche |
| 7 | `scripts/step7_export.py` | CSV-Export ohne Oberfläche |
| 8 | `scripts/step8_eval.py` | Auswertung gegen die Referenzannotation |
| 9 | `scripts/step9_calibration.py` | geführte Kalibrierung, jeder Grenzwert mit Herkunft; `--compare`: feste gegen persönliche Grenzwerte |
| 10 | `scripts/step10_robustness.py` | Robustheitsmatrix, Fehlalarme, Signalwerte und fehlende Bedingungen |
| 11 | `scripts/step11_features.py` | Kopfhaltung, laufende Schließdauer, Warnung, Kopfabsenkungen, Zusammenfassung |
| 12 | `scripts/step12_fatigue.py` | Müdigkeitsindex, Ampel, Farbwechsel und Teilwerte; `--weights` gilt nur für diesen Lauf |
| 13 | `scripts/step13_evaluation.py` | v2-Sequenzen, Ereignisvergleich, Latenz, Verarbeitungstempo, CSV und PNG; fehlende A–E |

Beispiel:

```bash
.venv/Scripts/python.exe scripts/step4_blinks.py --source recordings/reference_normal.mp4 --lang de
```

Alle 14 auf einmal, ohne Tastendruck (benötigt den vollständigen lokalen Referenzclip):

```bash
.venv/Scripts/python.exe scripts/run_all_steps.py
```

## Aufbau

| Pfad | Inhalt |
|---|---|
| `src/blinkdetect/` | die gesamte Logik — ohne Tkinter, ohne Kamerazwang |
| `src/blinkdetect/ui/` | Tkinter-Oberfläche; nur hier wird ein Widget angefasst |
| `scripts/stepN_*.py` | je eine eigenständige Demo pro Aufgabe, nur Verdrahtung |
| `scripts/run_all_steps.py` | Regressionsdurchlauf über alle Demos |
| `tools/` | Entwicklerwerkzeuge (Kamerasonde, Annotation, Auswertung) |
| `tests/` | pytest; synthetische Signale und Aufnahmen, nie eine Kamera |
| `packaging/` | PyInstaller-Bauvorschrift für das Windows-Paket |
| `plans/` | die Umsetzungspläne und das Fortschrittsprotokoll |
| `recordings/*.truth.json` | Referenzannotationen — die Grundlage jeder Zahl im Testprotokoll |
| `config/settings.json` | materialisierte Kopie der Vorgaben aus `config.py` |

Architektur- und Signalverarbeitungsregeln stehen in [`CLAUDE.md`](CLAUDE.md),
die Begründung jeder Schwelle im Docstring neben der Konstante, die sie
festlegt; der Änderungsverlauf in [`CHANGELOG.md`](CHANGELOG.md).

## Technische Basis

- **MediaPipe Tasks API** — `FaceLandmarker` mit 478 Punkten inklusive Iris und
  den Ausdruckskoeffizienten `eyeBlinkLeft`/`eyeBlinkRight`. Inferenz median
  10,7 ms auf CPU am Livebild und 9,9 ms auf dem Referenzclip; die Kamera ist
  der Engpass, nie das Modell.
- **EAR — Eye Aspect Ratio.** Soukupová, T. & Čech, J. (2016): *Real-Time Eye
  Blink Detection using Facial Landmarks.* 21st Computer Vision Winter
  Workshop. Sechs Punkte je Auge, Verhältnis von Lidhöhe zu Augenbreite; durch
  die Bauart maßstabsunabhängig, der Kameraabstand geht also nicht ein.
- **PERCLOS.** Wierwille, W. W. et al. / NHTSA: Anteil der Zeit innerhalb eines
  gleitenden Fensters, in dem die Augen geschlossen waren. Verwendet wird die
  Industrievariante **P80** (geschlossen ab 80 % Lidbedeckung), hier als
  normierte Augenöffnung ≤ 0,20 umgesetzt.
- **Kopfhaltung** über `cv2.solvePnP` gegen ein Sechs-Punkte-Kopfmodell, um
  einen Blick nach unten von geschlossenen Augen zu unterscheiden.

## Datenschutz

- **Die gesamte Verarbeitung läuft lokal.** Es gibt keine Netzwerkverbindung
  außer dem einmaligen Modelldownload durch `scripts/fetch_model.py`.
- **Es wird kein Video gespeichert.** Die Anwendung schreibt ausschließlich
  Zahlen. Aufnahmen entstehen nur, wenn `tools/record_clip.py` bewusst
  aufgerufen wird.
- **Die CSV-Dateien enthalten Messwerte, keine Bilder** und keine biometrische
  Vorlage: Zeitstempel, EAR-Werte, Zähler, PERCLOS, Kopfwinkel. Das
  `_meta.json` hält Einstellungen und Kalibrierwerte fest.
- Die Sitzungsdateien liegen unter `data/` und sind von der Versionierung
  ausgenommen. Wer sie weitergibt, gibt Messwerte einer identifizierbaren
  Person weiter — das ist eine bewusste Entscheidung, keine Nebensache.

## Bekannte Grenzen

- **Blinzler unter ~70 ms sind nicht messbar.** Bei 30 B/s dauert ein Bild
  33 ms, die Mindestdauer entspricht also rund zwei Bildern. Das ist eine
  Grenze der Hardware und wird nicht wegkalibriert.
- **Ohne Kalibrierung** arbeitet der Prototyp mit Literaturwerten (offen 0,30 /
  geschlossen 0,10). Das funktioniert, ist aber nicht auf die Person
  zugeschnitten; die Oberfläche kennzeichnet solche Sitzungen.
- **Eine Kalibrierung ohne Blinzler wird abgelehnt.** Zehn Sekunden ohne
  Lidschluss ergeben keine brauchbare Trennung; der Prototyp sagt das, statt
  eine falsche Schwelle zu erfinden. Flache, aber echte Lidschläge (Brille,
  Seitenlicht) werden dagegen akzeptiert.
- **Die Blinzelschwellen folgen dem geöffneten Auge**, PERCLOS nicht: Wird das
  Auge im Laufe der Sitzung schmaler, rücken `t_close`/`t_open` nach, während
  PERCLOS an der Kalibrierung verankert bleibt.
- **Bei abgewandtem Kopf** (> 25° Gieren, > 20° Nicken) werden Bilder als
  ungültig gewertet und zählen nicht in den Nenner. Im vollen Profil geht das
  Gesicht ganz verloren.
- **25 Bedingungen sind aufgenommen und geprüft** (siehe *Robustheitsstudie*).
  `person2_normal`, `person3_normal` und `two_people` fehlen mit den dort
  genannten Gründen. `distance_150` ist jetzt annotiert; `dark` hat wegen
  unlesbarer Augen keine belastbare Ereignisreferenz.
- **Bei 30 B/s** gehen Lidschläge unter ~70 ms verloren, und ein Lidschlag über
  500 ms ist per Definition eine lange Schließung, kein Blinzler
  (`slow_blink`).
- **Gähnen, Sprechen und Lachen sind jetzt gemessen**, nicht medizinisch
  validiert. Fehlerhafte Mundphasen lassen die Kalibrierung weiterhin auf
  0,32 zurückfallen; die PLAN-12-Tabellen zeigen die tatsächliche Schwelle.
- **„Verschiedene Personen“ ist noch nicht gezeigt.** Alle Aufnahmen zeigen
  eine Person; der Vergleich fester und persönlicher Grenzwerte gilt für sie
  (siehe *Kalibrierung*).
- **Kopfhaltung und Kopfabsenkung sind nicht an echtem Einnicken gemessen**;
  die Grenzwinkel sind Anfangswahlen (siehe *Kopfhaltung*).
- **Kameranamen stammen aus DirectShow**, die Geräteindizes aus OpenCV. Beide
  zählen die Geräte in derselben Reihenfolge auf, das ist aber keine
  zugesicherte Eigenschaft von Windows; deshalb steht im Auswahldialog neben
  jedem Namen das Livebild, und das Bild entscheidet.
- **PERCLOS unter 50 % gültigen Bildern** wird als „—" plus Warnung angezeigt
  und nicht als Zahl.

## Tests

```bash
.venv/Scripts/python.exe -m pytest
```

3385 Tests, keiner davon braucht eine Kamera. Sie arbeiten mit synthetischen
Signalen und mit `recordings/reference_normal.mp4`.

## Gähnerkennung

Zusätzlich zu den ursprünglichen acht Aufgaben erkennt der Prototyp **lange Mundöffnungen als
mögliches Gähnen** — für die Müdigkeitsfrage ein zweites, unabhängiges Signal
neben PERCLOS.

- **Mouth Aspect Ratio (MAR)** — Mittel dreier innerer Lippenabstände
  (`82/87`, `13/14`, `312/317`) geteilt durch die Mundbreite (`61/291`). Wie der
  EAR ein Verhältnis zweier Längen im selben Gesicht, also unabhängig vom
  Kameraabstand. Die Punkte sind im Bild magenta markiert.
- **Ein Gähnen** ist eine Öffnung mit `MAR ≥ 0,32`, die mindestens **1,2 s**
  dauert; gezählt wird es **einmal**, wenn der Mund wieder zu ist. Ein Einbruch
  unter die Schwelle kürzer als **250 ms** beendet es nicht, damit ein
  einzelner verrutschter Punkt ein Gähnen nicht in zwei teilt. Alle Dauern in
  Millisekunden, wie beim Blinzeln.
- **Nicht an die Kopfhaltung gebunden**, anders als die Augen: beim Gähnen
  kippt der Kopf oft über die Nickgrenze nach hinten. Ausfälle bis 300 ms
  werden überbrückt, längere verwerfen die begonnene Öffnung.
- **Historischer Ausgangsbefund (vor PLAN-12):** auf den neun alten Aufnahmen
  dieses Projekts liegt der MAR bei geschlossenem Mund bei 0,003–0,02 (Median)
  und nie über 0,196 — **kein einziger Fehlalarm**. Eine Aufnahme mit echtem
  Gähnen gab es damals noch nicht; die Schwellen stammen aus dem Vorgängerprototyp
  und stehen in `config/settings.json` unter `yawn`. Die neuen Messungen für
  Gähnen, Sprechen und Lachen stehen unter *Offene Fragen und Befunde*.

Testplan für eine Person vor der Kamera (Aufnahme über
`tools/record_clip.py`, danach in der Oberfläche über **Videodatei öffnen**):

| Szenario | Erwartung |
|---|---|
| normales Sprechen, 30 s | kein Gähnen |
| Lachen, kurz und länger | möglichst kein Gähnen |
| Mund 0,3–0,8 s öffnen | kein Gähnen |
| schwaches / starkes Gähnen > 1,2 s | genau ein Gähnen |
| Gähnen mit Neigen und Drehen des Kopfes | ein Gähnen oder klarer Erkennungsausfall |

Zählen Sprechen oder Lachen mit, zuerst `min_open_ms` auf 1500–2000 erhöhen;
wird schwaches Gähnen übersehen, `mar_threshold` schrittweise auf 0,28–0,30
senken — und jede Änderung gegen dieselben Aufnahmen prüfen.

## Kalibrierung (Aufgabe 9)

Jede Sitzung beginnt mit einer **geführten Kalibrierung** — in der Oberfläche
von selbst bei **Start** (`ui.calibrate_on_start`), in `step9` und `step11`
standardmäßig. **Kalibrieren** startet die ganze Folge neu. Über dem Bild
steht jeweils die Anweisung mit Fortschritt:

| Phase | Dauer | Anweisung | Gemessen |
|---|---|---|---|
| Augen | 10 s | auf den Bildschirm schauen, normal blinzeln | EAR, Gieren, Nicken |
| Mund geschlossen | 3 s | entspannen, Mund geschlossen | MAR |
| Mund geöffnet | 3 s | Mund weit öffnen, wie beim Gähnen | MAR |

Vor jeder Mundphase liegt **1 s Pause**, deren Bilder verworfen werden: die
Person liest die neue Anweisung und bewegt sich. Die Augenphase ist die
bisherige Kalibrierung, unverändert — die Referenzaufnahme ergibt weiterhin
**offen 0,2996 / geschlossen 0,0801**, 41 Blinzler und PERCLOS 16,4 % in
`step5`. Gezählt wird ab dem Ende der Augenphase wie bisher; während der
Mundphasen ruht nur die Gähnerkennung, sonst würde das verlangte weite Öffnen
als Gähnen zählen.

**Abgeleitete Grenzwerte:**

- Augen wie bisher: `T_close = EAR_zu + 0,35·Trennung`,
  `T_open = EAR_zu + 0,55·Trennung`, PERCLOS-Kriterium P80.
- Mund: `MAR_zu` = Median der geschlossenen Phase, `MAR_offen` =
  90. Perzentil der geöffneten (der weiteste Teil, nicht die Rampe),
  **Gähnschwelle = MAR_zu + 0,6 · (MAR_offen − MAR_zu)**.
- Neutrale Kopfhaltung = Median von Gieren und Nicken über die Augenphase.

**Absicherungen und Rückfall.** Jeder Teil fällt einzeln zurück: die Augen
auf die Literaturwerte (wie bisher), der Mund auf die feste Schwelle 0,32,
wenn er sich um weniger als **0,15** geöffnet hat, die neutrale Haltung auf
(0°, 0°), wenn weniger als die Hälfte der Augenphasen-Bilder eine Kopfhaltung
hat. **Auf den neun alten Aufnahmen fällt der Mund zurück** — sie sind
älter als die Mundphasen, der Mund bleibt darin geschlossen (Öffnung 0,012
auf der Referenzaufnahme). Das Programm sagt das in der Statuszeile, und
`step9` druckt es aus.

**Deutung der Aufgabe.** Verlangt ist ein „normal geöffneter Mund“. Ein normal
geöffneter Mund (Sprechen) darf aber gerade **kein** Gähnen sein. Die
Kalibrierung fragt deshalb nach der weiten Öffnung eines Gähnens und legt die
Schwelle auf 60 % des Weges dorthin. Ob Sprechen und Lachen darunter bleiben,
zeigt jetzt PLAN-12 an eigenen Aufnahmen (`talking`, `laughing`) unter
*Offene Fragen und Befunde*, ohne die Vorgaben nachzujustieren.

**Automatisch und manuell.** Das Feld **Grenzwerte** unter dem EAR-Verlauf
zeigt alle sechs Grenzwerte mit ihrem automatischen Wert, einem Eingabefeld
für einen eigenen Wert und **↺ auto**; ein Etikett sagt `auto`, `manuell`
oder `Literatur` (Rückfallwert).

| Grenzwert | automatisch aus | wirkt auf |
|---|---|---|
| Schließschwelle (EAR) | Kalibrierung, dem offenen Auge nachgeführt | Blinzelautomat |
| Öffnungsschwelle (EAR) | ebenso | Blinzelautomat |
| PERCLOS geschlossen (EAR) | Kalibrierung (P80) | PERCLOS |
| Gähnschwelle (MAR) | Mundkalibrierung, sonst 0,32 | Gähnautomat |
| Warnung nach (ms) | `blink.long_closure_warn_ms` | Warnung lange Schließung |
| Kopfabsenkung ab (°) | `posture.head_drop_deg` | Kopfabsenkung |

Ein manueller Wert **friert** seinen Grenzwert ein (die Nachführung bewegt
Schließ- und Öffnungsschwelle nicht mehr, solange eine davon manuell ist); ein
Wert, der die Hysterese umkehren würde (Öffnungs- ≤ Schließschwelle), wird
**mit Meldung abgelehnt**, nicht still geklemmt; eine neue Kalibrierung
ersetzt nur die automatischen Werte. Manuelle Werte gehören zu einer Person
in einer Sitzung: sie landen **nicht** in `settings.json`, aber mit dem
automatischen Wert daneben im `_meta.json` der Sitzung.

**Feste gegen persönliche Grenzwerte.** `step9_calibration.py --compare`
wertet jede annotierte Aufnahme zweimal aus — mit den festen Literaturwerten
ohne Kalibrierung und Nachführung, und mit der geführten Kalibrierung — und
bewertet beide über **dieselbe Spanne** nach der Kalibrierung. Ergebnis
(`data/threshold_comparison.csv`):

| Aufnahme | Bedingung | Person | Grenzwerte | Messdauer (s) | Treffer (TP) | Fehlalarme (FP) | Verpasst (FN) | Präzision | Trefferquote | F1 | Personen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dim.mp4 | dim | P1 | fest | 40,2 | 30 | 0 | 3 | 1,000 | 0,909 | 0,952 | 1 |
| dim.mp4 | dim | P1 | persönlich | 40,2 | 32 | 1 | 1 | 0,970 | 0,970 | 0,970 | 1 |
| glasses_off.mp4 | glasses_off | P1 | fest | 40,3 | 20 | 0 | 1 | 1,000 | 0,952 | 0,976 | 1 |
| glasses_off.mp4 | glasses_off | P1 | persönlich | 40,3 | 21 | 0 | 0 | 1,000 | 1,000 | 1,000 | 1 |
| glasses_on.mp4 | glasses_on | P1 | fest | 40,4 | 2 | 0 | 22 | 1,000 | 0,083 | 0,154 | 1 |
| glasses_on.mp4 | glasses_on | P1 | persönlich | 40,4 | 23 | 0 | 1 | 1,000 | 0,958 | 0,979 | 1 |
| headmove.mp4 | headmove | P1 | fest | 40,3 | 19 | 0 | 2 | 1,000 | 0,905 | 0,950 | 1 |
| headmove.mp4 | headmove | P1 | persönlich | 40,3 | 19 | 0 | 2 | 1,000 | 0,905 | 0,950 | 1 |
| reference_normal.mp4 | normal | P1 | fest | 35,5 | 41 | 0 | 1 | 1,000 | 0,976 | 0,988 | 1 |
| reference_normal.mp4 | normal | P1 | persönlich | 35,5 | 41 | 0 | 1 | 1,000 | 0,976 | 0,988 | 1 |
| occlusion.mp4 | occlusion | P1 | fest | 40,7 | 17 | 0 | 0 | 1,000 | 1,000 | 1,000 | 1 |
| occlusion.mp4 | occlusion | P1 | persönlich | 40,7 | 17 | 0 | 0 | 1,000 | 1,000 | 1,000 | 1 |
| sidelight.mp4 | sidelight | P1 | fest | 40,4 | 12 | 0 | 5 | 1,000 | 0,706 | 0,828 | 1 |
| sidelight.mp4 | sidelight | P1 | persönlich | 40,4 | 17 | 11 | 0 | 0,607 | 1,000 | 0,756 | 1 |
| slow_blink.mp4 | slow_blink | P1 | fest | 40,4 | 0 | 0 | 17 | 0,000 | 0,000 | 0,000 | 1 |
| slow_blink.mp4 | slow_blink | P1 | persönlich | 40,4 | 1 | 0 | 16 | 1,000 | 0,059 | 0,111 | 1 |

Gelesen: persönlich gewinnt deutlich bei `glasses_on` (F1 0,154 → 0,979 —
die flachen Lidschläge hinter der Brille erreicht die feste Schließschwelle
nicht), dazu bei `dim` und `glasses_off`; gleich bei `normal`, `occlusion`
und `headmove`. Bei `sidelight` verliert persönlich an F1 (0,828 → 0,756): die
elf zusätzlichen Treffer sind dieselben Kandidaten für eine Nachannotation wie
in v1.4. `slow_blink` ist für beide fast leer, weil Lidschläge über 500 ms per
Definition lange Schließungen sind (siehe *Längeres Augenschließen*). Nur
**acht** historische Zeilenpaare. Der aktuelle Vergleich enthält auch
`distance_150` und die neuen Bedingungen; siehe *Offene Fragen und Befunde*.

**Einschränkung:** alle Aufnahmen zeigen **eine Person** (Spalte
*Personen* = 1). Die Tabelle belegt also den Unterschied zwischen festen und
persönlichen Grenzwerten *für diese Person unter acht historischen Bedingungen*, nicht
„für verschiedene Personen“ — das kommt erst mit den Aufnahmen
`person2_*`/`person3_*` aus PLAN-12. Ein synthetischer Test
(`tests/test_evaluate.py`) zeigt den Mechanismus an drei simulierten
Augenformen (offen 0,22 / 0,30 / 0,36): mit festen Werten sinkt der Recall
beim schmalen Auge auf 0,333, mit persönlichen bleibt er bei allen dreien bei
1,000. Das ist ein Beleg für die Methode, nicht für echte Personen.

## Längeres Augenschließen (Aufgabe 11a)

Eine Schließung über **500 ms** (`blink.max_blink_ms`) ist kein Blinzler,
sondern eine **lange Schließung** und wird einmal gezählt, wenn das Auge
wieder offen ist — mit Beginn, Dauer und laufender Nummer (Ereignisdatei,
`step11`). Zusätzlich zeigt der Prototyp die **laufende Schließdauer** und
löst eine **Warnung** aus, sobald das Auge **1000 ms** geschlossen ist
(`blink.long_closure_warn_ms`, im Feld *Grenzwerte* einstellbar): noch
**während** die Augen zu sind, in der Statuszeile direkt unter „kein
Gesicht“ — eine Warnung nach dem Öffnen käme zu spät.

Zwei Schwellen, bewusst getrennt: **500 ms ist Physiologie** (ein Lidschlag
dauert nicht länger) und entscheidet, was als lange Schließung *eingestuft*
wird; **1000 ms ist eine Wahl des Nutzers** und entscheidet, wann *gewarnt*
wird. Auf `slow_blink.mp4` (bewusst langsame Lidschläge) ergeben sich
**16 lange Schließungen von 639–1143 ms, eine davon erreicht die Warnung**.
Auf `headmove.mp4` entstehen drei lange Schließungen (1,9–4,5 s, alle mit
Warnung) während der Kopfdrehungen: der Automat wird nur mit gültigen Bildern
gefüttert, und eine Schließung, die beim Wegdrehen beginnt, hält über die
ungültige Strecke. Ob das echte Lidschlüsse oder Verkürzungseffekte der
Drehung sind, zeigen die neuen Kontaktbögen: drei Fehlalarme, siehe Robustheitsstudie.

## Kopfhaltung (Aufgabe 11b)

Fünf Klassen, **relativ zur neutralen Haltung** der Person: `gerade`,
`nach links gedreht` / `nach rechts gedreht` (Gieren ≥ 15°), `nach unten
geneigt` / `nach oben geneigt` (Nicken ≥ 12°); ohne Kopfhaltung `unbekannt`.
Liegen beide Achsen über der Grenze, gewinnt das größere Verhältnis zur
jeweiligen Grenze. Verlassen wird eine Klasse erst 3° innerhalb der Grenze
(Hysterese), sonst flackert ein bei 15° ± 1° gehaltener Kopf.

**Relativ**, weil Menschen unterschiedlich hoch zur Kamera sitzen: auf
`headmove.mp4` liest die Person beim Blick auf den Bildschirm schon −5° bis
−9° Nicken. **Links und rechts sind anatomisch** — die eigene Seite der
Person, wie bei den Augen. Beide Vorzeichen sind **an `headmove.mp4`
gemessen** und durch einen Test festgehalten: Gieren > 0 ist die linke Seite
der Person (Bild 668: +56°, die Nasenspitze 0,77 Augenabstände zur größeren
Bild-x des ungespiegelten Bildes), Nicken > 0 ist oben (Bild 299: +6,5°, Kinn
gehoben).

**Kopfabsenkung.** Der Kopf mehr als **15°** unter neutral für mindestens
**2 s** zählt als eine Absenkung, einmal an ihrem Ende nach **300 ms** wieder
darüber. Kürzere Blicke (Tastatur) zählen nicht. Die Erkennung ist bewusst
**nicht** an die Kopfhaltungsgrenze gebunden — die schließt genau diese Bilder
aus —, ein Gesichtsverlust über 300 ms bricht eine Absenkung aber ohne Zählung
ab.

**Taugt sie als Müdigkeitsmerkmal? Die offene Frage.** *Dafür:* Einnicken ist
ein Kopf, der langsam sinkt und unten bleibt, und es ist sichtbar, selbst wenn
die Augen gar nicht mehr messbar sind — die Kopfhaltungsgrenze macht aus der
Sicht der Augen eine einschlafende Person unsichtbar. *Dagegen:* Lesen auf
dem Tisch, das Telefon, Tippen mit Blick auf die Tastatur neigen den Kopf
genauso weit und genauso lange. Die Dauer trennt einen Blick von einer
Absenkung, aber nicht Lesen von Schlafen. Allein sagt die Absenkung also „der
Kopf ist unten“, nicht „die Person ist müde“; sinnvoll wird sie erst zusammen
mit den Augen (PLAN-11). Der Vergleich steht jetzt unter *Offene Fragen und Befunde*;
auf den alten
Aufnahmen gibt es **keine** Absenkung (`headmove.mp4`: 0).

## Neue Parameter (PLAN-10)

| Parameter | Vorgabe | Herkunft |
|---|---|---|
| `calibration.mouth_closed_s` | 3,0 s | Anfangswahl; 90 Bilder bei 30 B/s |
| `calibration.mouth_open_s` | 3,0 s | Anfangswahl |
| `calibration.phase_gap_s` | 1,0 s | Anfangswahl: Zeit zum Lesen und Bewegen |
| `calibration.yawn_factor` | 0,6 | Anfangswahl, gemessen in PLAN-12 |
| `calibration.min_mouth_separation` | 0,15 | Anfangswahl; geschlossener Mund auf allen Aufnahmen ≤ 0,196 |
| `posture.turn_deg` | 15° | Anfangswahl, gemessen in PLAN-12 |
| `posture.tilt_deg` | 12° | Anfangswahl, unter der Kopfhaltungsgrenze 20° |
| `posture.hysteresis_deg` | 3° | Anfangswahl |
| `posture.head_drop_deg` | 15° | Anfangswahl, gemessen in PLAN-12 |
| `posture.head_drop_min_ms` | 2000 ms | Anfangswahl: Blick zur Tastatur < 1 s |
| `posture.head_drop_release_ms` | 300 ms | wie die Gähnerkennung |
| `blink.long_closure_warn_ms` | 1000 ms | Anfangswahl, Wahl des Nutzers |
| `ui.calibrate_on_start` | `true` | jede Sitzung kalibriert von selbst |

## Müdigkeitsindex / Fatigue index (Aufgabe 12)

Der regelbasierte Index ist `100 × Σ(Gewicht × Teilwert) / ΣGewicht` über
verfügbare Merkmale. Jeder Teilwert steigt linear von 0 am Normalanker auf 1
am schweren Anker und wird begrenzt. Gewichte sind relativ, keine verpflichtend
auf 100 summierten Prozente. Dies ist ein Machbarkeitsprototyp, kein nach MDR
medizinisches Gerät und kein validierter Nachweis von Müdigkeit oder Fahrtüchtigkeit.

| Merkmal | Fenster | Normal → schwer | Gewicht | Begründung |
|---|---|---|---|---|
| PERCLOS P80 | 60 s | 0,075 → 0,15 | 30 | Höchstes Gewicht: validierte Müdigkeitsliteratur (Wierwille/Dinges), üblicher Grenzwert 0,15 |
| Lange Augenschließungen | 120 s | 0 → 3 | 20 | Direkter Hinweis: >500 ms bereits auffällig, drei in zwei Minuten deutlich |
| Mittlere Blinzeldauer | 60 s | 150 → 400 ms | 15 | Wach etwa 100–200 ms, bei Müdigkeit länger (Schleicher et al. 2008) |
| Gähnen | 300 s | 0 → 3 | 15 | Seltenes Ereignis, deshalb langes Fenster |
| Kopfsenken | 300 s | 0 → 2 | 10 | Einnicken, aber Lesen sieht ähnlich aus |
| Blinzelrate | bestehende Rate/min | 20 → 35/min | 10 | Schwächster Hinweis: auch trockene Luft, Bildschirm und Sprechen erhöhen sie |

| Index | Stufe/Farbe | Bedeutung |
|---|---|---|
| unter 31 | GREEN / grün | keine auffälligen Müdigkeitsmerkmale |
| ab 31, unter 61 | YELLOW / gelb | erste bzw. zunehmende Müdigkeitsmerkmale |
| ab 61 | RED / rot | deutliche Müdigkeitsmerkmale |
| nicht verfügbar | UNKNOWN / grau, „—“ | zu wenig gültige Messzeit |

Aufstieg erfolgt sofort; Abstieg benötigt vier Punkte unter der Untergrenze
(Gelb unter 27, Rot unter 57). Ein laufendes `long_closure_warning` erzwingt
sofort Rot, auch während des Aufwärmens; der Override verschwindet beim Öffnen.
Der Index benötigt zuerst 30 s gültige Zeit nach der Augenkalibrierung. Weniger
als 50 % gültige Zeit im beobachteten Fenster macht ein Merkmal unverfügbar;
Blinzeldauer und Rate benötigen zusätzlich drei Blinzler. Verfügbares Gewicht
unter 50 % des eingeschalteten Gesamtgewichts ergibt „—“. Fenster berücksichtigen
Zeitstempel, nicht Bildzahlen. Mund und Kopf bleiben unabhängig vom Augen-Posegate.

**Gewichtung…** öffnet sechs ganzzahlige Regler von 0 bis 100 mit Vorschau der
Anteile. 0 schaltet das Merkmal ab; alle 0 werden abgelehnt. **Standard** stellt
die Werte oben wieder her. **Speichern** schreibt über `Settings.save()` nach
`config/settings.json` und ändert den Worker auf dem nächsten Bild; die Fenster
bleiben erhalten. Ampel, Text, Index und sechs Beitragsbalken sind im Hauptfenster;
unverfügbare Balken sind grau. CSV enthält Index, Stufe, Override und Teilwerte,
die Metadaten protokollieren Farbwechsel und Maximum.

Die Kombination hat Grenzen:

- **Korrelation:** PERCLOS, lange Schließungen und Blinzeldauer stammen vom
  selben EAR. Brillenreflexe oder Zusammenkneifen zählen damit dreifach; zusammen
  haben sie 65 von 100 Gewichtspunkten. Es gibt keine Dekorrelation.
- **Zeitskalen:** PERCLOS reagiert in Sekunden, Gähnen in Minuten. Die bewusst
  verschiedenen Fenster machen den Index bei manchen Merkmalen verzögert.
- **Fehlende Merkmale:** Renormierung verdeckt fehlende Merkmale. Graue Balken
  zeigen sie; die Deckungs- und Gewichtsregel stoppt bei zu wenig Evidenz.
- **Mittelung:** Ein eindeutiges Einzelereignis wird verdünnt. Der Override für
  langes Augenschließen verhindert das für diese Warnung.
- **Andere Ursachen:** Sprechen erhöht die Rate, Lesen senkt den Kopf, Lachen
  öffnet den Mund. Messwerte stehen unter *Offene Fragen und Befunde*.
- **Persönliche Basis:** Die Anker sind Populationswerte; nur Augen- und
  Mundgrenzwerte sind persönlich. Eine persönliche wache Blinzelrate braucht
  zuerst mehrere Minuten wacher Messdaten.
- **Keine Müdigkeitswahrheit:** Der Index ist nicht validiert. Angepasste oder
  gelernte Gewichte benötigen beschriftete Müdigkeitsdaten, die hier fehlen.

```bash
.venv/Scripts/python.exe scripts/step12_fatigue.py --source recordings/reference_normal.mp4 --lang de
.venv/Scripts/python.exe scripts/step12_fatigue.py --source recordings/slow_blink.mp4 --lang en
.venv/Scripts/python.exe scripts/step12_fatigue.py --source recordings/reference_normal.mp4 --weights perclos=0,yawn=15
```

Die Referenz enthält absichtlich etwa 69 Blinzler/min: ihr Raten-Teilwert ist
deshalb 1, ohne Anpassung des Ankers. Maximum **40,88** (gelb); `slow_blink`
erreicht **66,67** (rot), einschließlich einer Warnung vor Ende des Aufwärmens.
Das sind Messungen am Aufnahmeinhalt, keine Müdigkeitsvalidierung.

## Evaluierung (Aufgabe 13, Code)

Wahrheit v1 mit `blinks`-Zeitpunkten bleibt unverändert lesbar. Wahrheit v2
ergänzt `sequence`, `person`, `long_closures`, `yawns`, `head_drops`:

```json
{"version":2,"clip":"seq_C_long_closures.mp4","sequence":"C","person":"P1",
 "fps":29.7,"frame_count":1800,"annotator_note":"marked with tools/annotate.py",
 "blinks":[1.20,3.41],"long_closures":[[12.3,14.9]],"yawns":[[40.1,45.6]],
 "head_drops":[[70.0,73.5]]}
```

`tools/annotate.py <clip> --speed 0.5`: SPACE markiert weiterhin einen Blinzler;
L/Y/H markieren Start und Ende von langem Augenschließen/Gähnen/Kopfsenken.
BACKSPACE macht die letzte Eingabe rückgängig. Ein offenes Intervall bei EOF
oder Speichern ist ein Fehler; bestehende v2-Intervalle bleiben erhalten.
Kontaktblatt-Annotation ist erlaubt und muss in `annotator_note` genannt sein.
Intervalle passen bei Überlappung mit der um beidseitig 0,5 s erweiterten
Referenz; größter Überlapp gewinnt, jedes Ereignis nur einmal. Blinzler behalten
den bisherigen Punktmatcher. Kalibrierzeit wird aus der Bewertung entfernt.

Latenz ist der **Meldezeitpunkt** minus Referenzstart, zusätzlich Meldezeitpunkt
minus Referenzende und die erste Warnung minus Start bei langen Schließungen.
Blinzler-Wahrheit hat nur Zeitpunkte: wahres Ende und Latenz nach Ende bleiben
leer; die Startlatenz ist dort relativ zum markierten Zeitpunkt. Eine echte
Start/End-Auswertung braucht entsprechende zusätzliche Referenzinformation.
Verarbeitungs-FPS sind Bilder geteilt durch Wandzeit beim schnellen Dateidekodieren;
Aufnahme-FPS stehen separat daneben. Sie ersetzen nicht die gemessenen
**29,7 FPS** der Livekamera.

```bash
.venv/Scripts/python.exe scripts/step13_evaluation.py --dir recordings --lang de --dialect excel_de
```

Jede `seq_*`-Aufnahme mit Wahrheit v2 liefert vier Zeilen mit Referenzanzahl,
TP/FN/FP, Recall, Präzision, F1, mittlerer/medianer Latenz, Verarbeitungstempo,
Indexmaximum und Zeit pro Stufe. `data/evaluation.csv` folgt dem gewählten Dialekt;
`data/evaluation.png` ist ein zweisprachig beschriftbares Pillow-Balkendiagramm.
`evaluation.markdown_summary()` erzeugt die entsprechende README-Tabelle.
Fehlende Sequenzen A–E werden genannt; ohne solche Aufnahmen endet Schritt 13
erfolgreich mit einer ausdrücklichen Leermeldung. Die Messungen stehen jetzt
unter *Evaluierung des Gesamtsystems*.

## Testprotokoll

Jede Zeile ist eine echte Aufnahme, bildgenau annotiert
(`recordings/*.truth.json`) und mit ±300 ms eins zu eins zugeordnet; das
Kalibrierfenster ist aus beiden Listen herausgeschnitten.

| Bedingung | Referenz | erkannt | TP / FP / FN | Präzision | Trefferquote | F1 | PERCLOS |
|---|---|---|---|---|---|---|---|
| normal | 42 | 41 | 41 / 0 / 1 | 1,000 | 0,976 | **0,988** | 16,4 % |
| dim | 33 | 33 | 32 / 1 / 1 | 0,970 | 0,970 | **0,970** | 19,8 % |
| glasses_off | 21 | 21 | 21 / 0 / 0 | 1,000 | 1,000 | **1,000** | 5,2 % |
| glasses_on | 24 | 23 | 23 / 0 / 1 | 1,000 | 0,958 | **0,979** | 6,1 % |
| headmove | 21 | 19 | 19 / 0 / 2 | 1,000 | 0,905 | **0,950** | 23,1 % |
| occlusion | 17 | 17 | 17 / 0 / 0 | 1,000 | 1,000 | **1,000** | 4,4 % |
| sidelight | 17 | 28 | 17 / 11 / 0 | 0,607 | 1,000 | **0,756** | 9,7 % |
| slow_blink | 17 | 1 | 1 / 0 / 16 | 1,000 | 0,059 | 0,111¹ | 27,2 % |

¹ beabsichtigt: alle absichtlich gehaltenen Schließungen dauern über 500 ms und
werden korrekt als lange Schließungen gezählt, nicht als Blinzler.

**Offen bei `sidelight`:** Die elf Fehlalarme fallen alle mit einem
Blinzelkoeffizienten des Modells von 0,37–0,66 zusammen und sind flach. Die
Annotation dieser Aufnahme wurde per Schwellenwertsuche vorgeschlagen; flache
Lidschläge unter der Suchschwelle konnte sie nicht finden. Die Stellen sind
Kandidaten für eine Nachannotation, keine bestätigten Fehler — die Referenz
wurde bewusst nicht angepasst.

Nachrechnen (schreibt `data/testprotokoll.csv`):

```bash
.venv/Scripts/python.exe scripts/step8_eval.py
```

## Robustheitsstudie

25 vorhandene Aufnahmen, 28 geplante Bedingungen; 4 zuverlässig, 1 eingeschränkt, 20 nicht zuverlässig/einmal ohne auswertbare Ereignisreferenz. Fehlende Bedingungen sind Lücken, keine Messzeilen der CSV.

**Grenzen:** ✅ zuverlässig bei Blink-F1 ≥0,90, brauchbarem Augenstatus und keinem falschen Gähn-/Schließ-/Kopfabsenkalarm; ◑ eingeschränkt mit benanntem Problem; ❌ nicht zuverlässig bei F1 <0,75 oder falschem Alarm, der ROT auslöst. Nicht auswertbare Referenz ebenfalls ❌, ohne erfundenes F1. Augenstatus: gemessene EAR-Trennung ≥`signal.min_separation=0,08` und offene Standardabweichung strikt <25 % der Trennung. Abgelehnte Kalibrierung liefert keine gemessene Trennung, kein behauptetes 0,200 aus Literaturmodi.

Gesicht/Brücke beziehen sich auf **alle dekodierten Frames**, getrennt, in %. Pose-ungültig zählt erkannte Gesichter mit ungültiger Pose relativ zu allen Frames; Gesichtsverlust ist kein beobachteter Posefehler. EAR nach Augenphase: offene Stichproben ohne Referenzblinzler ±0,25 s und lange Schließintervalle, nicht anhand des Detektorlabels ausgewählt. L/Y/H = lange Schließung/Gähnen/Kopfsenken. Null Referenz bei Intervallen: FP entscheidend, keine erfundene Erkennungsrate. Ampelzeiten ganze Aufnahme. ROT auf Wachkontrollen gilt als falsch; bei gestellten Müdigkeitshinweisen beweist eine gewarnte, nicht zugeordnete lange Schließung ein falsches Override.

| Bedingung | Gesicht/Brücke % | EAR Trennung/Streuung | Augen brauchbar | Blink-F1 | FP L/Y/H | ROT s | Urteil | Befund |
|---|---|---|---|---|---|---|---|---|
| `closures` | 100,000/0,000 | —/0,039 | nein | 0,692 | 4/1/0 | 4,332 | ❌ nicht zuverlässig | Sechs lange Schließungen getroffen, aber vier zusätzliche Schließalarme, ein Kalibrier-Gähnalarm und F1 0,692; Augenkalibrierung verworfen. |
| `dark` | 94,400/1,333 | —/0,028 | nein | — | —/—/— | 0,000 | ❌ nicht zuverlässig | Gamma-Kontaktbögen zeigen keine auflösbaren Lidgrenzen; keine belastbaren Ereignismarken, kein behauptetes F1. |
| `dim` | 100,000/0,000 | 0,236/0,082 | nein | 0,970 | 2/0/0 | 2,542 | ❌ nicht zuverlässig | F1 0,970, aber zwei falsche lange Schließungen; Streuung 0,082 über 25 % von 0,236 und Min EAR offen 0,044. |
| `distance_100` | 100,000/0,000 | 0,181/0,060 | nein | 0,963 | 1/1/0 | 4,441 | ❌ nicht zuverlässig | F1 0,963, aber je ein falscher Schließ-/Gähnalarm; Streuung 0,060 über 25 % von 0,181, Gieren bis 35,668°. |
| `distance_150` | 10,926/7,662 | 0,096/0,035 | nein | 0,000 | 1/0/0 | 4,402 | ❌ nicht zuverlässig | Kleine Augenausschnitte, häufige Gesichtsausfälle, keine getroffenen Blinzler; Streuung 0,035 gegenüber Trennung 0,096, unsicherere Referenz. |
| `distance_40` | 100,000/0,000 | 0,204/0,043 | ja | 0,700 | 1/1/0 | 1,209 | ❌ nicht zuverlässig | F1 0,700 ohne falsche Blinzler, aber je ein Schließ-/Gähnalarm; Min EAR bei nominal offenen Augen 0,041. |
| `gaze_down` | 100,000/0,000 | 0,218/0,091 | nein | 0,727 | 4/1/0 | 17,468 | ❌ nicht zuverlässig | Beim Lesen Min EAR offen 0,018, Streuung 0,091 und vier falsche Schließungen; kein falsches Kopfsenken. |
| `gaze_lr` | 100,000/0,000 | 0,137/0,059 | nein | 0,889 | 2/1/0 | 2,789 | ❌ nicht zuverlässig | Seitlicher Blick: Streuung 0,059 gegenüber Trennung 0,137, F1 0,889 und zwei falsche Schließungen. |
| `gaze_ud` | 100,000/0,000 | 0,218/0,079 | nein | 0,400 | 4/0/0 | 6,690 | ❌ nicht zuverlässig | Sichtbare Iris bei Abwärtsblick, aber Min EAR offen 0,028, F1 0,400 und vier falsche Schließungen. |
| `glasses_off` | 100,000/0,000 | 0,175/0,010 | ja | 1,000 | 0/0/0 | 0,000 | ✅ zuverlässig | Streuung offen 0,010, F1 1,000 und keine falschen Intervallalarme. |
| `glasses_on` | 100,000/0,000 | 0,120/0,011 | ja | 0,979 | 0/0/0 | 0,000 | ✅ zuverlässig | Streuung offen 0,011, ein verpasster Blinzler, keine falschen Intervallalarme. |
| `headmove` | 92,805/3,664 | 0,249/0,173 | nein | 0,950 | 3/0/0 | 3,256 | ❌ nicht zuverlässig | Gieren −56,343…63,998°, Streuung offen 0,173 und drei falsche Schließungen; die FSM hält über pose-ungültige Strecken. |
| `headmove_strong` | 100,000/0,000 | 0,272/0,092 | nein | 0,512 | 3/1/1 | 1,714 | ❌ nicht zuverlässig | Gieren −52,553…54,960°, Nicken −28,891…33,397°, F1 0,512 und ein falsches Kopfsenken; falsch getimte Mundphase ergibt Schwelle 0,098; Pose-ungültig 33,955 %. |
| `laughing` | 100,000/0,000 | 0,194/0,049 | nein | 0,571 | 3/1/0 | 7,589 | ❌ nicht zuverlässig | Lach-MAR nach 20 s 0,319 unter 0,488; ein Kalibrier-Gähnalarm um 18–20 s, drei falsche Schließungen (zwei beim Lachen). |
| `normal` | 100,000/0,000 | 0,220/0,013 | ja | 0,988 | 0/0/0 | 0,000 | ✅ zuverlässig | Streuung offen 0,013, ein verpasster Blinzler, keine falschen Intervallalarme; hohe gestellte Blinkrate ergibt Max Index 40,881. |
| `occlusion` | 100,000/0,000 | 0,232/0,018 | ja | 1,000 | 0/0/0 | 0,000 | ✅ zuverlässig | Streuung offen 0,018, F1 1,000, keine falschen Intervallalarme; diese Handverdeckung lässt Gesichtspunkte messbar. |
| `seq_A_alert` | 100,000/0,000 | 0,151/0,037 | ja | 0,842 | 2/0/0 | 2,806 | ❌ nicht zuverlässig | F1 0,842 und zwei falsche Schließungen; Max Index 42,454 widerspricht dem Grün-Kontrollziel. |
| `seq_B_frequent_blinks` | 100,000/0,000 | 0,186/0,037 | ja | 0,967 | 2/1/0 | 1,748 | ❌ nicht zuverlässig | F1 0,967, aber zwei falsche Schließungen und ein Kalibrier-Gähnalarm; Max Index 59,264 wäre sonst gelb. |
| `seq_C_long_closures` | 100,000/0,000 | 0,184/0,027 | ja | 0,609 | 1/0/0 | 3,292 | ❌ nicht zuverlässig | Alle sechs Schließungen getroffen, eine zusätzliche; acht verpasste Blinzler ergeben F1 0,609, Warnlatenz 1,052 s. |
| `seq_D_yawns` | 100,000/0,000 | 0,190/0,048 | nein | 0,772 | 12/0/0 | 2,822 | ❌ nicht zuverlässig | Alle vier Gähnvorgänge ohne Gähn-FP, aber zwölf falsche Schließungen bei Squints und F1 0,772. |
| `seq_E_combined` | 100,000/0,000 | 0,194/0,053 | nein | 0,789 | 7/1/0 | 14,551 | ❌ nicht zuverlässig | Sieben echte Schließungen getroffen plus sieben zusätzliche; zwei Gähnvorgänge plus ein zusätzlicher, erste Kopfabsenkung kürzer als 2 s verpasst. |
| `sidelight` | 100,000/0,000 | 0,116/0,026 | ja | 0,756 | 0/0/0 | 0,000 | ◑ eingeschränkt | F1 0,756 mit elf Blink-FP gegen unveränderte v1-Referenz; flache modellgestützte Kandidaten brauchen unabhängige Nachannotation. |
| `slow_blink` | 100,000/0,000 | 0,242/0,075 | nein | 0,111 | 16/0/0 | 10,594 | ❌ nicht zuverlässig | Alte v1-Referenz nennt siebzehn >500-ms-Ereignisse Blinzler; F1 0,111 und sechzehn lange Ereignisse sind Klassifikationskonflikt, nicht sechzehn bestätigte physische Fehlalarme. |
| `talking` | 100,000/0,000 | 0,164/0,040 | ja | 0,571 | 2/1/0 | 4,397 | ❌ nicht zuverlässig | Sprech-MAR nach 20 s 0,305 unter 0,320; ein Kalibrier-Gähnalarm und zwei Kalibrier-Squint-Schließalarme, F1 0,571. |
| `yawning` | 100,000/0,000 | 0,225/0,058 | nein | 0,632 | 4/0/0 | 5,343 | ❌ nicht zuverlässig | Alle drei Gähnvorgänge ohne Gähn-FP, aber vier falsche Schließungen und vier falsche Blinzler bei Squints, F1 0,632. |
| `two_people` | — | — | — | — | — | — | fehlend | nicht aufgenommen. |
| `person2_normal` | — | — | — | — | — | — | fehlend | keine weiteren Personen verfügbar. |
| `person3_normal` | — | — | — | — | — | — | fehlend | keine weiteren Personen verfügbar. |

`dark`: vom Benutzer gemeldete mittlere Helligkeit etwa 4,6/255; gemessener Gesichtsnachweis **94,400 %**, Brücke **1,333 %**. Roh-/Gamma-0,25-Kontaktbögen zeigen komprimierte Augen ohne sichere Lidgrenzen. Die v2-Datei protokolliert diese Prüfung; leere Ereignislisten bedeuten **nicht** keine Ereignisse. `distance_150` wurde zusätzlich auf festen 10-Hz-Augenkontaktbögen geprüft (Zeitunsicherheit etwa 0,1 s). Kandidatenassistierte, nicht verblindete Einzelannotation ohne Inter-Rater-Prüfung; keine klinische Validierung.

`closures` dauert laut Aufzeichnungsprotokoll **70 statt 60 s**, damit Kalibrierung und zehn Schließungen mit Abständen passen. Im Video sind sechs lange Schließungen sichtbar, einschließlich des eigentlich kurzen 32-s-Versuchs; die Skriptvorgabe wurde nicht blind kopiert. Sämtliche neuen Referenzen benennen Methode und Abweichungen in `annotator_note`.

CSV mit allen TP/FP/FN, Recall/Präzision/F1 für vier Ereignistypen, Extrema, Pose, Max Index und handgeschriebenen Befunden reproduzieren:
```bash
.venv/Scripts/python.exe scripts/step10_robustness.py --lang de
```
Ausgabe: `data/robustness.csv`, 25 Zeilen/46 Spalten; fehlende Bedingungen werden genannt, Exit 0. Keine Schwellen wurden für diese Tabelle angepasst.

## Evaluierung des Gesamtsystems

Gemessen am 2026-10-02, eine Person P1, FaceLandmarker mit 478 Punkten, unveränderte Vorgaben. Jede Aufnahme beginnt mit der geführten Kalibrierung. Laut Aufzeichnungsprotokoll etwa 30 FPS, Abweichung geschriebener/erreichter Rate unter 1,5 %. Dauern schließen Kalibrierung ein; E endet tatsächlich bei etwa 141,1 s.

| Seq | Skriptdauer | Beabsichtigte Handlung | Sichtbare Abweichung |
|---|---|---|---|
| A | 80 s | aufmerksam, natürlich blinzeln | etwa ein Blinzler alle 1–3 s |
| B | 80 s | häufig, etwa ein Blinzler/s | häufige Blinzler sichtbar |
| C | 90 s | sechs Schließungen von 1,5–3 s | sechs tatsächliche Schließungen etwa 0,94–2,19 s |
| D | 110 s | vier Gähnvorgänge, etwa 20 s Abstand | vier Gähnvorgänge, danach Lachen um 92 s |
| E | 140 s | langsame Blinzler, zwei Schließungen, zwei Gähnvorgänge, zwei Absenkungen | drei zusätzliche lange Schließungen im langsamen Abschnitt; erste Absenkung etwa 1,45 s |

Referenz: Codex prüfte headless Roh-Augen-Kontaktbögen um EAR-/Blendshape-gestützte Kandidaten, Ganzgesichtsübersichten im 1-s-Raster und Intervallgrenzen. Die Skripte dienten nur zur Navigation, nie als kopierte Wahrheit. Blinzelpunkte markieren minimale Lidöffnung; Intervalle sichtbaren Anfang/Ende, meist etwa 0,2 s unsicher. Ein Annotator, nicht verblindet, keine Inter-Rater-Prüfung; Kandidatenhilfe kann die Trefferquote verzerren. Lange Gähn-/Lach-Squints mit sichtbarer Iris wurden nicht als vollständige Schließungen markiert. Die Ereignismarken der alten v1-Referenzen bleiben unverändert; nur Befundnotizen ergänzt.

| Seq | Ereignis | Referenz | TP | FN | FP | Erkennungsrate | Präzision | F1 | Ø Latenz ab Start (s) | Nach Ende (s) | Warnung (s) | Verarbeitungs-FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | Blinzler | 33 | 24 | 9 | 0 | 0,727 | 1,000 | 0,842 | 0,192 | — | — | 28,498 |
| A | Langes Augenschließen | 0 | 0 | 0 | 2 | 0,000 | 0,000 | 0,000 | — | — | — | 28,498 |
| A | Gähnen | 0 | 0 | 0 | 0 | 0,000 | 0,000 | 0,000 | — | — | — | 28,498 |
| A | Kopfsenken | 0 | 0 | 0 | 0 | 0,000 | 0,000 | 0,000 | — | — | — | 28,498 |
| B | Blinzler | 63 | 59 | 4 | 0 | 0,937 | 1,000 | 0,967 | 0,206 | — | — | 27,784 |
| B | Langes Augenschließen | 0 | 0 | 0 | 2 | 0,000 | 0,000 | 0,000 | — | — | — | 27,784 |
| B | Gähnen | 0 | 0 | 0 | 1 | 0,000 | 0,000 | 0,000 | — | — | — | 27,784 |
| B | Kopfsenken | 0 | 0 | 0 | 0 | 0,000 | 0,000 | 0,000 | — | — | — | 27,784 |
| C | Blinzler | 15 | 7 | 8 | 1 | 0,467 | 0,875 | 0,609 | 0,187 | — | — | 28,498 |
| C | Langes Augenschließen | 6 | 6 | 0 | 1 | 1,000 | 0,857 | 0,923 | 1,501 | 0,101 | 1,052 | 28,498 |
| C | Gähnen | 0 | 0 | 0 | 0 | 0,000 | 0,000 | 0,000 | — | — | — | 28,498 |
| C | Kopfsenken | 0 | 0 | 0 | 0 | 0,000 | 0,000 | 0,000 | — | — | — | 28,498 |
| D | Blinzler | 33 | 22 | 11 | 2 | 0,667 | 0,917 | 0,772 | 0,197 | — | — | 28,286 |
| D | Langes Augenschließen | 0 | 0 | 0 | 12 | 0,000 | 0,000 | 0,000 | — | — | — | 28,286 |
| D | Gähnen | 4 | 4 | 0 | 0 | 1,000 | 1,000 | 1,000 | 4,140 | -0,110 | — | 28,286 |
| D | Kopfsenken | 0 | 0 | 0 | 0 | 0,000 | 0,000 | 0,000 | — | — | — | 28,286 |
| E | Blinzler | 22 | 15 | 7 | 1 | 0,682 | 0,938 | 0,789 | 0,197 | — | — | 20,043 |
| E | Langes Augenschließen | 7 | 7 | 0 | 7 | 1,000 | 0,500 | 0,667 | 2,673 | 0,613 | 1,036 | 20,043 |
| E | Gähnen | 2 | 2 | 0 | 1 | 1,000 | 0,667 | 0,800 | 4,468 | 0,068 | — | 20,043 |
| E | Kopfsenken | 2 | 1 | 1 | 0 | 0,500 | 1,000 | 0,667 | 3,408 | 0,308 | — | 20,043 |

Ereignistabelle, Ampelzeiten und Diagramm reproduzieren:
```bash
.venv/Scripts/python.exe scripts/step13_evaluation.py --lang de
```

![A-E event recall and precision](examples/evaluation.png)

Die vollständige CSV enthält zusätzlich Medianlatenz und Aufnahme-FPS. Verarbeitungs-FPS oben sind ein gemessener Lauf bei paralleler Verifikationslast; sie hängen von der Rechnerlast ab und sind nicht Aufnahme-FPS (A–E: 29,933/29,753/29,770/29,766/29,758). Blinzellatenz ist Ausgabe minus markiertem Punkt, nicht minus unbekanntem wahrem Ende. Schließ-/Gähn-/Kopfereignisse werden absichtlich am Ende gemeldet. D hat −0,110 s mittlere Latenz nach Ende: innerhalb der Annotierungsunsicherheit, da die MAR-Schwelle vor sichtbarer Entspannung unterschritten wird; keine negative Rechenzeit. Warnlatenz langer Schließungen etwa 1,04–1,05 s passt zur festen 1000-ms-Grenze. Verpasste Blinzler sind sichtbare flache/kurze Kontakte und Squints; E verpasst die erste Absenkung, die kürzer als 2000 ms ist. C trifft alle sechs Schließungen, D alle vier Gähnvorgänge, E alle sieben beobachteten Schließungen und beide Gähnvorgänge; sieben zusätzliche Schließungen senken dort die Präzision auf 0,500. Zeilen ohne Referenz und ohne Erkennung haben konventionell 0 Erkennungsrate/Präzision, kein belegtes Verpassen; aussagekräftig sind die FP-Spalten. E verarbeitet unter dieser Last nur 20,043 FPS gegenüber 29,758 Aufnahme-FPS: keine Echtzeitgarantie.

Die Auswertung folgt der bestehenden Ereignis-API: nur die Augen-Kalibrierphase wird ausgeschlossen (etwa 10 s); Gesichtserkennung, Überbrückung und Pose-ungültige Anteile verwenden alle dekodierten Frames; EAR die Zeit danach, MAR schließt geführte Mundphasen aus, Ampelzeiten umfassen die gesamte Aufnahme einschließlich Kalibrierung/Aufwärmen. Augensquints in der Mundkalibrierung und verspätete Kalibrieröffnungen sind daher tatsächliche Fehlalarme dieser Tabellen. Kein nachträgliches Abschneiden bei 20 s und kein Schwellentuning zur Verbesserung der Zahlen.

## Offene Fragen und Befunde

1. **Personenvergleich:** nicht verfügbar, nur 1 Person (P1). `person2_normal` und `person3_normal` fehlen, weil keine anderen Personen verfügbar waren. Keine Mehrpersonenstudie; P1-Vergleich unten, keine Aussage zur Übertragbarkeit.
2. **Sprechen/Lachen:** nach 20 s Max MAR **0,305/0,319**, gegenüber YAWN_MAR **0,320/0,488** (Sprechen: Fallback, Lachen: persönlich); jeweils **0 FP-Gähnvorgänge im tatsächlichen Abschnitt**. Gesamt jeweils **1 FP**, bei 18,029–19,618 s / 18,032–19,678 s: verspätete Kalibrieröffnungen. Die automatische Max-MAR-Spalte enthält diese Nachläufer (0,806/0,839). Beim Sprechen wurde schon in der geschlossenen Mundphase 11–14 s geöffnet; Kontrast unzureichend. Defaults unverändert, Zeit-/Phasenprüfung vor höherem Faktor.
3. **Kopfsenken:** E: **2 Referenzen, 1 TP, 1 FN, 0 FP**; `gaze_down` und `talking`: jeweils **0 Referenz, 0 TP, 0 FP**. Erste E-Absenkung etwa **1,45 s**, unter 2 s Mindestdauer. Gegen diese zwei Lesekontrollen brauchbar, aber starke Bewegung erzeugt **1 FP**. Gewicht **10** bleibt unverändert und vorläufig: gestellte P1-Gesten validieren keine Müdigkeit; Dauer allein trennt Lesen und Einschlafen nicht.
4. **Müdigkeitsindex:** ganze Aufnahme einschließlich Kalibrierung/Aufwärmen. Die Schließwarnung erzwingt ROT auch unter Index 61.

| Seq | Max Index | GRÜN (s) | GELB (s) | ROT (s) | UNBEKANNT (s) | Erwartung und Ergebnis |
|---|---|---|---|---|---|---|
| A | 42,454 | 25,724 | 13,397 | 2,806 | 37,216 | nur grün: verfehlt, gelb und falsches Rot |
| B | 59,264 | 0,000 | 40,635 | 1,748 | 38,282 | höchstens gelb: verfehlt, kurze falsche Rotwarnung |
| C | 47,772 | 6,651 | 41,317 | 3,292 | 39,436 | rot durch Warnung, nicht Index ≥61 |
| D | 40,261 | 6,685 | 62,387 | 2,822 | 38,937 | gelb/rot erreicht; Rot bei falschen Schließungen |
| E | 60,455 | 0,000 | 92,110 | 14,551 | 34,478 | rot durch Warnung, Index unter 61 |

### Aktueller P1-Schwellenvergleich

24 auswertbare Aufnahmen, 48 Zeilen; `dark` ausgeschlossen, weil keine sichere Ereignisreferenz möglich ist. Gleiche Zeit nach Augenkalibrierung in beiden Modi. Mikro-F1 = 2TP/(2TP+FP+FN): fest **0,801** (369/6/177), persönlich **0,813** (388/21/158), Differenz **+0,011**; Gesamtwerte umfassen die ausdrücklich problematische alte `slow_blink`-Klassifikation. Differenzen aus ungerundeten TP/FP/FN-Scores, dann auf drei Stellen gerundet. Keine Verallgemeinerung auf Personen 2/3.

| P1-Bedingung | F1 fest | F1 persönlich | Differenz |
|---|---|---|---|
| `closures` | 0,692 | 0,692 | 0,000 |
| `dim` | 0,952 | 0,970 | 0,017 |
| `distance_100` | 0,963 | 0,963 | 0,000 |
| `distance_150` | 0,000 | 0,000 | 0,000 |
| `distance_40` | 0,870 | 0,700 | -0,170 |
| `gaze_down` | 0,727 | 0,727 | 0,000 |
| `gaze_lr` | 0,815 | 0,889 | 0,074 |
| `gaze_ud` | 0,400 | 0,400 | 0,000 |
| `glasses_off` | 0,976 | 1,000 | 0,024 |
| `glasses_on` | 0,154 | 0,979 | 0,825 |
| `headmove` | 0,950 | 0,950 | 0,000 |
| `headmove_strong` | 0,578 | 0,512 | -0,066 |
| `laughing` | 0,571 | 0,571 | 0,000 |
| `normal` | 0,988 | 0,988 | 0,000 |
| `occlusion` | 1,000 | 1,000 | 0,000 |
| `seq_A_alert` | 0,821 | 0,842 | 0,021 |
| `seq_B_frequent_blinks` | 0,976 | 0,967 | -0,008 |
| `seq_C_long_closures` | 0,667 | 0,609 | -0,058 |
| `seq_D_yawns` | 0,842 | 0,772 | -0,070 |
| `seq_E_combined` | 0,927 | 0,789 | -0,137 |
| `sidelight` | 0,828 | 0,756 | -0,072 |
| `slow_blink` | 0,000 | 0,111 | 0,111 |
| `talking` | 0,571 | 0,571 | 0,000 |
| `yawning` | 0,778 | 0,632 | -0,146 |

Nachrechnen:
```bash
.venv/Scripts/python.exe scripts/step9_calibration.py --compare --lang de
```

Die Max-MAR-Werte des tatsächlichen Sprech-/Lachabschnitts (statt Kalibrier-Nachläufern) und die Gähnzeitpunkte reproduziert dieser einzelne Befehl:
```powershell
.venv/Scripts/python.exe -c "from pathlib import Path
from blinkdetect.camera import VideoFileSource, frame_clock, stamp
from blinkdetect.config import Settings
from blinkdetect.pipeline import BlinkPipeline
from blinkdetect.thresholds import ThresholdName
for name in ('talking','laughing'):
    peak=0.0
    with VideoFileSource.open(Path('recordings')/(name+'.mp4')) as source, BlinkPipeline(Settings.load()) as pipeline:
        pipeline.start_calibration()
        clock=frame_clock(source)
        while (frame:=source.read()) is not None:
            m=pipeline.process(stamp(frame,clock))
            if m.timestamp>=20 and m.mar is not None: peak=max(peak,m.mar)
            if m.yawn_event is not None: print(name,m.yawn_event)
        print(name,'MAR after 20 s',peak,'YAWN_MAR',pipeline.threshold_set.value(ThresholdName.YAWN_MAR))"
```

### Priorisierte Vorschläge

1. **Kalibrierung gegen tatsächliche Phasen prüfen:** je ein falsches Gähnen in Sprechen/Lachen bei 18–20 s; starke Bewegung YAWN_MAR 0,098. Zeitführung/Qualitätsprüfung verbessern, dieselben Referenzen neu messen, keine Defaults zur Verschönerung erhöhen.
2. **Blickrichtung, Squints und Pose-Unterbrechungen trennen:** `gaze_ud` F1 0,400, `gaze_down` 17,468 s falsches Rot, D zwölf zusätzliche Schließungen. Blendshape-Fusion und getrennte Augen-FSMs kontrolliert testen; Pose-Lücken dürfen ungemessene Schließdauer nicht bestätigen.
3. **Referenzqualität und Aufnahmebereich erweitern:** P1 allein, drei fehlende Bedingungen, `dark` nicht ereignisannotierbar, `distance_150` F1 0. Verblindete unabhängige Annotation, bessere Beleuchtung/Augengröße, weitere Personen mit Einwilligung. Alte `slow_blink`-v1-Referenz benennt >500-ms-Ereignisse als Blinzler: vor neuen Vergleichen konsistent v2 annotieren, alte Ergebnisse nicht umetikettieren.
4. **Persönliche Normalbasis und gelernte Gewichte erst mit echten Labels:** A 42,454, B 59,264; korrelierte EAR-Merkmale tragen 65 % Defaultgewicht. Wach-/müde Langzeitdaten mit unabhängigen Testpersonen sammeln; gestellte Gesten validieren weder Müdigkeit noch Kopfgewicht 10.

### Review und Paketprüfung

Manuelle Review seit v1.5-äquivalentem Commit `5cd492c`: `/code-review high` ist hier nicht verfügbar. Defekt: Zurücksetzen einer manuellen Augenschwelle konnte T_CLOSE/T_OPEN **0,400/0,210** erzeugen. Kontrollmessung: dieselbe 200-ms-Schließung bei 30 FPS zählt mit gültigem manuellem Paar 0,400/0,500 **1 Blinzler**, nach unsicherem Reset auf 0,400/0,210 **0**. `without_override` verweigert die Inversion; Re-Kalibrierung gibt beide Hälften atomar frei. Regressionstests prüfen beide Reset-Richtungen, Pipeline-Unverändertheit und Re-Kalibrierung. Keine Messschwelle geändert. Kalibrier-Nachläufer, Pose/Squint-Fehlalarme und Referenzunsicherheit bleiben aus den genannten Gründen zurückgestellt.

Kontrollmessung nachrechnen (zweites Paar absichtlich direkt im Detektor, um den früheren ungültigen Zustand unabhängig von der aktuellen Reset-API zu demonstrieren):
```powershell
.venv/Scripts/python.exe -c "from dataclasses import replace
from blinkdetect.blink import BlinkDetector
from blinkdetect.calibration import Thresholds
for close,opening in ((.4,.5),(.4,.21)):
    detector=BlinkDetector(replace(Thresholds.fallback(),t_close_manual=close,t_open_manual=opening))
    events=[detector.update(ear,i/30) for i,ear in enumerate([.6]*15+[.3]*6+[.6]*15)]
    print(close,opening,sum(e is not None and e.is_blink for e in events))"
```

PyInstaller 6.22.2 neu gebaut, eingebettete Module `fatigue`, `head_posture`, `thresholds`, `yawn` geprüft. Tatsächliche EXE mit `--source examples/sample_clip.mp4` gestartet, Fenster headless verborgen, sauberer Exit 0. Start/Bündelung geprüft, keine Livekameravalidierung; Demo-Sweep prüft GUI-Verarbeitung.

### Pakete und Versionen

Die Pins beschreiben die gemessene Umgebung, nicht eine Behauptung, dass neuere Patches nicht funktionieren. Runtime-Pakete stehen in `pyproject.toml`, pytest im Dev-Extra. `requirements.txt` friert auch transitive Pakete ein. PyInstaller 6.22.2 ist ein separat installiertes Bauwerkzeug, keine Runtime-Abhängigkeit.

| Paket | Pin | Grund |
|---|---|---|
| opencv-python | 4.11.0.86 | Videoquelle, solvePnP, Schnitt; reproduzierbare gemessene Version |
| opencv-contrib-python | 4.11.0.86 | MediaPipe-Abhängigkeit; identisch zur gemeinsamen cv2-Version |
| mediapipe | 0.10.35 | Tasks FaceLandmarker; alte solutions-API entfällt |
| numpy | 1.26.4 (<2) | Kompatibilitätsgrenze aus Projektmessung; numerische Signale |
| Pillow | 12.3.0 | Tk-Bilder und Auswertungsdiagramm; reproduzierbarer Renderer |
| pygrabber | 0.2 | Freigegebene Windows-Gerätenamen, comtypes transitiv |
| pytest | 9.1.1 | Einheitlicher Entwicklungs-Testlauf, kein Runtimebedarf |

### Programmteile und Datenfluss

| Modul | Zuständigkeit |
|---|---|
| `camera.py / fps.py` | Datei-/Kameraquelle, Aufnahmezeit, Bildrate |
| `landmarks.py / pose.py` | Gesicht, EAR-Landmarken, Kopfpose und Augengültigkeit |
| `ear.py / calibration.py` | Median-3, Modi, geführte Kalibrierung, offene Grundlinie |
| `thresholds.py` | Automatische Schwellen und manuelle Overrides |
| `blink.py / yawn.py` | Zeitbasierte Automaten und einmalige Endereignisse |
| `head_posture.py` | Relative Haltung und nicht pose-gegatete Kopfabsenkung |
| `perclos.py` | Zeitgewichtetes P80 nur über gültige Augenzeit |
| `fatigue.py` | Nur Metrics lesen, Fenster, Verfügbarkeit, Ampel und Override |
| `pipeline.py` | Ein unveränderliches Metrics pro Frame |
| `evaluation.py` | Referenzvergleich, Latenz, Tempo, Vergleich und Robustheit |
| `recorder.py` | CSV, Ereignisse und Metadaten aus denselben Metrics |
| `worker.py / overlay.py` | Hintergrundarbeit / Darstellung ohne Neuberechnung |
| `ui/ / __main__.py` | Widgets nur im Hauptthread; gemeinsamer Programmeinstieg |

```text
camera/file -> Frame + media clock -> landmarks -> EAR median-3 + pose
                                     |                |
                                     v                v
                              guided calibration -> ThresholdSet
                                     |                |
                                     +-----> blink FSM + P80 (eye validity gate)
                                     +-----> yawn FSM + head posture/drop (face gate)
                                                    |
                                                 Metrics
                                                    |
                                       fatigue windows/index/override
                                                    |
                                Metrics -> GUI / CSV / event evaluation
```

### Parameter und Grenzwerte

Alle 71 Blattfelder von `Settings` aus `config.py`. L: literaturgestützt (P80: Wierwille/Dinges; Blinzeldauer: Schleicher 2008 / Soukupová–Čech). M: Zielkamera gemessen oder Grundlinienentscheidung aus PLAN-08. C: technische Wahl, nicht validiert; genaue Begründung im jeweiligen Config-/Modul-Docstring. Gewichte sind relativ, keine Wahrscheinlichkeiten. Samples betreffen nur Filter/Export; Ereignisdauern sind Millisekunden.

| Name | Vorgabe | Einheit | Bedeutung | Herkunft |
|---|---|---|---|---|
| `camera.index` | `0` | index | Kamera-Fallback | M |
| `camera.width` | `640` | px | Bildbreite | M |
| `camera.height` | `480` | px | Bildhöhe | M |
| `camera.backends` | `MSMF, DSHOW` | order | Backend-Reihenfolge | M |
| `camera.prefer_front` | `true` | bool | Frontkamera bevorzugen | C |
| `signal.median_window` | `3` | samples | Medianfilter der Entscheidung | C |
| `signal.calibration_seconds` | `10.0` | s | Augenphase | C |
| `signal.min_separation` | `0.08` | EAR | Mindestabstand der Modi | C |
| `signal.t_close_factor` | `0.35` | ratio | Schließschwelle im Modusabstand | C |
| `signal.t_open_factor` | `0.55` | ratio | Öffnungsschwelle im Modusabstand | C |
| `signal.perclos_closed_factor` | `0.20` | ratio | P80-Lidbedeckung | L |
| `signal.track_baseline` | `true` | bool | Offene Grundlinie nachführen | M |
| `signal.baseline_window_s` | `30.0` | s | Fenster der offenen Grundlinie | C |
| `blink.min_closed_ms` | `70.0` | ms | Kürzeste Schließung | M |
| `blink.max_blink_ms` | `500.0` | ms | Blinzler / lange Schließung trennen | L |
| `blink.reopen_ms` | `40.0` | ms | Öffnung bestätigen | C |
| `blink.gap_bridge_ms` | `300.0` | ms | Gesichtsverlust überbrücken | C |
| `blink.long_closure_warn_ms` | `1000.0` | ms | Warnung während der Schließung | C |
| `yawn.mar_threshold` | `0.32` | MAR | Fester Gähn-Fallback | C |
| `yawn.min_open_ms` | `1200.0` | ms | Mindestmundöffnung | C |
| `yawn.close_confirm_ms` | `250.0` | ms | Mundschluss bestätigen | C |
| `calibration.mouth_closed_s` | `3.0` | s | Geschlossene Mundphase | C |
| `calibration.mouth_open_s` | `3.0` | s | Weit offene Mundphase | C |
| `calibration.phase_gap_s` | `1.0` | s | Pause vor jeder Mundphase | C |
| `calibration.yawn_factor` | `0.6` | ratio | Persönliche MAR-Schwelle interpolieren | C |
| `calibration.min_mouth_separation` | `0.15` | MAR | Mundkalibrierung akzeptieren | C |
| `posture.turn_deg` | `15.0` | deg | Gedrehte Haltung relativ neutral | C |
| `posture.tilt_deg` | `12.0` | deg | Geneigte Haltung relativ neutral | C |
| `posture.hysteresis_deg` | `3.0` | deg | Rückkehrband der Haltung | C |
| `posture.head_drop_deg` | `15.0` | deg | Kopfabsenkung unter neutral | C |
| `posture.head_drop_min_ms` | `2000.0` | ms | Mindestabsenkung | C |
| `posture.head_drop_release_ms` | `300.0` | ms | Rückkehr aus Absenkung bestätigen | C |
| `perclos.window_s` | `60.0` | s | PERCLOS-Zeitfenster | L |
| `perclos.min_validity` | `0.5` | ratio | Mindestanteil gültiger Messzeit | C |
| `pose.max_yaw_deg` | `25.0` | deg | Absolute Giergrenze für Augen | C |
| `pose.max_pitch_deg` | `20.0` | deg | Absolute Nickgrenze für Augen | C |
| `csv.dialect` | `excel_de` | name | Trennzeichen / Dezimalformat | C |
| `csv.sample_every_n` | `1` | samples | Nur Export ausdünnen, Ereignisse erhalten | C |
| `ui.language` | `de` | name | Startsprache | C |
| `ui.graph_seconds` | `10.0` | s | Anzeigefenster | C |
| `ui.calibrate_on_start` | `true` | bool | Geführte Kalibrierung beim Start | C |
| `fatigue.perclos_weight` | `30.0` | weight | Gewicht P80 | C |
| `fatigue.long_closure_weight` | `20.0` | weight | Gewicht lange Schließungen | C |
| `fatigue.blink_duration_weight` | `15.0` | weight | Gewicht Blinzeldauer | C |
| `fatigue.yawn_weight` | `15.0` | weight | Gewicht Gähnen | C |
| `fatigue.head_drop_weight` | `10.0` | weight | Gewicht Kopfabsenkung | C |
| `fatigue.blink_rate_weight` | `10.0` | weight | Gewicht Blinzelrate | C |
| `fatigue.perclos_normal` | `0.075` | ratio | Normalanker P80 | C |
| `fatigue.perclos_severe` | `0.15` | ratio | Schwerer P80-Anker | L |
| `fatigue.long_closure_normal` | `0.0` | events | Normalanker lange Schließungen | C |
| `fatigue.long_closure_severe` | `3.0` | events | Schwerer Anker lange Schließungen | C |
| `fatigue.blink_duration_normal` | `150.0` | ms | Normalanker mittlere Blinzeldauer | L |
| `fatigue.blink_duration_severe` | `400.0` | ms | Schwerer Anker mittlere Blinzeldauer | L |
| `fatigue.yawn_normal` | `0.0` | events | Normalanker Gähnen | C |
| `fatigue.yawn_severe` | `3.0` | events | Schwerer Anker Gähnen | C |
| `fatigue.head_drop_normal` | `0.0` | events | Normalanker Kopfabsenkung | C |
| `fatigue.head_drop_severe` | `2.0` | events | Schwerer Anker Kopfabsenkung | C |
| `fatigue.blink_rate_normal` | `20.0` | /min | Normalanker Blinzelrate | C |
| `fatigue.blink_rate_severe` | `35.0` | /min | Schwerer Anker Blinzelrate | C |
| `fatigue.blink_window_s` | `60.0` | s | Fenster für Blinzeldauer | C |
| `fatigue.long_closure_window_s` | `120.0` | s | Fenster für lange Schließungen | C |
| `fatigue.yawn_window_s` | `300.0` | s | Fenster für Gähnen | C |
| `fatigue.head_drop_window_s` | `300.0` | s | Fenster für Kopfabsenkung | C |
| `fatigue.min_feature_coverage` | `0.5` | ratio | Gültige Zeit je Teilwert | C |
| `fatigue.min_blinks` | `3` | events | Mindestzahl für Blinzelstatistik | C |
| `fatigue.min_weight_share` | `0.5` | ratio | Mindestanteil verfügbarer Gewichte | C |
| `fatigue.warmup_s` | `30.0` | s | Gültige Zeit nach Augenphase | C |
| `fatigue.yellow_from` | `31.0` | index | Gelb ab diesem Index | C |
| `fatigue.red_from` | `61.0` | index | Rot ab diesem Index | C |
| `fatigue.level_hysteresis` | `4.0` | index | Abwärts-Hysterese | C |
| `evaluation.interval_tolerance_s` | `0.5` | s | Referenzintervall beidseits erweitern | C |

## Windows-Paket bauen

```bash
.venv/Scripts/python.exe -m pip install pyinstaller
.venv/Scripts/python.exe -m PyInstaller packaging/blinkdetect.spec --noconfirm
```

Ergebnis: `dist/BlinkDetection/BlinkDetection.exe` mit `_internal/`. Das Paket
enthält das Modell; `config/settings.json` und `data/` entstehen beschreibbar
neben der .exe, `packaging/START.txt` wird als Bedienhinweis daneben
kopiert. PyInstaller ist nur ein Bauwerkzeug und keine Laufzeitabhängigkeit.

Für Kunden den **gesamten** Ordner `dist/BlinkDetection` als ZIP versenden,
nicht nur die .exe. Python und ein separater Modelldownload sind nicht nötig.
Vollständig in einen beschreibbaren Ordner entpacken, `BlinkDetection.exe`
starten, Kamera wählen und **Start** drücken; die geführte Kalibrierung dauert
etwa 20 s. Die Windows-Hardware des Empfängers muss separat getestet werden.
Nur den freigegebenen Beispielclip beilegen, keine privaten Aufnahmen oder
persönlichen `config/`-/`data/`-Dateien aus früheren Sitzungen.

Prüf-Exe für das, was nur eingefroren brechen kann — Modell aus dem Paket,
Modell aus einem Pfad mit Umlauten und arabischen Zeichen, Kameranamen über
`pygrabber`; Rückgabewert 0 nur, wenn alles OK ist:

```bash
.venv/Scripts/python.exe -m PyInstaller packaging/diag.spec --noconfirm
dist/diag_model_load/diag_model_load.exe
```

---

## Übergabe

### Alles auf einem frischen Rechner nachvollziehen

```bash
git clone https://github.com/HussienALfajer/blink-detection-prototype.git blinkdetect
cd blinkdetect
py -3.10 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pip install -e ".[dev]"
.venv/Scripts/python.exe scripts/fetch_model.py
.venv/Scripts/python.exe scripts/step0_check.py
.venv/Scripts/python.exe -m pytest
```

Der Klon enthält außer dem ausdrücklich freigegebenen Kurzbeispiel weder die Modelldatei noch private Aufnahmen; diese sind von der
Versionierung ausgenommen. `fetch_model.py` holt das Modell; die Aufnahmen
entstehen mit `tools/record_clip.py`. **Ohne
`recordings/reference_normal.mp4`** überspringen die Tests, die einen Clip
brauchen, sich selbst, und `scripts/run_all_steps.py` benötigt eine eigene
Aufnahme über `--clip`.

Eine eigene Referenzaufnahme herstellen:

```bash
.venv/Scripts/python.exe tools/record_clip.py reference_normal --seconds 45
.venv/Scripts/python.exe tools/annotate.py recordings/reference_normal.mp4 --speed 0.5
.venv/Scripts/python.exe scripts/step8_eval.py
```

### Beispielvideo und CSV

Der Benutzer hat am 2026-10-02 ausdrücklich der Versionierung dieses Gesichtsclips zugestimmt. `examples/sample_clip.mp4` wurde mit OpenCV ab 20 s aus `reference_normal.mp4` geschnitten: 200 Bilder, 6,746 s, 1.046.254 Bytes, 640×480, 29,646 FPS. Alle übrigen Gesichtsvideos bleiben unversioniert. Erstes/letztes dekodiertes Bild wurden geprüft. Das kurze Beispiel eignet sich nicht zur Kalibrierung oder Müdigkeitsbewertung: Export mit `--no-calibrate`, da kürzer als 10-s-Augenphase und 30-s-Aufwärmzeit. Die GUI zeigt dennoch ihre geführte Kalibrierung; persönliche Schwellen benötigen eine vollständige Aufnahme oder Webcam.

```bash
.venv/Scripts/python.exe -m blinkdetect --source examples/sample_clip.mp4
.venv/Scripts/python.exe scripts/step7_export.py --source examples/sample_clip.mp4 --no-calibrate --out examples/sample_session.csv --lang de
```

Zusammenpassende Dateien: `sample_session.csv` (200 Zeilen, 43 Spalten), `sample_session_blinks.csv` (7 Ereignisse), `sample_session_meta.json` (Vorgaben, Quelle, Rückfallschwellen und Summen). Der Befehl reproduziert die Messwerte; absolute Uhrzeitstempel ändern sich. Gemessen: sieben Blinzler, keine langen Schließungen/Gähnvorgänge/Kopfabsenkungen, PERCLOS 14,573 %, Müdigkeit UNBEKANNT. Gerenderter Ausschnitt: Originalkopf und erste drei Zeilen, sechs ausgewählte Spalten von 43:

| Bildnummer | Augenöffnungswert links | Augenöffnungswert rechts | Augenöffnungswert Mittelwert | Augenstatus | Blinzler gesamt |
|---|---|---|---|---|---|
| 0 | 0,2998 | 0,2794 | 0,2896 | offen | 0 |
| 1 | 0,3024 | 0,2850 | 0,2916 | offen | 0 |
| 2 | 0,2895 | 0,2734 | 0,2896 | offen | 0 |

Frische Installation tatsächlich in `data/plan12_fresh` durchgeführt: lokaler Klon ohne Hardlinks, unabhängige Python-3.10.11-venv, beide Pip-Befehle, eigener Modell-Download mit SHA-256-Prüfung, Schritt 0 BEREIT. Aktueller Quell-/Artefaktstand vor Tests übernommen, ohne private Videos: **3490 bestanden, 12 übersprungen**. Überspringen benötigt unversionierte Referenzaufnahmen. Vollständiger lokaler Lauf: **3502 bestanden**. Für den vollständigen Demo-Durchlauf zuerst den vollständigen Referenzclip aufnehmen; das 6,746-s-Beispiel erfüllt dessen Kalibrierungserwartungen nicht.

### Woher die Zahlen kommen

| Zahl | Nachrechnen mit |
|---|---|
| Bildraten je Backend, Öffnungsdauer | `tools/camera_probe.py --modes` |
| Inferenzzeit, Erkennungsrate | `scripts/step0_check.py --live`, `scripts/step2_landmarks.py` |
| Kalibrierwerte 0,299 / 0,080 | `scripts/step3_ear.py --source recordings/reference_normal.mp4` |
| 41 Blinzler, Ø 163 ms | `scripts/step4_blinks.py --source …` |
| PERCLOS 16,4 % | `scripts/step5_perclos.py --source …` |
| 1351 Zeilen, jetzt 43 Spalten | `scripts/step7_export.py --source recordings/reference_normal.mp4` |
| Testprotokoll (F1 je Bedingung) | `scripts/step8_eval.py` |

Jede dieser Zahlen stammt aus einer Messung auf dem Zielrechner, nicht aus der
Literatur. Bei einem Hardwarewechsel sind die Kamerazahlen (Abschnitt
*Measured facts* in `CLAUDE.md`) neu zu messen; alle übrigen folgen aus den
Aufnahmen und bleiben gültig.

### Was bewusst nicht dazugehört

- keine medizinische Validierung, kein klinischer Vergleich, keine Aussage
  über Fahrtüchtigkeit
- keine Erkennung mehrerer Personen gleichzeitig — es wird die größte
  Gesichtsbox verfolgt und die Anzahl gemeldet
- keine Nachtsicht, keine Infrarotkamera, keine Brillenreflexbehandlung
- die GUI speichert CSV, kein Bildmaterial; Aufnahme-/Annotationswerkzeuge bleiben lokal, kein Cloud-Dienst
- keine externe Alarmierung (Ton/E-Mail); lokale Statuswarnungen und Ampel sind vorhanden
- keine Installationsroutine und kein Dauerbetrieb — das Windows-Paket unter
  `packaging/` ist ein entpackbarer Ordner, kein Installer

### Frühere Vorschläge (v1.4)

Nach Nutzen geordnet:

1. **`sidelight` nachannotieren.** Die elf Fehlalarme dieser Zeile sehen nach
   flachen, echten Lidschlägen aus (siehe *Testprotokoll*). Erst eine
   Sichtprüfung an vergrößerten Augenausschnitten entscheidet, ob die Zeile
   F1 0,756 oder nahe 1,000 hat — und ob das Ergebnis eine Schwelle oder die
   Referenz betrifft.
2. **Zusätzliche Personen und `two_people` aufnehmen**, sobald verfügbar.
   `distance_40`, `distance_100` und `distance_150` sind jetzt geprüft.
3. **Den gelernten Blinzelwert mit dem EAR verschmelzen.** `eyeBlinkLeft` und
   `eyeBlinkRight` trennen auf dem Referenzclip alle 56 annotierten Lidschläge
   mit einem Abstand von +0,230 ohne jede Überlappung und halten beim einzigen
   verpassten Lidschlag 135 ms, wo der EAR nur 34 ms hält. Kriterium: EAR unter
   `t_close` **oder** Koeffizient über der Schwelle — Hysterese und
   Millisekunden bleiben unverändert. Erwartet: Trefferquote 0,976 → 1,000 bei
   unveränderter Präzision, Kosten null, weil der Wert bereits berechnet wird.
4. **Eine Bildratenuntergrenze erzwingen.** Unter 15 B/s gehen kurze Lidschläge
   systematisch verloren. Eine Messung mit 12 B/s ist kein schlechter Detektor,
   sondern eine Messung außerhalb ihres Gültigkeitsbereichs — und sie darf
   nicht aussehen wie eine innerhalb.

---

# Camera-based blink detection prototype

*[Deutsche Fassung oben](#prototyp-zur-kamerabasierten-blinzelerkennung) ·
English version (informative)*

Detects through a webcam whether the eyes are open or closed, counts blinks,
computes a simplified PERCLOS value and detects long mouth openings as possible
yawns. Webcam or recorded video; every measurement can be exported as CSV.
The interface, the demo scripts and the exports are bilingual (German/English,
switchable at runtime).

## What this is — and what it is not

**It is** a feasibility demonstration for a training course: 14 task
packages, from opening the camera to an evaluated test protocol, each runnable
on its own.

**It is not a medical device** and not a medically valid drowsiness detector.
PERCLOS here is a *simplified* indicator; it is not validated against a
clinical gold standard, and nothing displayed may be used to draw a conclusion
about fitness to drive, health or fitness for work. The method does not fall
under the MDR.

## Setup (Windows, Python 3.10)

```bash
py -3.10 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pip install -e ".[dev]"
.venv/Scripts/python.exe scripts/fetch_model.py
```

`requirements.txt` holds the frozen versions every number in this project
was measured with. `fetch_model.py` downloads `models/face_landmarker.task`
(3,758,596 bytes) reproducibly and checks its SHA-256; the model file is
deliberately not versioned.

Then run the self-check:

```bash
.venv/Scripts/python.exe scripts/step0_check.py --live
```

It must report `RESULT: READY`. It checks versions, the model file, the
MediaPipe graph, the cameras and — with `--live` — a short real camera image.

> **numpy stays pinned to `<2`.** MediaPipe crashes on import with numpy 2.x.
> Likewise `mp.solutions.face_mesh` no longer exists from MediaPipe 0.10.3x
> onwards; only the Tasks API is used.

## Running the application

```bash
.venv/Scripts/python.exe -m blinkdetect
```

The sequence: press **Start** (the camera is opened in the background, which
takes about 3.5 s with MSMF). The **guided calibration** then begins by
itself: follow the instructions above the picture — ten seconds of normal
blinking, then three seconds with the mouth closed, three with it wide open
(see *Calibration*). Until the eye phase is over the session uses literature
values and says so; **Calibrate** repeats the sequence.
Recording starts with **Start**; **Export** puts the three files wherever you
want them.

**Select camera** shows every connected camera with a preview and its
device name (e.g. "Surface Camera Front"); clicking the right picture saves
the choice to `config/settings.json`, and **Rescan** finds a USB camera that
was just plugged in. Until something has been chosen, the program starts with
the camera whose name marks it as the front camera — the Windows Hello
infrared camera is never chosen.

**Open video file** analyses a recording (MP4, AVI, MOV, MKV, WMV, M4V)
instead of the camera, in recording time rather than processing time. The
results stay on screen after the end, and the CSV export names the file in the
**Source** column. **Select camera** switches back to the camera.

`Esc` or `Q` closes the window.

Against a recording from the command line:

```bash
.venv/Scripts/python.exe -m blinkdetect --source recordings/reference_normal.mp4
.venv/Scripts/python.exe -m blinkdetect --lang en
```

## Running the Aufgaben individually

Each Aufgabe has a standalone demo, all accepting `--lang de|en`.
Measurement demos accept `--source <path|index>`; matrix demos accept `--dir`.
`q` or `Esc` closes an open window. Prefix each command with
`.venv/Scripts/python.exe`.

| Aufgabe | Command | Shows |
|---|---|---|
| 0 | `scripts/step0_check.py` | environment, model, graph and camera availability |
| 1 | `scripts/step1_webcam.py` | live image, resolution, measured frame rate |
| 2 | `scripts/step2_landmarks.py` | face, both eyes, eye landmarks |
| 3 | `scripts/step3_ear.py` | EAR left/right/mean, open/closed |
| 4 | `scripts/step4_blinks.py` | count, state, last duration, blinks/min |
| 5 | `scripts/step5_perclos.py` | PERCLOS, time window, valid frames |
| 6 | `scripts/step6_gui.py` | the complete interface |
| 7 | `scripts/step7_export.py` | CSV export without the interface |
| 8 | `scripts/step8_eval.py` | evaluation against the reference annotation |
| 9 | `scripts/step9_calibration.py` | guided calibration, every threshold with its origin; `--compare`: fixed against personal thresholds |
| 10 | `scripts/step10_robustness.py` | robustness matrix, false alarms, signal values and missing conditions |
| 11 | `scripts/step11_features.py` | head posture, closure in progress, warning, head drops, summary |
| 12 | `scripts/step12_fatigue.py` | fatigue index, light, level changes and components; `--weights` applies only to this run |
| 13 | `scripts/step13_evaluation.py` | v2 sequences, event matching, latency, throughput, CSV and PNG; missing A–E |

For example:

```bash
.venv/Scripts/python.exe scripts/step4_blinks.py --source recordings/reference_normal.mp4 --lang en
```

All 14 at once, with no key to press (requires the complete local reference clip):

```bash
.venv/Scripts/python.exe scripts/run_all_steps.py --lang en
```

## Layout

| Path | Contents |
|---|---|
| `src/blinkdetect/` | all the logic — no Tkinter, no camera required |
| `src/blinkdetect/ui/` | the Tkinter interface; the only place a widget is touched |
| `scripts/stepN_*.py` | one standalone demo per Aufgabe, wiring only |
| `scripts/run_all_steps.py` | regression sweep across every demo |
| `tools/` | developer tools (camera probe, annotation, evaluation) |
| `tests/` | pytest; synthetic signals and recordings, never a camera |
| `packaging/` | PyInstaller build spec for the Windows package |
| `plans/` | the implementation plans and the progress log |
| `recordings/*.truth.json` | reference annotations — the basis of every test-protocol number |
| `config/settings.json` | a materialised copy of the defaults in `config.py` |

The architecture and signal-processing rules are in [`CLAUDE.md`](CLAUDE.md),
the reasoning behind every threshold in the docstring next to the constant
that sets it, and the history in [`CHANGELOG.md`](CHANGELOG.md).

## Technical basis

- **MediaPipe Tasks API** — `FaceLandmarker` with 478 points including the iris
  and the expression coefficients `eyeBlinkLeft`/`eyeBlinkRight`. Inference
  median 10.7 ms on CPU on the live image and 9.9 ms on the reference clip; the
  camera is the bottleneck, never the model.
- **EAR — Eye Aspect Ratio.** Soukupová, T. & Čech, J. (2016): *Real-Time Eye
  Blink Detection using Facial Landmarks.* 21st Computer Vision Winter
  Workshop. Six points per eye, the ratio of lid height to eye width;
  scale-invariant by construction, so camera distance does not enter.
- **PERCLOS.** Wierwille, W. W. et al. / NHTSA: the share of time within a
  sliding window during which the eyes were closed. The industry variant
  **P80** is used (closed from 80 % lid coverage), implemented here as a
  normalized eye openness ≤ 0.20.
- **Head pose** through `cv2.solvePnP` against a six-point head model, to tell a
  downward gaze apart from closed eyes.

## Privacy

- **All processing is local.** There is no network connection other than the
  one-off model download by `scripts/fetch_model.py`.
- **No video is stored.** The application writes numbers only. Recordings are
  produced solely when `tools/record_clip.py` is deliberately invoked.
- **The CSV files contain measurements, not images** and no biometric template:
  timestamps, EAR values, counters, PERCLOS, head angles. The `_meta.json`
  records settings and calibration values.
- Session files live under `data/` and are excluded from version control.
  Passing them on means passing on measurements of an identifiable person —
  that is a deliberate decision, not an afterthought.

## Known limits

- **Blinks below ~70 ms are not measurable.** At 30 fps a frame lasts 33 ms, so
  the minimum duration is about two frames. That is a hardware limit and it is
  not calibrated away.
- **Without calibration** the prototype uses literature values (open 0.30 /
  closed 0.10). That works, but it is not tailored to the person; the interface
  marks such sessions.
- **A calibration with no blinks is refused.** Ten seconds without a lid
  closure yield no usable separation; the prototype says so rather than
  inventing a threshold. Shallow but genuine blinks (glasses, side light), on
  the other hand, are accepted.
- **The blink thresholds follow the open eye**, PERCLOS does not: if the eye
  narrows during a session, `t_close`/`t_open` move with it while PERCLOS stays
  anchored to the calibration.
- **With the head turned away** (> 25° yaw, > 20° pitch) frames are marked
  invalid and do not count towards the denominator. In full profile the face is
  lost entirely.
- **25 conditions are recorded and reviewed** (see *Robustness Study*).
  `person2_normal`, `person3_normal` and `two_people` are missing for the
  reasons listed there. `distance_150` is now annotated; `dark` has no
  defensible event reference because its eyes are unreadable.
- **At 30 fps** blinks under ~70 ms are lost, and a closure over 500 ms is by
  definition a long closure, not a blink (`slow_blink`).
- **Yawning, talking and laughing are now measured**, not medically
  validated. Mistimed mouth phases still cause calibration to fall back to
  0.32; the PLAN-12 tables report the actual threshold.
- **"Different persons" is not shown yet.** Every recording shows one
  person; the comparison of fixed and personal thresholds holds for that
  person (see *Calibration*).
- **Head posture and head drop are not measured on real nodding off**; the
  limit angles are initial choices (see *Head posture*).
- **Camera names come from DirectShow**, the device indices from OpenCV. Both
  enumerate the devices in the same order, but Windows does not guarantee it;
  that is why the picker shows the live picture next to every name, and the
  picture decides.
- **PERCLOS below 50 % valid frames** is shown as "—" plus a warning, not as a
  number.

## Tests

```bash
.venv/Scripts/python.exe -m pytest
```

3385 tests, none of which needs a camera. They work with synthetic signals and
with `recordings/reference_normal.mp4`.

## Yawn detection

In addition to the eight Aufgaben the prototype detects **long mouth openings
as possible yawns** — for the drowsiness question, a second, independent
signal next to PERCLOS.

- **Mouth aspect ratio (MAR)** — the mean of three inner-lip distances
  (`82/87`, `13/14`, `312/317`) divided by the mouth width (`61/291`). Like the
  EAR it is a ratio of two lengths on the same face and therefore independent
  of the distance to the camera. The points are drawn in magenta.
- **A yawn** is an opening with `MAR ≥ 0.32` lasting at least **1.2 s**; it is
  counted **once**, when the mouth has closed again. A dip below the threshold
  shorter than **250 ms** does not end it, so a single slipped point cannot
  split one yawn into two. Every duration is in milliseconds, as for blinks.
- **Not tied to the head pose**, unlike the eyes: a yawn often tips the head
  back past the pitch limit. Dropouts up to 300 ms are bridged; longer ones
  drop the opening in progress.
- **Historical baseline (before PLAN-12):** on the nine old recordings of
  this project the closed-mouth MAR sits at 0.003–0.02 (median) and never
  exceeds 0.196 — **not a single false alarm**. There is no recording of a
  real yawn then; the thresholds come from the predecessor prototype and live
  in `config/settings.json` under `yawn`. New yawning, talking and laughing
  measurements are under *Open Questions Answered*.

Test plan for a person in front of the camera (record with
`tools/record_clip.py`, then use **Open video file** in the window):

| Scenario | Expected |
|---|---|
| normal speech, 30 s | no yawn |
| laughing, short and longer | ideally no yawn |
| mouth open for 0.3–0.8 s | no yawn |
| weak / strong yawn > 1.2 s | exactly one yawn |
| yawn while tilting and turning the head | one yawn or a clear detection loss |

If speech or laughter counts, raise `min_open_ms` to 1500–2000 first; if weak
yawns are missed, lower `mar_threshold` step by step to 0.28–0.30 — and check
every change against the same recordings.

## Calibration (Aufgabe 9)

Every session begins with a **guided calibration** — in the window by itself
on **Start** (`ui.calibrate_on_start`), in `step9` and `step11` by default.
**Calibrate** restarts the whole sequence. The instruction and its progress
run above the picture:

| Phase | Length | Instruction | Measured |
|---|---|---|---|
| Eyes | 10 s | look at the screen, blink normally | EAR, yaw, pitch |
| Mouth closed | 3 s | relax, mouth closed | MAR |
| Mouth open | 3 s | open the mouth wide, as for a yawn | MAR |

Each mouth phase is preceded by a **1 s gap** whose frames are discarded: the
person reads the new instruction and moves. The eye phase is the previous
calibration, unchanged — the reference clip still gives **open 0.2996 /
closed 0.0801**, 41 blinks and PERCLOS 16.4 % in `step5`. Counting starts at
the end of the eye phase as before; during the mouth phases only the yawn
detector rests, otherwise the wide opening asked for would count as a yawn.

**Derived thresholds:**

- Eyes as before: `T_close = EAR_closed + 0.35·separation`,
  `T_open = EAR_closed + 0.55·separation`, PERCLOS criterion P80.
- Mouth: `MAR_closed` = median of the closed phase, `MAR_open` = 90th
  percentile of the open one (its widest part, not the ramp),
  **yawn threshold = MAR_closed + 0.6 · (MAR_open − MAR_closed)**.
- Neutral head pose = median yaw and pitch over the eye phase.

**Guards and fallbacks.** Each part falls back on its own: the eyes to the
literature values (as before), the mouth to the fixed 0.32 when it opened by
less than **0.15**, the neutral pose to (0°, 0°) when fewer than half the eye
phase's frames carry a head pose. **On the nine old recordings the mouth
falls back** — they predate the mouth phases and the mouth stays closed in
them (opening 0.012 on the reference clip). The window says so in its status
line, and `step9` prints it.

**Reading of the Aufgabe.** It asks for a "normal geöffneter Mund", a normally
opened mouth. But a normally opened mouth (speech) is exactly what must **not**
be a yawn. The calibration therefore asks for the wide opening of a yawn and
puts the threshold 60 % of the way there. Whether speech and laughter stay
below it is now measured in PLAN-12 on `talking` and `laughing`, under
*Open Questions Answered*, without adjusting the defaults afterwards.

**Automatic and manual.** The **Thresholds** panel below the EAR trace shows
all six thresholds with their automatic value, a box for a value of your own
and **↺ auto**; a tag says `auto`, `manual` or `literature` (fallback).

| Threshold | automatic from | acts on |
|---|---|---|
| Closing threshold (EAR) | calibration, following the open eye | blink machine |
| Opening threshold (EAR) | likewise | blink machine |
| PERCLOS closed (EAR) | calibration (P80) | PERCLOS |
| Yawn threshold (MAR) | mouth calibration, else 0.32 | yawn machine |
| Warn after (ms) | `blink.long_closure_warn_ms` | long-closure warning |
| Head drop from (°) | `posture.head_drop_deg` | head drop |

A manual value **freezes** its threshold (the tracking stops moving the
closing and opening thresholds while either is manual); a value that would
invert the hysteresis (opening ≤ closing) is **refused with a message**, not
silently clamped; a new calibration replaces only the automatic values.
Manual values belong to one person in one session: they are **not** written to
`settings.json`, but they are recorded in the session's `_meta.json` next to
the automatic value.

**Fixed against personal thresholds.** `step9_calibration.py --compare` runs
every annotated recording twice — on the fixed literature values with no
calibration and no tracking, and with the guided calibration — and scores both
over **the same span** after the calibration. Result
(`data/threshold_comparison.csv`):

| Clip | Condition | Person | Thresholds | Measured time (s) | True positives (TP) | False positives (FP) | False negatives (FN) | Precision | Recall | F1 | Persons |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dim.mp4 | dim | P1 | fixed | 40.2 | 30 | 0 | 3 | 1.000 | 0.909 | 0.952 | 1 |
| dim.mp4 | dim | P1 | personal | 40.2 | 32 | 1 | 1 | 0.970 | 0.970 | 0.970 | 1 |
| glasses_off.mp4 | glasses_off | P1 | fixed | 40.3 | 20 | 0 | 1 | 1.000 | 0.952 | 0.976 | 1 |
| glasses_off.mp4 | glasses_off | P1 | personal | 40.3 | 21 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1 |
| glasses_on.mp4 | glasses_on | P1 | fixed | 40.4 | 2 | 0 | 22 | 1.000 | 0.083 | 0.154 | 1 |
| glasses_on.mp4 | glasses_on | P1 | personal | 40.4 | 23 | 0 | 1 | 1.000 | 0.958 | 0.979 | 1 |
| headmove.mp4 | headmove | P1 | fixed | 40.3 | 19 | 0 | 2 | 1.000 | 0.905 | 0.950 | 1 |
| headmove.mp4 | headmove | P1 | personal | 40.3 | 19 | 0 | 2 | 1.000 | 0.905 | 0.950 | 1 |
| reference_normal.mp4 | normal | P1 | fixed | 35.5 | 41 | 0 | 1 | 1.000 | 0.976 | 0.988 | 1 |
| reference_normal.mp4 | normal | P1 | personal | 35.5 | 41 | 0 | 1 | 1.000 | 0.976 | 0.988 | 1 |
| occlusion.mp4 | occlusion | P1 | fixed | 40.7 | 17 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1 |
| occlusion.mp4 | occlusion | P1 | personal | 40.7 | 17 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1 |
| sidelight.mp4 | sidelight | P1 | fixed | 40.4 | 12 | 0 | 5 | 1.000 | 0.706 | 0.828 | 1 |
| sidelight.mp4 | sidelight | P1 | personal | 40.4 | 17 | 11 | 0 | 0.607 | 1.000 | 0.756 | 1 |
| slow_blink.mp4 | slow_blink | P1 | fixed | 40.4 | 0 | 0 | 17 | 0.000 | 0.000 | 0.000 | 1 |
| slow_blink.mp4 | slow_blink | P1 | personal | 40.4 | 1 | 0 | 16 | 1.000 | 0.059 | 0.111 | 1 |

Read: personal wins clearly on `glasses_on` (F1 0.154 → 0.979 — the fixed
closing threshold never reaches the shallow blinks behind the lenses), and on
`dim` and `glasses_off`; equal on `normal`, `occlusion` and `headmove`. On
`sidelight` personal loses F1 (0.828 → 0.756): the eleven extra detections are
the same re-annotation candidates as in v1.4. `slow_blink` is nearly empty for
both, because closures over 500 ms are long closures by definition (see *Long
closures*). These are **eight historical** row pairs. The current comparison
also includes `distance_150` and the new conditions; see *Open Questions Answered*.

**Caveat:** every recording shows **one person** (column *Persons* = 1).
The table therefore shows the difference between fixed and personal
thresholds *for this person under nine conditions*, not "for different
persons" — that needs the `person2_*`/`person3_*` recordings of PLAN-12. A
synthetic test (`tests/test_evaluate.py`) demonstrates the mechanism on three
simulated eye shapes (open 0.22 / 0.30 / 0.36): with fixed values recall drops
to 0.333 on the narrow eye, with personal ones it stays at 1.000 for all
three. That is evidence for the method, not for real people.

## Long closures (Aufgabe 11a)

A closure longer than **500 ms** (`blink.max_blink_ms`) is not a blink but a
**long closure**, counted once when the eye is open again — with start,
duration and a running number (event file, `step11`). On top of that the
prototype shows the **closure in progress** and raises a **warning** once the
eye has been shut for **1000 ms** (`blink.long_closure_warn_ms`, adjustable in
the *Thresholds* panel): **while** the eyes are still shut, in the status line
directly below "no face" — a warning after they reopen would come too late.

Two thresholds, deliberately separate: **500 ms is physiology** (a blink does
not last longer) and decides what is *classified* as a long closure; **1000 ms
is a user choice** and decides when to *warn*. On `slow_blink.mp4`
(deliberately slow blinks) this gives **16 long closures of 639–1143 ms, one
of which reaches the warning**. On `headmove.mp4` three long closures
(1.9–4.5 s, all warned) occur during the head turns: the machine is fed valid
frames only, and a closure that begins as the head turns away holds across
the invalid stretch. Whether those are real closures or foreshortening of the
turn is now answered by the contact sheets: three false alarms, see Robustness Study.

## Head posture (Aufgabe 11b)

Five classes, **relative to the person's neutral pose**: `straight`,
`turned left` / `turned right` (yaw ≥ 15°), `tilted down` / `tilted up`
(pitch ≥ 12°); `unknown` without a head pose. When both axes are past their
limit, the larger ratio to its limit wins. A class is left only 3° inside the
limit (hysteresis), or a head held at 15° ± 1° would flicker.

**Relative**, because people sit at different heights relative to the camera:
on `headmove.mp4` the person looking at the screen already reads −5° to −9°
pitch. **Left and right are anatomical** — the person's own side, as for the
eyes. Both signs are **measured on `headmove.mp4`** and pinned by a test: yaw
> 0 is the person's left (frame 668: +56°, the nose tip 0.77 eye spans towards
the larger x of the unmirrored frame), pitch > 0 is up (frame 299: +6.5°, chin
lifted).

**Head drop.** The head more than **15°** below neutral for at least **2 s**
counts as one drop, once at its end after **300 ms** back above. Shorter
glances (keyboard) do not count. Detection is deliberately **not** gated on the
head-pose limit — which excludes exactly these frames — but a face lost for
more than 300 ms interrupts a drop without counting it.

**Is it usable as a fatigue feature? The open question.** *For:* nodding off
is a head that sinks slowly and stays down, and it is visible even when the
eyes can no longer be measured — the head-pose gate makes a person falling
asleep invisible from the eyes' point of view. *Against:* reading on the desk,
the phone, typing while watching the keyboard tip the head just as far and
for just as long. Duration separates a glance from a drop, but not reading
from sleeping. On its own, a drop says "the head is down", not "the person is
tired"; it becomes meaningful only together with the eyes (PLAN-11). PLAN-12
now measures it under *Open Questions and Findings*: E has one detected drop out of two; historical `headmove.mp4` has none.

## New parameters (PLAN-10)

| Parameter | Default | Origin |
|---|---|---|
| `calibration.mouth_closed_s` | 3.0 s | initial choice; 90 frames at 30 FPS |
| `calibration.mouth_open_s` | 3.0 s | initial choice |
| `calibration.phase_gap_s` | 1.0 s | initial choice: time to read and move |
| `calibration.yawn_factor` | 0.6 | initial choice, measured in PLAN-12 |
| `calibration.min_mouth_separation` | 0.15 | initial choice; closed mouth ≤ 0.196 on every recording |
| `posture.turn_deg` | 15° | initial choice, measured in PLAN-12 |
| `posture.tilt_deg` | 12° | initial choice, below the 20° pose gate |
| `posture.hysteresis_deg` | 3° | initial choice |
| `posture.head_drop_deg` | 15° | initial choice, measured in PLAN-12 |
| `posture.head_drop_min_ms` | 2000 ms | initial choice: a glance at the keyboard < 1 s |
| `posture.head_drop_release_ms` | 300 ms | as in the yawn detector |
| `blink.long_closure_warn_ms` | 1000 ms | initial choice, a user choice |
| `ui.calibrate_on_start` | `true` | every session calibrates by itself |

## Fatigue index (Aufgabe 12)

The rule-based index is `100 × Σ(weight × sub-score) / Σweight` over available
features. Sub-scores are linear clipped ramps between normal and severe anchors.
Weights are relative and need not sum to 100. This feasibility prototype is not
an MDR medical device and does not validate fatigue or fitness to drive.

| Feature | Window | Normal → severe | Weight | Reason |
|---|---|---|---|---|
| PERCLOS P80 | 60 s | 0.075 → 0.15 | 30 | Highest: validated drowsiness literature (Wierwille/Dinges), usual severe cut 0.15 |
| Long closures | 120 s | 0 → 3 | 20 | Most direct sign: >500 ms already abnormal, three in two minutes decisive |
| Mean blink duration | 60 s | 150 → 400 ms | 15 | Alert 100–200 ms; fatigue lengthens it (Schleicher et al. 2008) |
| Yawns | 300 s | 0 → 3 | 15 | Rare events require a long window |
| Head drops | 300 s | 0 → 2 | 10 | Nodding off, but reading looks similar |
| Blink rate | existing rate/min | 20 → 35/min | 10 | Weakest: dry air, screens and talking also raise it |

| Index | Level/colour | Meaning |
|---|---|---|
| below 31 | GREEN / green | no unusual fatigue signs |
| from 31, below 61 | YELLOW / yellow | early or increasing fatigue signs |
| from 61 | RED / red | clear fatigue signs |
| unavailable | UNKNOWN / grey, “—” | insufficient valid time |

Escalation is immediate; descent needs four points below the lower bound
(yellow below 27, red below 57). An active `long_closure_warning` immediately
forces red, even during warm-up, and releases when the warning ends. Warm-up
requires 30 valid seconds after eye calibration. Features need 50 % valid time
in their observed window, blink duration/rate also need three blinks. Available
weight below 50 % of enabled total weight yields “—”. Windows use timestamps;
mouth/head coverage is independent of the eye pose gate.

**Weights…** opens six integer spinboxes (0–100) with share previews. Zero
disables a feature; all zero is refused. **Defaults** restores this table.
**Save** persists through `Settings.save()` to `config/settings.json` and sends
one deferred worker request, retaining the windows. The main window shows the
light, text level, integer index and six contribution bars; missing bars are
grey. CSV exports index, level, override and sub-scores; metadata records level
changes and maximum.

Combination problems and implementation responses:

- **Correlation:** PERCLOS, closures and duration share the EAR signal. Glare
  or squint can count three times; their default combined weight is 65/100.
  There is no decorrelation.
- **Time scales:** PERCLOS responds in seconds, yawns in minutes. Different
  windows are deliberate and cause some features to lag.
- **Missing features:** Renormalisation hides absence; grey bars expose it,
  while coverage/share gates stop the index if too much evidence is missing.
- **Dilution:** Averaging weakens decisive single signs; the long-closure
  override handles the current warning.
- **Other causes:** Talking raises blink rate, reading lowers the head,
  laughing opens the mouth. Measurements are under *Open Questions and Findings*.
- **Personal baselines:** Anchors are population values; only eye/mouth
  thresholds are personal. Personal alert blink rate needs minutes of alert data.
- **No tiredness truth:** The index is unvalidated. Fitting weights requires
  labelled drowsy data this project does not have; the medical disclaimer applies.

```bash
.venv/Scripts/python.exe scripts/step12_fatigue.py --source recordings/reference_normal.mp4 --lang de
.venv/Scripts/python.exe scripts/step12_fatigue.py --source recordings/slow_blink.mp4 --lang en
.venv/Scripts/python.exe scripts/step12_fatigue.py --source recordings/reference_normal.mp4 --weights perclos=0,yawn=15
```

The reference deliberately contains about 69 blinks/min, so its rate sub-score
is 1; the anchor is unchanged. Its maximum is **40.88** (yellow); `slow_blink`
reaches **66.67** (red), with a warning before warm-up finishes. These describe
the recordings, not validated tiredness.

## Event evaluation (Aufgabe 13, code)

V1 truth with blink timestamps keeps loading unchanged. V2 adds `sequence`,
`person`, and interval lists `long_closures`, `yawns`, `head_drops`:

```json
{"version":2,"clip":"seq_C_long_closures.mp4","sequence":"C","person":"P1",
 "fps":29.7,"frame_count":1800,"annotator_note":"marked with tools/annotate.py",
 "blinks":[1.20,3.41],"long_closures":[[12.3,14.9]],"yawns":[[40.1,45.6]],
 "head_drops":[[70.0,73.5]]}
```

`tools/annotate.py <clip> --speed 0.5`: SPACE marks a blink; L/Y/H toggle a
long-closure/yawn/head-drop interval at its start and end. BACKSPACE undoes
the latest input. An unfinished interval at EOF or save is an error; existing
v2 intervals survive reopening. Contact-sheet annotation is allowed and must
be named in `annotator_note`. Matching is one-to-one, greedily by largest overlap
with truth extended 0.5 s on both sides; blinks keep the existing point matcher.
Calibration time is excluded from scoring.

Latency uses the actual **emission frame** minus true start, plus emission
minus true end and first warning minus start for long closures. Blink truth
contains points only: true end and delay after end remain blank; its start
latency is relative to the marked point. Actual start/end scoring needs those
additional reference facts. Processing FPS means frames divided by wall time
while decoding as fast as possible; recording FPS is separately labelled.
Neither replaces the measured **29.7 FPS** live-camera rate.

```bash
.venv/Scripts/python.exe scripts/step13_evaluation.py --dir recordings --lang en --dialect standard
```

Each `seq_*` clip with v2 truth yields four rows: truth count, TP/FN/FP, recall,
precision, F1, mean/median latency, throughput, maximum index and time per level.
`data/evaluation.csv` uses the chosen dialect; `data/evaluation.png` is a Pillow
recall/precision chart in the chosen language. `evaluation.markdown_summary()`
produces the README table. Missing sequences A–E are listed; with none present,
step 13 explicitly reports an empty evaluation and exits successfully.
The measurements are now under *Whole-System Evaluation*.

## Test protocol

Every row is a real recording, annotated frame by frame
(`recordings/*.truth.json`) and matched one to one within ±300 ms; the
calibration window is cut out of both lists.

| Condition | Reference | Detected | TP / FP / FN | Precision | Recall | F1 | PERCLOS |
|---|---|---|---|---|---|---|---|
| normal | 42 | 41 | 41 / 0 / 1 | 1.000 | 0.976 | **0.988** | 16.4 % |
| dim | 33 | 33 | 32 / 1 / 1 | 0.970 | 0.970 | **0.970** | 19.8 % |
| glasses_off | 21 | 21 | 21 / 0 / 0 | 1.000 | 1.000 | **1.000** | 5.2 % |
| glasses_on | 24 | 23 | 23 / 0 / 1 | 1.000 | 0.958 | **0.979** | 6.1 % |
| headmove | 21 | 19 | 19 / 0 / 2 | 1.000 | 0.905 | **0.950** | 23.1 % |
| occlusion | 17 | 17 | 17 / 0 / 0 | 1.000 | 1.000 | **1.000** | 4.4 % |
| sidelight | 17 | 28 | 17 / 11 / 0 | 0.607 | 1.000 | **0.756** | 9.7 % |
| slow_blink | 17 | 1 | 1 / 0 / 16 | 1.000 | 0.059 | 0.111¹ | 27.2 % |

¹ by design: every deliberately held closure lasts over 500 ms and is correctly
counted as a long closure, not as a blink.

**Open for `sidelight`:** all eleven false alarms coincide with a model blink
coefficient of 0.37–0.66 and are shallow. This recording's annotation was
proposed by a threshold search, which could not find shallow blinks below its
threshold. The moments are candidates for re-annotation, not confirmed errors
— the reference was deliberately not edited.

Reproduce (writes `data/testprotokoll.csv`):

```bash
.venv/Scripts/python.exe scripts/step8_eval.py --lang en
```

## Robustness Study

25 present clips, 28 planned conditions; 4 reliable, 1 limited, 20 unreliable/once without a scorable event reference. Missing conditions are gaps, not fabricated CSV measurement rows.

**Bounds:** ✅ reliable with blink F1 ≥0.90, usable eye state and no false yawn/long-closure/head-drop alarm; ◑ limited with a named problem; ❌ unreliable with F1 <0.75 or a false alarm forcing RED. Unscorable truth is also ❌, without invented F1. Eye state: measured EAR separation ≥`signal.min_separation=0.08`, open standard deviation strictly <25% of separation. Rejected calibration has no measured separation, not a fictitious 0.200 from literature modes.

Face/bridge use **all decoded frames**, separately, in %. Pose-invalid counts detected faces with invalid pose divided by all frames; face loss is not an observed pose error. EAR after eye calibration: open samples exclude truth blinks ±0.25 s and long-closure intervals, not selected by detector labels. L/Y/H = long closure/yawn/head drop. Zero interval truth: FP matters, no invented detection rate. Level times include whole clips. RED on alert controls is false; on scripted fatigue cues, a warned unmatched long closure proves a false override.

| Condition | Face/Bridge % | EAR Separation/Spread | Eyes Usable | Blink F1 | FP L/Y/H | RED s | Verdict | Finding |
|---|---|---|---|---|---|---|---|---|
| `closures` | 100.000/0.000 | —/0.039 | no | 0.692 | 4/1/0 | 4.332 | ❌ unreliable | Six sustained closures matched, but four extra long-closure alarms and one late-calibration yawn; blink F1 0.692; Eye calibration rejected: no measured EAR separation. |
| `dark` | 94.400/1.333 | —/0.028 | no | — | —/—/— | 0.000 | ❌ unreliable | Unscorable: compressed raw eyes do not resolve lid boundaries; Signal measurements only; no event scores or inferred absence of events. |
| `dim` | 100.000/0.000 | 0.236/0.082 | no | 0.970 | 2/0/0 | 2.542 | ❌ unreliable | Blink F1 0.970, but two false long closures and 2.542 s RED; Open EAR spread 0.082 exceeds one quarter of separation 0.236; minimum nominally open EAR 0.044. |
| `distance_100` | 100.000/0.000 | 0.181/0.060 | no | 0.963 | 1/1/0 | 4.441 | ❌ unreliable | Blink F1 0.963, but one false long closure and one late-calibration yawn; Open spread 0.060 exceeds one quarter of separation 0.181; yaw reaches 35.668 degrees. |
| `distance_150` | 10.926/7.662 | 0.096/0.035 | no | 0.000 | 1/0/0 | 4.402 | ❌ unreliable | No matched blinks; small eye crops and frequent face dropouts leave detection below 11 percent; Open spread 0.035 exceeds one quarter of separation 0.096; reference timing is less certain. |
| `distance_40` | 100.000/0.000 | 0.204/0.043 | yes | 0.700 | 1/1/0 | 1.209 | ❌ unreliable | Blink F1 0.700 with no FP blinks, one false long closure and one late-calibration yawn; Minimum nominally open EAR 0.041 despite frontal capture. |
| `gaze_down` | 100.000/0.000 | 0.218/0.091 | no | 0.727 | 4/1/0 | 17.468 | ❌ unreliable | Desk reading yields minimum open EAR 0.018 and spread 0.091, four false long closures and 17.468 s RED; no head-drop FP. |
| `gaze_lr` | 100.000/0.000 | 0.137/0.059 | no | 0.889 | 2/1/0 | 2.789 | ❌ unreliable | Lateral gaze yields spread 0.059 versus separation 0.137, blink F1 0.889, two false long closures and one late-calibration yawn. |
| `gaze_ud` | 100.000/0.000 | 0.218/0.079 | no | 0.400 | 4/0/0 | 6.690 | ❌ unreliable | Downward eye gaze retains visible iris but minimum open EAR is 0.028; four false long closures, blink F1 0.400 and 6.690 s RED. |
| `glasses_off` | 100.000/0.000 | 0.175/0.010 | yes | 1.000 | 0/0/0 | 0.000 | ✅ reliable | Blink F1 1.000, open spread 0.010, no false interval alarms or RED time. |
| `glasses_on` | 100.000/0.000 | 0.120/0.011 | yes | 0.979 | 0/0/0 | 0.000 | ✅ reliable | Blink F1 0.979 (one miss), open spread 0.011, no false interval alarms or RED time. |
| `headmove` | 92.805/3.664 | 0.249/0.173 | no | 0.950 | 3/0/0 | 3.256 | ❌ unreliable | Blink F1 0.950, but yaw -56.343 to 63.998 degrees and open spread 0.173; three false long closures and 3.256 s RED; Pose-invalid spans hold the blink machine's existing state. |
| `headmove_strong` | 100.000/0.000 | 0.272/0.092 | no | 0.512 | 3/1/1 | 1.714 | ❌ unreliable | Yaw -52.553 to 54.960 degrees and pitch -28.891 to 33.397; blink F1 0.512, three false long closures and one false head drop; Mistimed mouth calibration yields YAWN_MAR 0.098; Pose invalid in 33.955% of all frames. |
| `laughing` | 100.000/0.000 | 0.194/0.049 | no | 0.571 | 3/1/0 | 7.589 | ❌ unreliable | Post-20-s laughing MAR peaks at 0.319 below personal 0.488; the one FP yawn is 18.032-19.678 s, delayed calibration; Three false long closures (two during laughter), blink F1 0.571. |
| `normal` | 100.000/0.000 | 0.220/0.013 | yes | 0.988 | 0/0/0 | 0.000 | ✅ reliable | Blink F1 0.988 (one miss), open spread 0.013, no false interval alarms or RED time; maximum fatigue 40.881 reflects the deliberately high blink rate. |
| `occlusion` | 100.000/0.000 | 0.232/0.018 | yes | 1.000 | 0/0/0 | 0.000 | ✅ reliable | Blink F1 1.000, open spread 0.018 and no false interval alarms; this hand-occlusion take retains detectable face landmarks. |
| `seq_A_alert` | 100.000/0.000 | 0.151/0.037 | yes | 0.842 | 2/0/0 | 2.806 | ❌ unreliable | Blink F1 0.842, two false long closures and 2.806 s RED; maximum index 42.454 contradicts the intended green-only control. |
| `seq_B_frequent_blinks` | 100.000/0.000 | 0.186/0.037 | yes | 0.967 | 2/1/0 | 1.748 | ❌ unreliable | Blink F1 0.967, but two false long closures, one delayed-calibration yawn and 1.748 s RED; maximum index 59.264 otherwise stays yellow. |
| `seq_C_long_closures` | 100.000/0.000 | 0.184/0.027 | yes | 0.609 | 1/0/0 | 3.292 | ❌ unreliable | All six long closures matched (one extra), warning latency 1.052 s; eight missed blinks lower blink F1 to 0.609; RED 3.292 s occurs through the warning override, max index 47.772. |
| `seq_D_yawns` | 100.000/0.000 | 0.190/0.048 | no | 0.772 | 12/0/0 | 2.822 | ❌ unreliable | All four yawns matched with no FP yawns, but twelve false long closures on squints and blink F1 0.772; RED 2.822 s is not proof of drowsiness. |
| `seq_E_combined` | 100.000/0.000 | 0.194/0.053 | no | 0.789 | 7/1/0 | 14.551 | ❌ unreliable | All seven visible long closures matched with seven extras, both yawns matched with one extra, one of two head drops detected (no FP); First drop is shorter than 2 s; Blink F1 0.789; max index 60.455 with 14.551 s RED. |
| `sidelight` | 100.000/0.000 | 0.116/0.026 | yes | 0.756 | 0/0/0 | 0.000 | ◑ limited | Blink F1 0.756 with eleven FP blinks against the unchanged v1 reference; shallow model-supported contacts need independent re-annotation; No false interval alarms or RED. |
| `slow_blink` | 100.000/0.000 | 0.242/0.075 | no | 0.111 | 16/0/0 | 10.594 | ❌ unreliable | Legacy v1 truth labels seventeen >500 ms closures as blinks: current blink F1 0.111 and sixteen long events are schema/classification disagreement, not sixteen confirmed physical false closures. |
| `talking` | 100.000/0.000 | 0.164/0.040 | yes | 0.571 | 2/1/0 | 4.397 | ❌ unreliable | Post-20-s speech MAR peaks at 0.305 below fixed YAWN_MAR 0.320; the one FP yawn is 18.029-19.618 s, delayed calibration; Two calibration-squint long-closure FP; blink F1 0.571. |
| `yawning` | 100.000/0.000 | 0.225/0.058 | no | 0.632 | 4/0/0 | 5.343 | ❌ unreliable | All three yawns matched with no FP yawns; four false long closures and four FP blinks on yawn squints, blink F1 0.632. |
| `two_people` | — | — | — | — | — | — | missing | not recorded. |
| `person2_normal` | — | — | — | — | — | — | missing | no other persons available. |
| `person3_normal` | — | — | — | — | — | — | missing | no other persons available. |

`dark`: user-reported mean brightness about 4.6/255; measured face detection **94.400%**, bridging **1.333%**. Raw/gamma-0.25 contact sheets show compressed eyes without resolvable lid boundaries. Its v2 file records this review; empty event lists do **not** mean no events. `distance_150` additionally checked on fixed 10-Hz eye contact sheets (about 0.1 s timing uncertainty). Candidate-assisted, unblinded single annotation, no inter-rater check; not clinical validation.

`closures` was recorded for **70 rather than 60 s** to fit calibration and ten closures/gaps. Six long closures are visible, including the intended short 32-s attempt; the schedule was not blindly copied. All new references name the method/deviations in `annotator_note`.

Reproduce CSV with all four event types' TP/FP/FN, recall/precision/F1, extrema, pose, max index and handwritten findings:
```bash
.venv/Scripts/python.exe scripts/step10_robustness.py --lang de
```
Output: `data/robustness.csv`, 25 rows/46 columns; missing conditions listed, exit 0. No thresholds tuned for this table.

## Whole-System Evaluation

Measured 2026-10-02, one person P1, 478-point FaceLandmarker, unchanged defaults. Every recording starts with the guided calibration routine. The user recorded at about 30 FPS, written/achieved mismatch below 1.5 %. Definitions include calibration; the recorded E take extends to about 141.1 s.

| Seq | Script duration | Intended action | Observed deviation |
|---|---|---|---|
| A | 80 s | attentive, natural blinking | about one blink every 1–3 s |
| B | 80 s | frequent, about one blink/s | frequent blinks visible |
| C | 90 s | six 1.5–3 s closures | six actual closures about 0.94–2.19 s |
| D | 110 s | four yawns, about 20 s apart | four yawns and laughter around 92 s |
| E | 140 s | slow blinks, two closures, two yawns, two drops | three extra sustained closures in slow section; first drop about 1.45 s |

Reference: Codex reviewed headless raw-eye contact sheets around EAR/blendshape-assisted candidates, full-face 1 s overviews and interval boundary sheets. Schedules were navigation aids, never copied as truth. Blink points mark minimum lid opening; intervals mark visible start/end, typically uncertain by about 0.2 s. One annotator, not blinded, no inter-rater validation; candidate assistance can bias recall. Long yawn/laugh squints with visible iris were not labelled full closures. The old v1 references remain unchanged.

| Seq | Event | Truth | TP | FN | FP | Recall | Precision | F1 | Mean start latency (s) | After end (s) | Warning (s) | Processing FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | Blink | 33 | 24 | 9 | 0 | 0.727 | 1.000 | 0.842 | 0.192 | — | — | 28.498 |
| A | Long closure | 0 | 0 | 0 | 2 | 0.000 | 0.000 | 0.000 | — | — | — | 28.498 |
| A | Yawn | 0 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 | — | — | — | 28.498 |
| A | Head drop | 0 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 | — | — | — | 28.498 |
| B | Blink | 63 | 59 | 4 | 0 | 0.937 | 1.000 | 0.967 | 0.206 | — | — | 27.784 |
| B | Long closure | 0 | 0 | 0 | 2 | 0.000 | 0.000 | 0.000 | — | — | — | 27.784 |
| B | Yawn | 0 | 0 | 0 | 1 | 0.000 | 0.000 | 0.000 | — | — | — | 27.784 |
| B | Head drop | 0 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 | — | — | — | 27.784 |
| C | Blink | 15 | 7 | 8 | 1 | 0.467 | 0.875 | 0.609 | 0.187 | — | — | 28.498 |
| C | Long closure | 6 | 6 | 0 | 1 | 1.000 | 0.857 | 0.923 | 1.501 | 0.101 | 1.052 | 28.498 |
| C | Yawn | 0 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 | — | — | — | 28.498 |
| C | Head drop | 0 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 | — | — | — | 28.498 |
| D | Blink | 33 | 22 | 11 | 2 | 0.667 | 0.917 | 0.772 | 0.197 | — | — | 28.286 |
| D | Long closure | 0 | 0 | 0 | 12 | 0.000 | 0.000 | 0.000 | — | — | — | 28.286 |
| D | Yawn | 4 | 4 | 0 | 0 | 1.000 | 1.000 | 1.000 | 4.140 | -0.110 | — | 28.286 |
| D | Head drop | 0 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 | — | — | — | 28.286 |
| E | Blink | 22 | 15 | 7 | 1 | 0.682 | 0.938 | 0.789 | 0.197 | — | — | 20.043 |
| E | Long closure | 7 | 7 | 0 | 7 | 1.000 | 0.500 | 0.667 | 2.673 | 0.613 | 1.036 | 20.043 |
| E | Yawn | 2 | 2 | 0 | 1 | 1.000 | 0.667 | 0.800 | 4.468 | 0.068 | — | 20.043 |
| E | Head drop | 2 | 1 | 1 | 0 | 0.500 | 1.000 | 0.667 | 3.408 | 0.308 | — | 20.043 |

Reproduce the event table, level-time table and chart:
```bash
.venv/Scripts/python.exe scripts/step13_evaluation.py --lang de
```

![A-E event recall and precision](examples/evaluation.png)

The full CSV also includes median latency and recording FPS. Processing FPS above is a single measured run under concurrent verification load; it varies with machine load and is not capture FPS (A–E: 29.933/29.753/29.770/29.766/29.758). Blink latency is emission minus its marked point, not minus a known true end. Closure/yawn/head-drop events are reported at their end by design. D's −0.110 s mean after-end latency is within annotation uncertainty and reflects the MAR threshold crossing before visible mouth relaxation, not a negative processing time. Long-closure warning latency is about 1.04–1.05 s, near the fixed 1000 ms gate. Missing blinks are visible shallow/brief contacts and squints; E's missed first drop is shorter than the 2000 ms minimum. C matches all six closures; D all four yawns; E all seven observed closures and both yawns, but seven extra closures lower its precision to 0.500. Rows with no truth and no detections have conventional 0 recall/precision, not evidence of a miss; FP columns are the meaningful controls. Under this load E processes only 20.043 FPS versus 29.758 capture FPS: no real-time guarantee.

Scoring follows the existing event API: only the eye-calibration period is excluded (about 10 s); detection, bridging and pose-invalid shares use all decoded frames; EAR uses the post-eye span, MAR excludes guided mouth phases, and level times include the entire take including calibration/warm-up. Thus eye squints during mouth calibration and delayed calibration openings are real false alarms in these reported rows. No post-hoc 20 s crop or threshold tuning was used to improve them.

## Open Questions and Findings

1. **Across-person comparison:** not available, 1 person only (P1). `person2_normal` and `person3_normal` are missing because no other persons were available. Not a multi-person study; P1 comparison below cannot establish transfer.
2. **Speech/laughter:** post-20-s max MAR **0.305/0.319**, versus YAWN_MAR **0.320/0.488** (speech: fallback, laughter: personal); each **0 FP yawns during the actual condition**. Whole scored span: each **1 FP**, at 18.029–19.618 s / 18.032–19.678 s, delayed calibration openings. Automatic max-MAR includes these tails (0.806/0.839). Speech also opened during the 11–14 s closed-mouth phase, leaving insufficient contrast. Defaults unchanged; timing/phase validation before a higher factor.
3. **Head drops:** E: **2 truth events, 1 TP, 1 FN, 0 FP**; `gaze_down` and `talking`: each **0 truth, 0 TP, 0 FP**. First E drop about **1.45 s**, below the 2 s minimum. Usable against these two reading controls, but strong movement produces **1 FP**. Weight **10** stays unchanged and provisional: acted P1 gestures do not validate tiredness; duration alone cannot distinguish reading from falling asleep.
4. **Fatigue index:** whole clips include calibration/warm-up. The closure warning forces RED even below index 61.

| Seq | Max Index | GREEN (s) | YELLOW (s) | RED (s) | UNKNOWN (s) | Expectation and Outcome |
|---|---|---|---|---|---|---|
| A | 42.454 | 25.724 | 13.397 | 2.806 | 37.216 | green only: failed, yellow and false RED |
| B | 59.264 | 0.000 | 40.635 | 1.748 | 38.282 | at most yellow: failed, brief false RED |
| C | 47.772 | 6.651 | 41.317 | 3.292 | 39.436 | RED via warning, not index ≥61 |
| D | 40.261 | 6.685 | 62.387 | 2.822 | 38.937 | yellow/red met; RED accompanies false closures |
| E | 60.455 | 0.000 | 92.110 | 14.551 | 34.478 | RED via warning, index below 61 |

### Current P1 Threshold Comparison

24 scorable clips, 48 rows; `dark` excluded because a reliable event reference is unavailable. Both modes score the same post-eye-calibration span. Micro-F1 = 2TP/(2TP+FP+FN): fixed **0.801** (369/6/177), personal **0.813** (388/21/158), difference **+0.011**; totals include the explicitly problematic legacy `slow_blink` classification. Differences use unrounded TP/FP/FN scores, then round to three places. No generalisation to persons 2/3.

| P1 Condition | Fixed F1 | Personal F1 | Difference |
|---|---|---|---|
| `closures` | 0.692 | 0.692 | 0.000 |
| `dim` | 0.952 | 0.970 | 0.017 |
| `distance_100` | 0.963 | 0.963 | 0.000 |
| `distance_150` | 0.000 | 0.000 | 0.000 |
| `distance_40` | 0.870 | 0.700 | -0.170 |
| `gaze_down` | 0.727 | 0.727 | 0.000 |
| `gaze_lr` | 0.815 | 0.889 | 0.074 |
| `gaze_ud` | 0.400 | 0.400 | 0.000 |
| `glasses_off` | 0.976 | 1.000 | 0.024 |
| `glasses_on` | 0.154 | 0.979 | 0.825 |
| `headmove` | 0.950 | 0.950 | 0.000 |
| `headmove_strong` | 0.578 | 0.512 | -0.066 |
| `laughing` | 0.571 | 0.571 | 0.000 |
| `normal` | 0.988 | 0.988 | 0.000 |
| `occlusion` | 1.000 | 1.000 | 0.000 |
| `seq_A_alert` | 0.821 | 0.842 | 0.021 |
| `seq_B_frequent_blinks` | 0.976 | 0.967 | -0.008 |
| `seq_C_long_closures` | 0.667 | 0.609 | -0.058 |
| `seq_D_yawns` | 0.842 | 0.772 | -0.070 |
| `seq_E_combined` | 0.927 | 0.789 | -0.137 |
| `sidelight` | 0.828 | 0.756 | -0.072 |
| `slow_blink` | 0.000 | 0.111 | 0.111 |
| `talking` | 0.571 | 0.571 | 0.000 |
| `yawning` | 0.778 | 0.632 | -0.146 |

Reproduce:
```bash
.venv/Scripts/python.exe scripts/step9_calibration.py --compare --lang de
```

The following single command reproduces actual speech/laughter max MAR (rather than calibration tails) and yawn timestamps:
```powershell
.venv/Scripts/python.exe -c "from pathlib import Path
from blinkdetect.camera import VideoFileSource, frame_clock, stamp
from blinkdetect.config import Settings
from blinkdetect.pipeline import BlinkPipeline
from blinkdetect.thresholds import ThresholdName
for name in ('talking','laughing'):
    peak=0.0
    with VideoFileSource.open(Path('recordings')/(name+'.mp4')) as source, BlinkPipeline(Settings.load()) as pipeline:
        pipeline.start_calibration()
        clock=frame_clock(source)
        while (frame:=source.read()) is not None:
            m=pipeline.process(stamp(frame,clock))
            if m.timestamp>=20 and m.mar is not None: peak=max(peak,m.mar)
            if m.yawn_event is not None: print(name,m.yawn_event)
        print(name,'MAR after 20 s',peak,'YAWN_MAR',pipeline.threshold_set.value(ThresholdName.YAWN_MAR))"
```

### Ranked Proposals

1. **Validate calibration against actual phases:** one false yawn each in speech/laughter at 18–20 s; strong movement YAWN_MAR 0.098. Improve timing/quality checks, rerun the same references, no default increases to improve the table.
2. **Separate gaze, squints and pose interruptions:** `gaze_ud` F1 0.400, `gaze_down` 17.468 s false RED, D twelve extra closures. Controlled blendshape-fusion and per-eye-FSM experiments; pose gaps must not confirm unmeasured closure duration.
3. **Improve reference quality and recording coverage:** P1 only, three missing conditions, `dark` unscorable, `distance_150` F1 0. Independent blinded annotation, better lighting/eye size, more consenting persons. Legacy `slow_blink` v1 calls >500-ms events blinks: consistently annotate v2 before new comparisons, without relabelling old results.
4. **Personal baselines and learned weights require real labels:** A 42.454, B 59.264; correlated EAR features carry 65% default weight. Long alert/tired sessions and independent test people needed; acted gestures validate neither tiredness nor head-drop weight 10.

### Review and Package Check

Manual review since v1.5-equivalent commit `5cd492c`: `/code-review high` is unavailable here. Defect: clearing one manual eye threshold could produce T_CLOSE/T_OPEN **0.400/0.210**. Control measurement: the same 200 ms closure at 30 FPS counts **1 blink** with valid manual pair 0.400/0.500, but **0** after unsafe reset to 0.400/0.210. `without_override` rejects inversion; recalibration releases both halves atomically. Regression tests cover both reset directions, unchanged pipeline state on refusal and recalibration. No measurement threshold changed. Calibration tails, pose/squint false alarms and reference uncertainty remain deferred for the stated reasons.

Reproduce the control (second pair intentionally constructed directly in the detector to demonstrate the former invalid state, independently of the current reset API):
```powershell
.venv/Scripts/python.exe -c "from dataclasses import replace
from blinkdetect.blink import BlinkDetector
from blinkdetect.calibration import Thresholds
for close,opening in ((.4,.5),(.4,.21)):
    detector=BlinkDetector(replace(Thresholds.fallback(),t_close_manual=close,t_open_manual=opening))
    events=[detector.update(ear,i/30) for i,ear in enumerate([.6]*15+[.3]*6+[.6]*15)]
    print(close,opening,sum(e is not None and e.is_blink for e in events))"
```

Rebuilt with PyInstaller 6.22.2; embedded `fatigue`, `head_posture`, `thresholds`, `yawn` checked. Actual EXE started with `--source examples/sample_clip.mp4`, hidden headlessly, clean exit 0. Startup/bundling verified, not live-camera validation; demo sweep checks GUI processing.

### Packages and Versions

The pins are the measured environment, not claims that newer patch releases cannot work. Runtime packages are declared in `pyproject.toml`; pytest is the dev extra. `requirements.txt` also freezes transitive dependencies. PyInstaller 6.22.2 is a separately installed build tool, not a runtime dependency.

| Package | Pin | Reason |
|---|---|---|
| opencv-python | 4.11.0.86 | Capture, solvePnP, clipping; reproduce measured version |
| opencv-contrib-python | 4.11.0.86 | MediaPipe dependency; same version for the shared cv2 namespace |
| mediapipe | 0.10.35 | Tasks FaceLandmarker; no legacy solutions API |
| numpy | 1.26.4 (<2) | Measured project compatibility boundary; numerical signals |
| Pillow | 12.3.0 | Tk images and evaluation chart; reproducible renderer |
| pygrabber | 0.2 | Approved Windows device names, transitive comtypes |
| pytest | 9.1.1 | Reproducible development tests, not needed at runtime |

### Program Parts and Flow

| Module | Responsibility |
|---|---|
| `camera.py / fps.py` | File/camera source, media clock, frame rate |
| `landmarks.py / pose.py` | Face, eye landmarks, head pose and eye validity |
| `ear.py / calibration.py` | Median-3, modes, guided calibration, open baseline |
| `thresholds.py` | Automatic thresholds and manual overrides |
| `blink.py / yawn.py` | Time-based FSMs and one-time completion events |
| `head_posture.py` | Relative posture and non-pose-gated head drops |
| `perclos.py` | Time-weighted P80 over valid eye time |
| `fatigue.py` | Read Metrics only, windows, availability, levels and override |
| `pipeline.py` | One immutable Metrics per frame |
| `evaluation.py` | Truth matching, latency, throughput, comparison and robustness |
| `recorder.py` | CSV, events and metadata from the same Metrics |
| `worker.py / overlay.py` | Background worker / display without recomputation |
| `ui/ / __main__.py` | Main-thread widgets; shared application entry point |

```text
camera/file -> Frame + media clock -> landmarks -> EAR median-3 + pose
                                     |                |
                                     v                v
                              guided calibration -> ThresholdSet
                                     |                |
                                     +-----> blink FSM + P80 (eye validity gate)
                                     +-----> yawn FSM + head posture/drop (face gate)
                                                    |
                                                 Metrics
                                                    |
                                       fatigue windows/index/override
                                                    |
                                Metrics -> GUI / CSV / event evaluation
```

### Parameters and Limits

All 71 leaf fields of `Settings`, from `config.py`. L: literature-informed (P80: Wierwille/Dinges; blink duration: Schleicher 2008 / Soukupová–Čech). M: measured target-camera or PLAN-08 baseline decision. C: engineering choice, not validated; exact reasoning is in the corresponding config/module docstring. A weight is relative, not a probability. Samples are only filtering/export settings; event durations use milliseconds.

| Name | Default | Unit | Meaning | Source |
|---|---|---|---|---|
| `camera.index` | `0` | index | Fallback camera | M |
| `camera.width` | `640` | px | Capture width | M |
| `camera.height` | `480` | px | Capture height | M |
| `camera.backends` | `MSMF, DSHOW` | order | Backend preference order | M |
| `camera.prefer_front` | `true` | bool | Prefer named front camera | C |
| `signal.median_window` | `3` | samples | Decision-path median filter | C |
| `signal.calibration_seconds` | `10.0` | s | Eye calibration duration | C |
| `signal.min_separation` | `0.08` | EAR | Minimum mode separation | C |
| `signal.t_close_factor` | `0.35` | ratio | Close factor within separation | C |
| `signal.t_open_factor` | `0.55` | ratio | Reopen factor within separation | C |
| `signal.perclos_closed_factor` | `0.20` | ratio | P80 openness limit | L |
| `signal.track_baseline` | `true` | bool | Track open-eye baseline | M |
| `signal.baseline_window_s` | `30.0` | s | Open baseline window | C |
| `blink.min_closed_ms` | `70.0` | ms | Shortest accepted closure | M |
| `blink.max_blink_ms` | `500.0` | ms | Blink versus long-closure boundary | L |
| `blink.reopen_ms` | `40.0` | ms | Confirm reopening | C |
| `blink.gap_bridge_ms` | `300.0` | ms | Bridge face loss | C |
| `blink.long_closure_warn_ms` | `1000.0` | ms | Warn during active closure | C |
| `yawn.mar_threshold` | `0.32` | MAR | Fixed yawn fallback | C |
| `yawn.min_open_ms` | `1200.0` | ms | Minimum sustained opening | C |
| `yawn.close_confirm_ms` | `250.0` | ms | Confirm mouth closing | C |
| `calibration.mouth_closed_s` | `3.0` | s | Closed-mouth phase | C |
| `calibration.mouth_open_s` | `3.0` | s | Wide-mouth phase | C |
| `calibration.phase_gap_s` | `1.0` | s | Gap before each mouth phase | C |
| `calibration.yawn_factor` | `0.6` | ratio | Interpolate personal MAR threshold | C |
| `calibration.min_mouth_separation` | `0.15` | MAR | Accept mouth calibration | C |
| `posture.turn_deg` | `15.0` | deg | Turned class relative to neutral | C |
| `posture.tilt_deg` | `12.0` | deg | Tilted class relative to neutral | C |
| `posture.hysteresis_deg` | `3.0` | deg | Posture return deadband | C |
| `posture.head_drop_deg` | `15.0` | deg | Drop below neutral | C |
| `posture.head_drop_min_ms` | `2000.0` | ms | Minimum head-drop duration | C |
| `posture.head_drop_release_ms` | `300.0` | ms | Confirm drop release | C |
| `perclos.window_s` | `60.0` | s | PERCLOS time window | L |
| `perclos.min_validity` | `0.5` | ratio | Minimum valid-time share | C |
| `pose.max_yaw_deg` | `25.0` | deg | Absolute eye yaw gate | C |
| `pose.max_pitch_deg` | `20.0` | deg | Absolute eye pitch gate | C |
| `csv.dialect` | `excel_de` | name | Delimiter / decimal format | C |
| `csv.sample_every_n` | `1` | samples | Thin export only, retain events | C |
| `ui.language` | `de` | name | Initial language | C |
| `ui.graph_seconds` | `10.0` | s | Graph display window | C |
| `ui.calibrate_on_start` | `true` | bool | Guided calibration on start | C |
| `fatigue.perclos_weight` | `30.0` | weight | P80 weight | C |
| `fatigue.long_closure_weight` | `20.0` | weight | Long-closure weight | C |
| `fatigue.blink_duration_weight` | `15.0` | weight | Blink-duration weight | C |
| `fatigue.yawn_weight` | `15.0` | weight | Yawn weight | C |
| `fatigue.head_drop_weight` | `10.0` | weight | Head-drop weight | C |
| `fatigue.blink_rate_weight` | `10.0` | weight | Blink-rate weight | C |
| `fatigue.perclos_normal` | `0.075` | ratio | Normal P80 anchor | C |
| `fatigue.perclos_severe` | `0.15` | ratio | Severe P80 anchor | L |
| `fatigue.long_closure_normal` | `0.0` | events | Normal long-closure anchor | C |
| `fatigue.long_closure_severe` | `3.0` | events | Severe long-closure anchor | C |
| `fatigue.blink_duration_normal` | `150.0` | ms | Normal mean blink-duration anchor | L |
| `fatigue.blink_duration_severe` | `400.0` | ms | Severe mean blink-duration anchor | L |
| `fatigue.yawn_normal` | `0.0` | events | Normal yawn anchor | C |
| `fatigue.yawn_severe` | `3.0` | events | Severe yawn anchor | C |
| `fatigue.head_drop_normal` | `0.0` | events | Normal head-drop anchor | C |
| `fatigue.head_drop_severe` | `2.0` | events | Severe head-drop anchor | C |
| `fatigue.blink_rate_normal` | `20.0` | /min | Normal blink-rate anchor | C |
| `fatigue.blink_rate_severe` | `35.0` | /min | Severe blink-rate anchor | C |
| `fatigue.blink_window_s` | `60.0` | s | Blink-duration window | C |
| `fatigue.long_closure_window_s` | `120.0` | s | Long-closure window | C |
| `fatigue.yawn_window_s` | `300.0` | s | Yawn window | C |
| `fatigue.head_drop_window_s` | `300.0` | s | Head-drop window | C |
| `fatigue.min_feature_coverage` | `0.5` | ratio | Valid time per feature | C |
| `fatigue.min_blinks` | `3` | events | Minimum blink statistics count | C |
| `fatigue.min_weight_share` | `0.5` | ratio | Minimum available weight share | C |
| `fatigue.warmup_s` | `30.0` | s | Valid time after eye phase | C |
| `fatigue.yellow_from` | `31.0` | index | Yellow entry index | C |
| `fatigue.red_from` | `61.0` | index | Red entry index | C |
| `fatigue.level_hysteresis` | `4.0` | index | Downward level hysteresis | C |
| `evaluation.interval_tolerance_s` | `0.5` | s | Expand truth interval on both sides | C |

## Building the Windows package

```bash
.venv/Scripts/python.exe -m pip install pyinstaller
.venv/Scripts/python.exe -m PyInstaller packaging/blinkdetect.spec --noconfirm
```

Output: `dist/BlinkDetection/BlinkDetection.exe` with `_internal/`. The package
bundles the model; `config/settings.json` and `data/` are created writable next
to the .exe, and `packaging/START.txt` is copied beside it as the operator's
instructions. PyInstaller is a build tool only, not a runtime dependency.

Send clients the **whole** `dist/BlinkDetection` folder as a ZIP, not just the
exe. No Python installation or separate model download is required. Fully
extract to a writable folder, run `BlinkDetection.exe`, select a camera and
press **Start**; guided calibration takes about 20 seconds. The recipient's
Windows hardware still needs a separate test. Include only the approved sample
clip, not private recordings or personal `config/`/`data/` files from prior
sessions.

A check exe for what can only break when frozen — the model from the bundle,
the model from a path with umlauts and Arabic characters, camera names through
`pygrabber`; exit code 0 only when everything is OK:

```bash
.venv/Scripts/python.exe -m PyInstaller packaging/diag.spec --noconfirm
dist/diag_model_load/diag_model_load.exe
```

---

## Hand-over

### Reproducing everything on a clean machine

```bash
git clone https://github.com/HussienALfajer/blink-detection-prototype.git blinkdetect
cd blinkdetect
py -3.10 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pip install -e ".[dev]"
.venv/Scripts/python.exe scripts/fetch_model.py
.venv/Scripts/python.exe scripts/step0_check.py
.venv/Scripts/python.exe -m pytest
```

Apart from the explicitly consented short sample, the clone contains neither the model file nor private recordings; these are
excluded from version control. `fetch_model.py` fetches the model; the
recordings are produced with `tools/record_clip.py`. **Without
`recordings/reference_normal.mp4`** the tests that need a clip skip themselves,
and `scripts/run_all_steps.py` needs a recording of its own via `--clip`.

Producing your own reference recording:

```bash
.venv/Scripts/python.exe tools/record_clip.py reference_normal --seconds 45
.venv/Scripts/python.exe tools/annotate.py recordings/reference_normal.mp4 --speed 0.5
.venv/Scripts/python.exe scripts/step8_eval.py
```

### Sample Video and CSV

The user explicitly approved versioning this face-video extract on 2026-10-02. `examples/sample_clip.mp4` was cut with OpenCV from `reference_normal.mp4` starting at 20 s: 200 frames, 6.746 s, 1,046,254 bytes, 640×480, 29.646 FPS. All other face videos remain unversioned. First/last decoded frames were inspected. This short example is not a calibration/fatigue reference: export with `--no-calibrate`, because it is shorter than the 10 s eye phase and 30 s warm-up. The GUI still displays guided calibration; personal thresholds need a full recording or webcam.

```bash
.venv/Scripts/python.exe -m blinkdetect --source examples/sample_clip.mp4
.venv/Scripts/python.exe scripts/step7_export.py --source examples/sample_clip.mp4 --no-calibrate --out examples/sample_session.csv --lang de
```

Consistent artifacts: `sample_session.csv` (200 rows, 43 columns), `sample_session_blinks.csv` (7 events), `sample_session_meta.json` (settings, source, fallback thresholds and totals). The command reproduces measured values; absolute timestamps change. Observed: seven blinks, no long closures/yawns/head drops, PERCLOS 14.573 %, fatigue UNKNOWN. Rendered excerpt: original German header and first three rows, six selected columns out of 43:

| Bildnummer | Augenöffnungswert links | Augenöffnungswert rechts | Augenöffnungswert Mittelwert | Augenstatus | Blinzler gesamt |
|---|---|---|---|---|---|
| 0 | 0,2998 | 0,2794 | 0,2896 | offen | 0 |
| 1 | 0,3024 | 0,2850 | 0,2916 | offen | 0 |
| 2 | 0,2895 | 0,2734 | 0,2896 | offen | 0 |

Fresh installation actually performed in `data/plan12_fresh`: local no-hardlink clone, independent Python 3.10.11 venv, both pip commands, independent SHA-256-checked model download, step0 BEREIT. Current source/artifacts overlaid before tests without copying private videos: **3490 passed, 12 skipped**. Skips need unversioned reference recordings. Full local suite: **3502 passed**. To run the complete demo sweep, first record the full reference clip; this 6.746 s sample cannot satisfy its calibration expectations.

### Where the numbers come from

| Number | Reproduce with |
|---|---|
| frame rates per backend, opening time | `tools/camera_probe.py --modes` |
| inference time, detection rate | `scripts/step0_check.py --live`, `scripts/step2_landmarks.py` |
| calibration 0.299 / 0.080 | `scripts/step3_ear.py --source recordings/reference_normal.mp4` |
| 41 blinks, avg 163 ms | `scripts/step4_blinks.py --source …` |
| PERCLOS 16.4 % | `scripts/step5_perclos.py --source …` |
| 1351 rows, now 43 columns | `scripts/step7_export.py --source recordings/reference_normal.mp4` |
| test protocol (F1 per condition) | `scripts/step8_eval.py` |

Every one of these comes from a measurement on the target machine, not from the
literature. If the hardware changes, the camera numbers (*Measured facts* in
`CLAUDE.md`) have to be measured again; all the others follow from the
recordings and stay valid.

### Deliberately out of scope

- no medical validation, no clinical comparison, no statement about fitness to
  drive
- no simultaneous multi-person detection — the largest face box is tracked and
  the count is reported
- no night vision, no infrared camera, no handling of reflections in glasses
- GUI stores CSV, not images; recording/annotation tools stay local, no cloud service
- no external alerts (sound/email); local status warnings and traffic light are present
- no installer and no unattended operation — the Windows package under
  `packaging/` is an unpackable folder, not an installer

### Earlier Proposals (v1.4)

Ordered by value:

1. **Re-annotate `sidelight`.** This row's eleven false alarms look like
   shallow, genuine blinks (see *Test protocol*). Only a visual check on
   enlarged eye crops decides whether the row scores F1 0.756 or close to
   1.000 — and whether the answer concerns a threshold or the reference.
2. **Record additional persons and `two_people`** when they become available.
   `distance_40`, `distance_100` and `distance_150` are now reviewed.
3. **Fuse the learned blink coefficient with the EAR.** On the reference clip
   `eyeBlinkLeft`/`eyeBlinkRight` separate all 56 annotated blinks by +0.230
   with no overlap at all, and at the single missed blink they hold for 135 ms
   where the EAR holds for 34 ms. Criterion: EAR below `t_close` **or**
   coefficient above the threshold — hysteresis and milliseconds unchanged.
   Expected: recall 0.976 → 1.000 at unchanged precision, at zero cost, because
   the value is already computed.
4. **Enforce a frame-rate floor.** Below 15 fps short blinks are lost
   systematically. A measurement at 12 fps is not a poor detector but a
   measurement outside its range of validity — and it must not look like one
   inside it.
