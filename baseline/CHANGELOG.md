# Änderungsverlauf

*Deutsch · [English version below](#changelog)*

Ein Abschnitt je Arbeitspaket. Die Umsetzung lief entlang von `plans/`; jeder
Plan wurde in einer eigenen Sitzung ausgeführt und abgeschlossen. Die
ausführliche Begründung jeder Entscheidung steht im Fortschrittsprotokoll in
[`plans/README.md`](plans/README.md), die fachliche in den Docstrings der
jeweiligen Module.

Die Aufgabenpakete entstanden am **21.08.2026**, die Nachträge ab v1.1 sind
einzeln datiert. Die Testzahl ist die Zahl, die `pytest` am Ende des
jeweiligen Pakets meldete.

## v1.0 — 2026-08-21 — Abgabe

Vollständiger Regressionsdurchlauf über alle neun Demoskripte, übergreifende
Architektur- und Sprachprüfungen als Tests, Neuinstallation aus einem leeren
Verzeichnis verifiziert, vollständige zweisprachige Dokumentation.

- **neu:** `scripts/run_all_steps.py` — führt alle Demoskripte gegen eine
  Aufnahme aus und vergleicht ihre Ausgabe mit dem Nachrichtenkatalog
- **neu:** `python -m blinkdetect` als Einstiegspunkt; `scripts/step6_gui.py`
  ruft ihn auf, statt die Verdrahtung zu wiederholen
- **neu:** `tests/test_integration.py` — Architektur-, Sprach-, Schwellen- und
  Abschaltregeln als Tests statt als Checkliste
- **neu:** `README.md` (überarbeitet), `docs/README.md`,
  `docs/09_architektur.md`, diese Datei
- **neu:** `BlinkApp.measuring` und `BlinkApp.last_metrics` — nur lesend, damit
  der Regressionsdurchlauf das Fenster steuern kann, ohne in es hineinzugreifen
- **behoben:** eine fehlerhafte `config/settings.json` erzeugte bei
  `python -m blinkdetect` und `scripts/step6_gui.py` einen Traceback statt der
  übersetzten Zeile, die jedes andere Skript ausgibt — `Settings.load()` stand
  vor der Fehlerbehandlung statt darin
- **behoben:** zwei Lücken im Regressionsdurchlauf selbst — eine Erwartung
  ohne verwertbares Textstück galt stillschweigend als erfüllt, und
  `check.ready` („BEREIT") ist in `check.not_ready` („NICHT BEREIT")
  enthalten, sodass die Ausgabeprüfung für Schritt 0 nichts belegte. Erwartungen
  ohne Textstück gelten jetzt als **nicht** erfüllt, `Step.forbid` benennt
  Ausgaben, die *nicht* erscheinen dürfen, und ein Test prüft beim Schreiben der
  Tabelle, dass jede Erwartung überhaupt greifen kann
- Tests: 1625 → **2099**

## v1.1 — 2026-08-22 — Zweite Protokollzeile und Excel nachgemessen

Nachtrag zur Abgabe. Kein Codeänderung an der Kernlogik — beide Punkte sind
Messungen, die vorher als „braucht einen Menschen" ausgewiesen waren.

- **neu:** `recordings/dim.truth.json` — die Aufnahme `dim.mp4` lag seit dem
  21.08. unannotiert auf der Platte und ist jetzt ausgewertet: **F1 0,954**,
  Präzision 0,969, Trefferquote 0,939, TP 31 / FP 1 / FN 2, PERCLOS 19,8 %,
  Gesichtserkennung 100 %. Das Protokoll hat damit **zwei von zwölf** Zeilen
- **Befund:** die Aufnahme `dim` ist **nicht dunkel**. Mittlere Bildhelligkeit
  145,9 gegen 143,9 in der Normalaufnahme, über 50 s auf zwei Graustufen
  konstant; was das schwächere Raumlicht erzeugt hat, ist **20 % weniger
  Schärfe** (Laplace-Varianz 508 gegen 635). Damit ist die Vorhersage aus
  Abschnitt 5.3 bestätigt: die Automatik verlängert die Belichtungszeit, statt
  die Verstärkung anzuheben
- **Befund:** der eine Fehlalarm dieser Zeile ist diagnostiziert. Der geöffnete
  EAR-Wert fällt nach dem Kalibrierfenster um **0,058 (−18 %)**, `t_open` liegt
  danach nur noch 2,5 statt gut sechs Standardabweichungen unter dem geöffneten
  Auge, und ein Zusammenkneifen genügt. Daraus wurde die neue Verbesserung
  **5.6 „Die Grundlinie der Kalibrierung nachführen"**
- **neu:** `docs/07` §In echtem Excel gemessen — Excel 16.0 wurde per
  COM-Automatisierung mit den erzeugten Dateien geöffnet und das Raster wieder
  ausgelesen. Auf diesem en-US-System liefert `--dialect standard --lang en`
  23 Spalten, korrekte Kopfzeile und echte Zahlen; `excel_de` zerfällt dort in
  eine Spalte, und `standard` mit `--lang de` verliert die Umlaute an die
  ANSI-Codepage
- Tests unverändert: **2099**

## v1.2 — 2026-08-22 — Fehlalarm im Regressionsdurchlauf und Nachzug der Doku

Aus einem vollständigen Durchgang durch Code, Tests und Dokumentation. Ein
echter Fehler, zwei nachgezogene Stellen — und eine Feststellung, die
**nicht** zu einer Änderung geführt hat.

- **behoben:** `scripts/run_all_steps.py` meldete `step6_gui` als
  fehlgeschlagen, obwohl das Fenster fehlerfrei lief. `GUI_SECONDS` stand auf
  60 s, gesetzt unter der Annahme, eine 45,5-s-Aufnahme werde ungefähr in
  Echtzeit verarbeitet. Sie wird es nicht: die Inferenz sitzt in der Schleife,
  und die Dauer hängt davon ab, was der Rechner sonst tut. Zwei Durchläufe
  über dieselbe Aufnahme, gleicher Code: **31 s** bei unbelastetem Rechner,
  **83 s** bei belastetem. Die ehrliche Angabe ist also ein *Band*, und 60 s
  lagen mittendrin — deshalb ging der Schritt lange durch und fiel dann durch,
  ohne dass sich etwas geändert hätte. Im langsamen Lauf war das Fenster nicht
  defekt: mit genügend Zeit meldete es die dokumentierten 41 Blinzler und
  16,4 % und beendete seinen Thread sauber. Die Konsolenschritte durchlaufen
  dasselbe Band (64–109 s) und waren nie betroffen, weil für sie die
  600-s-Zeitgrenze des Unterprozesses gilt. Die Obergrenze steht jetzt auf
  **240 s**, und der Docstring nennt beide Messungen, damit sie nicht wieder
  auf einen Schätzwert zurückfällt
- **behoben:** `scripts/step4_blinks.py` führte eine eigene Kopie von
  `frame_clock()` — genau das, wogegen der Docstring in `camera.py`
  ausdrücklich argumentiert. Verhalten identisch, aber eine spätere Änderung an
  der Uhrenwahl hätte acht Einstiegspunkte erreicht und den neunten verfehlt.
  Die Kopie ist entfernt; ihre einzige eigenständige Aussage — warum der
  Bildindex und nicht `CAP_PROP_POS_MSEC` — steht jetzt in
  `camera.frame_clock()`
- **behoben:** `docs/06` beschrieb den **CSV-Export** noch als „vorhanden und
  deaktiviert, Aufgabe 7 aktiviert ihn" und führte ihn unter *Bekannte
  Grenzen*. Aufgabe 7 hat ihn längst aktiviert. Die Tabelle nennt jetzt acht
  statt sieben Bedienelemente (das Auswahlfeld **CSV-Format** fehlte ganz),
  beschreibt das tatsächliche Verhalten des Knopfes, und der Fensterplan zeigt
  Format-Auswahl und „Aufzeichnung läuft". Deutsch und Englisch, dazu die
  Verweise in `docs/README.md`
- **behoben:** vier Zeilen der beiden ASCII-Fensterpläne waren ein Zeichen
  breiter als ihr Rahmen
- **neu:** `docs/06` §Am Livebild zu prüfen führt die zwei noch offenen Punkte
  9 und 10 auf — die **kalibrierte** Livestrecke und den CSV-Export in einem
  echten Excel. Die acht geprüften Punkte bleiben unverändert daneben stehen
- **nicht geändert:** `requirements.txt`. `matplotlib`, `sounddevice` und
  `opencv-contrib-python` werden von keiner Datei importiert und sahen deshalb
  überflüssig aus. Sie sind es nicht: `mediapipe` 0.10.35 deklariert alle drei
  als Laufzeitabhängigkeit. Ein Herausnehmen hätte `pip` dazu gebracht, sie als
  Abhängigkeit von `mediapipe` doch wieder zu ziehen — nur **ungepinnt**, was
  genau den Zweck der eingefrorenen Datei aufhebt. Die 28 Einträge sind
  vollständig aus den fünf Wurzeln erreichbar, keiner ist überzählig
- Tests unverändert: **2099**; Regressionsdurchlauf wieder **9 von 9**

## v1.3 — 2026-08-22 — Sechs Bedingungen nachgemessen

Sechs der zehn zuvor unannotierten Zeilen der Testmatrix sind jetzt gemessen,
dazu eine siebte gezielt ohne Blinzel-Zeile ausgewertet. Kein Codeänderung an
der Kernlogik — jede neue Zahl kommt aus einer echten Aufnahme, annotiert
frame-genau und gegen das Werkzeug aus Aufgabe 8 laufen gelassen.

- **neu:** `recordings/{sidelight,glasses_on,glasses_off,slow_blink,
  occlusion,headmove}.truth.json` — sechs neue Referenzannotationen, jede
  einzelne Spanne auf vergrößerten Augen-Kontaktbögen bestätigt (nicht nur per
  Schwellenwert gesucht). `docs/testprotokoll.csv` wächst von zwei auf acht
  Zeilen, F1 zwischen 0,111 und 1,000, im Mittel 0,748
- **Befund:** `glasses_on` und `sidelight` scheitern an derselben Ursache —
  die Kalibrierung findet echte, aber flache Lidschlussmoden
  (`ear_closed / ear_open` 0,62–0,65) und verwirft sie über
  `MAX_CLOSED_OPEN_RATIO = 0,5`, obwohl der ursprünglich für dieses Verhältnis
  gemessene „niemand blinzelt"-Bereich bei 0,79–0,84 liegt. Beide Sitzungen
  fallen auf die Literaturwerte zurück; bei `glasses_on` passen die nicht zur
  Person und die Trefferquote bricht auf 0,083 ein. Daraus die neue
  Verbesserung **5.7** in `docs/08`
- **Befund:** `distance_150` (≈150 cm) erhält bewusst **keine** Zeile in der
  Tabelle. Die Gesichtserkennung selbst bricht auf 10,9 % ein (Gesichtsbox
  57 px gegen 171 px bei 70 cm) — eine erzwungene Blinzel-Referenz hätte die
  eigene Ratesicherheit gemessen, nicht die Erkennung. Die Erkennungsrate
  allein beantwortet die in `docs/08` §6.1 offene Frage nach 150 cm
  vollständig
- **Befund:** in `occlusion` überschneiden sich zwei echte Handbedeckungen
  (je 2–4 s) mit keinem der 22 bestätigten Lidschläge, und die
  Handbedeckungen selbst lösen nichts aus — F1 1,000. In `headmove` verdeckt
  dieselbe Geste nur ein Auge; ein echter Lidschlag des sichtbaren Auges wird
  trotzdem korrekt gezählt
- **Befund:** `slow_blink` bestätigt die Blinzler/lange-Schließung-Grenze bei
  500 ms exakt — alle 20 absichtlich gehaltenen Schließungen dauern
  538–1145 ms und werden folgerichtig als lange Schließungen gewertet, nicht
  als Lidschlag (F1 0,111, mit voller Absicht)
- **Korrektur während der Annotation:** zwei automatisch gefundene Kandidaten
  in `headmove` sahen wie eine Handgeste aus und wurden zunächst verworfen;
  eine Vollbildprüfung zeigte das sichtbare, unverdeckte Auge klar
  geschlossen — beide wieder aufgenommen (F1 0,895 → 0,950). Zwei Kandidaten
  in `glasses_off` fielen unter die automatische Suchschwelle, zeigten bei
  6-facher Vergrößerung aber ein echtes, nur flaches Lidsenken — ebenfalls
  nachgetragen (F1 0,950 → 1,000)
- Tests unverändert: **2099**

## v2.0 — 2026-10-02 — Robustheit, Systemevaluierung und Übergabe

- **Kundenpaket-Nachtrag:** zweisprachige `START.txt` erklärt die vollständige Augen-/Mundkalibrierung, Index-Aufwärmzeit, manuelle Grenzwerte und die Grenzen des kurzen Beispielclips; README erklärt den ZIP-Versand ohne Python und ohne private Sitzungsdateien. Keine pauschalen Virenscanner-Ausnahmen empfohlen.

- **Messungen:** 25 vorhandene Bedingungen, 17 neue v2-Referenzdateien nach headless Kontaktbogenprüfung; Skriptzeitpunkte nur zur Navigation. `dark` ist nach Gamma-/Rohbildprüfung nicht sicher ereignisannotierbar: leere Listen bedeuten hier unbekannt, Scores bleiben leer. `person2_normal`/`person3_normal` fehlen mangels weiterer Personen, `two_people` nicht aufgenommen. `closures` wurde wegen Kalibrierung und Abständen 70 statt 60 s aufgenommen. Alte v1-Ereignismarken unverändert, Befundnotizen ergänzt.
- **Aufgabe 10/13:** Robustheits-CSV mit Gesicht/Überbrückung, EAR-Trennung/Streuung, allen vier Ereignistypen und Fehlalarmen, MAR/EAR/Pose, Ampelzeiten und manuellen Befundnotizen; `step10_robustness.py` und erweiterte Matrix. A–E-Ereignistabelle, Latenz/Tempo, CSV und Diagramm samt versionierter Kopie. Schwellen nicht getunt. Vollverzeichnis-Demos 8/10/13 erhalten eine 2400-s-Prüfgrenze statt 600 s für die nun 25 Clips; Detektorzeiten unverändert.
- **Frage 1:** nicht verfügbar, nur 1 Person P1; keine Mehrpersonenstudie. 24 auswertbare Clips, Mikro-F1 fest **0,801**, persönlich **0,813**, Differenz **+0,011**. Brille an **0,154→0,979**, E **0,927→0,789**; Nutzen ist bedingungsabhängig.
- **Frage 2:** tatsächliches Sprechen/Lachen nach 20 s Max MAR **0,305/0,319**, Schwellen **0,320 Fallback / 0,488 persönlich**, jeweils **0 FP** dort. Gesamt je **1 FP-Gähnvorgang** bei 18–20 s aus verspäteter Kalibrieröffnung; Gesamt-Max-MAR **0,806/0,839** enthält diese Nachläufer. Zeit-/Phasenprüfung vorgeschlagen, kein höherer Default.
- **Frage 3:** E **1 TP/1 FN/0 FP** bei zwei Referenzabsenkungen; Lesekontrollen `gaze_down`/`talking` je **0 FP**. Erste Geste nur **1,45 s**; starke Bewegung **1 FP**. Gewicht **10** bleibt vorläufig, keine Müdigkeitsvalidierung durch gestellte P1-Gesten.
- **Frage 4:** A nicht nur grün, B nicht höchstens gelb: falsches Rot. C/E rot durch Schließwarnung unter numerischem Index 61; D gelb/rot, Rot aber bei falsch erkannten Schließungen. Ganze Aufnahmezeiten:

| Seq | Max Index | Grün s | Gelb s | Rot s | Unbekannt s |
|---|---|---|---|---|---|
| A | 42,454 | 25,724 | 13,397 | 2,806 | 37,216 |
| B | 59,264 | 0,000 | 40,635 | 1,748 | 38,282 |
| C | 47,772 | 6,651 | 41,317 | 3,292 | 39,436 |
| D | 40,261 | 6,685 | 62,387 | 2,822 | 38,937 |
| E | 60,455 | 0,000 | 92,110 | 14,551 | 34,478 |

- **Defekt behoben:** manuelle Augenschwelle einzeln auf Auto zurücksetzen konnte die Hysterese invertieren (0,400/0,210); eine identische 200-ms-Schließung bei 30 FPS zählt mit gültigem Paar 0,400/0,500 **1 Blinzler**, nach unsicherem Reset auf 0,400/0,210 **0**. `ThresholdSet.without_override` verweigert die Inversion; Re-Kalibrierung löst beide manuellen Hälften atomar. Regressionstests für beide Richtungen, Pipeline-Unverändertheit und Re-Kalibrierung. Ausnahme vom reinen Dokumentationsumfang ausdrücklich begründet.
- **Übergabe:** beide README-Sprachen enthalten alle 71 Settings-Felder (AST-Test), Pins/Gründe, 14 Demos, Modulplan/Datenfluss, Grenzen und gemessene priorisierte Vorschläge. Nutzer erlaubt den 6,746-s-/1.046.254-Byte-Beispielclip; 200 Zeilen/43 Spalten, sieben Blinzler, Ereignis-CSV/Sidecar. Keine weiteren Gesichtsvideos versioniert.
- **Verifiziert:** vollständiger pytest-Lauf **3502 bestanden**; tatsächliche frische Installation mit eigener venv/Modell-Download **3490 bestanden, 12 aufnahmenabhängige Tests übersprungen**. Windows-Paket neu gebaut, vier neue Kernmodule im Archiv geprüft, tatsächlicher headless `--source`-Start/Exit 0. Manuelle Review seit `5cd492c` ersetzt den nicht verfügbaren Slash-Befehl; Kalibrier-/Pose-/Referenzbefunde bleiben mit Gründen zurückgestellt. Vollständiger Demo-Sweep und alle drei Messbefehle sind im Planprotokoll dokumentiert.

## v1.7 — 2026-10-01 — Müdigkeitsindex und Ereignis-Evaluierung

- Regelbasierter Index 0–100 aus sechs Merkmalen mit den PLAN-11-Ankern,
  zeitgewichteter Deckung, 30 s Aufwärmen, Gewichtsrenormierung, vier Punkten
  Stufenhysterese und sofortigem Rot-Override bei laufender langer Schließung.
- Ampel mit Text, Index, sechs Beitragsbalken und modaler **Gewichtung…**:
  ganzzahlige Gewichte 0–100, Vorschau, Standard und persistentes Speichern;
  der Worker übernimmt Änderungen verzögert und behält die Fenster.
- `Metrics.fatigue`, neun neue CSV-Spalten (43 insgesamt), Farbwechsel und
  Maximum im Sidecar. Kein Detektor verändert. Referenzmaximum 40,88,
  `slow_blink` 66,67; die Referenzrate von etwa 69/min bleibt absichtlich hoch.
- Wahrheit v2 mit Sequenz und Intervallen, abwärtskompatible v1-Dateien,
  größter Überlapp als 1:1-Matcher, Melde- und Warnlatenz, Verarbeitungs-FPS
  getrennt von Aufnahme-FPS, zweisprachige CSV/Markdown-Tabellen und Pillow-PNG.
  Punktwahrheit für Blinzler enthält kein Ende: entsprechende Latenz bleibt leer.
- L/Y/H markieren Intervalle; offene Intervalle bei EOF/Speichern sind Fehler.
  `step12_fatigue.py` und `step13_evaluation.py` im Durchlauf mit Ausgabeprüfung.
  Fehlende Sequenzen A–E werden ausdrücklich genannt; Aufnahmen folgen PLAN-12.
- Der Index ist nicht validiert, kein medizinisches Gerät nach MDR; angepasste
  Gewichte benötigen beschriftete Müdigkeitsdaten, die das Projekt nicht hat.
- Tests: 2975 → **3385**, alle erfolgreich, ohne Livekamera.

## v1.6 — 2026-10-01 — Geführte Kalibrierung, Grenzwertfeld, lange Schließungen, Kopfhaltung

Aufgaben 9 und 11 des zweiten Aufgabenpakets (PLAN-10).

- **neu: geführte Kalibrierung** — Augen (10 s, unverändert), Mund
  geschlossen (3 s), Mund weit offen (3 s), je 1 s Pause davor, deren Bilder
  verworfen werden. Daraus: die Augenschwellen wie bisher, die **Gähnschwelle**
  (`MAR_zu + 0,6·(MAR_offen − MAR_zu)`) und die **neutrale Kopfhaltung**
  (Median über die Augenphase). Jeder Teil fällt einzeln zurück; der Mund bei
  einer Öffnung unter 0,15 auf die feste Schwelle 0,32 — **auf allen neun
  Aufnahmen**, weil sie älter als die Mundphasen sind, und das Programm sagt
  es. Die Oberfläche startet die Kalibrierung bei jedem **Start** von selbst
  (`ui.calibrate_on_start`)
- **Augenpfad unverändert, nachgewiesen:** Referenzaufnahme weiterhin offen
  **0,2996** / geschlossen **0,0801**, 41 Blinzler, PERCLOS 16,4 % in `step5`;
  gezählt wird ab dem Ende der Augenphase, während der Mundphasen ruht nur
  die Gähnerkennung
- **neu: `thresholds.py` und das Feld „Grenzwerte“** — sechs Grenzwerte mit
  automatischem Wert, manuellem Eingabefeld, **↺ auto** und Etikett
  `auto`/`manuell`/`Literatur`. Ein manueller Wert friert die Nachführung ein,
  eine umgekehrte Hysterese wird mit Meldung abgelehnt, eine neue
  Kalibrierung ersetzt nur die automatischen Werte. Überschreibungen gehen ins
  `_meta.json`, nie in `settings.json`
- **neu: lange Schließungen** — laufende Schließdauer, **Warnung ab 1000 ms
  noch während der Schließung**, in der Statuszeile direkt unter „kein
  Gesicht“; das Ereignis sagt, ob die Warnung erreicht wurde. `slow_blink`:
  16 lange Schließungen, eine mit Warnung
- **neu: `head_posture.py`** — fünf Klassen relativ zur neutralen Haltung mit
  3° Hysterese, anatomisch links/rechts; **Vorzeichen an `headmove.mp4`
  gemessen** und per Test festgehalten (Gieren > 0 = links der Person,
  Nicken > 0 = oben). **Kopfabsenkung**: > 15° unter neutral für ≥ 2 s, einmal
  am Ende gezählt, nicht an die Kopfhaltungsgrenze gebunden
- **Ereignisdatei** (`_blinks.csv`, Name beibehalten) enthält jetzt auch
  Gähnen und Kopfabsenkungen, dazu Beginn (ISO), „Warnung erreicht“ und
  Spitzenwert; die Messdatei hat **34 statt 28 Spalten**, alle neuen hinten
- **neu: `compare_thresholds()` und `step9_calibration.py --compare`** — feste
  gegen persönliche Grenzwerte über dieselbe Spanne; `glasses_on` F1 0,154 →
  0,979, `sidelight` 0,828 → 0,756, sonst gleich oder besser. **Eine Person**
  auf allen Aufnahmen — das steht in Tabelle und README
- **neu:** `step9_calibration.py`, `step11_features.py`, beide im
  Regressionsdurchlauf mit Ausgabeprüfung
- **Befund für PLAN-12:** auf `headmove.mp4` entstehen während der
  Kopfdrehungen drei lange Schließungen (1,9–4,5 s) mit Warnung — echte
  Lidschlüsse oder Verkürzung durch die Drehung, ist offen
- Mindesthöhe des Fensters 600 → **680 px** (gemessen: 675 px mit den neuen
  Zeilen und dem Grenzwertfeld)
- Tests: 2387 → **2975**

## v1.5 — 2026-09-30 — Gähnerkennung, Video in der Oberfläche, Kameranamen

Sechs Funktionen aus einem früheren Prototyp (Stand 31.08.) übernommen — nicht
kopiert, sondern nach den Regeln dieses Projekts neu gebaut: Millisekunden
statt Bildzählung, ein Kernmodul ohne Tkinter, jede Zeichenkette zweisprachig,
jede Aussage getestet.

- **neu:** `yawn.py` — Mouth Aspect Ratio aus drei inneren Lippenabständen
  und ein Zustandsautomat, der eine Öffnung ab `MAR ≥ 0,32` und **1,2 s**
  einmal beim Schließen als Gähnen zählt; Einbrüche unter **250 ms** teilen
  ein Gähnen nicht. Bewusst **nicht** an die Kopfhaltung gebunden (der Kopf
  kippt beim Gähnen nach hinten); Ausfälle über 300 ms verwerfen die
  begonnene Öffnung. `Metrics` trägt `mar`, `mouth_state`, `yawn_count`,
  `last_yawn_duration_ms`, `yawn_event`; die Oberfläche zeigt vier neue Werte,
  das Bild den Mund in Magenta, das `_meta.json` die Zahl der Gähnvorgänge
- **Befund:** auf allen neun Aufnahmen liegt der MAR bei geschlossenem Mund
  bei 0,003–0,02 und nie über 0,196 — die volle Pipeline zählt dort
  **0 Gähnvorgänge**. Echtes Gähnen ist noch nicht aufgenommen; die Schwellen
  sind als ungemessen gekennzeichnet, der Testplan steht im README
- **neu:** **Videodatei öffnen** in der Oberfläche — derselbe Weg wie
  `--source`, also in Medienzeit; **Kamera wählen** schaltet zurück
- **neu:** Gerätenamen im Kameradialog über `pygrabber` (DirectShow), dazu
  **Neu suchen**. Ohne gespeicherte Wahl startet das Programm mit der Kamera,
  deren Name „front“ enthält; die Windows-Hello-Infrarotkamera wird nie
  gewählt. Die erste Wahl im Dialog setzt `camera.prefer_front` auf `false`
- **neu:** CSV-Spalte **Quelle** (Dateiname oder `camera:<Index>`) und die
  vier Mundspalten — **28 statt 23 Spalten**, alle neuen **hinten angefügt**,
  sodass jede bestehende Spaltenposition unverändert bleibt
- **neu:** `Esc` und `Q` schließen das Fenster, `Esc` im Kameradialog nur den
  Dialog
- **Werkzeugleiste zweizeilig:** mit dem Videoknopf brauchte eine Zeile
  **1223 px** gegen das 1120 px breite Fenster, abgeschnitten wurde der
  CSV-Export — gemessen, bevor es jemand sehen musste. Sprache, CSV-Format und
  Export stehen jetzt in einer zweiten Zeile (je Zeile ≤ 793 px, passt auch in
  die Mindestbreite 880 px); die Mindesthöhe steigt von 560 auf **600 px**,
  weil das Fenster jetzt 587 px anfordert. Ein Test hält beides in beiden
  Sprachen fest
- **behoben:** das Modell wird als Bytepuffer übergeben (`model_asset_buffer`).
  **Nachgemessen:** mit `model_asset_path` scheiterte das Laden aus einem
  Ordner `Jürgen_مستخدم` — genau das, was ein Windows-Benutzername mit Umlaut
  oder arabischen Zeichen vor jede installierte Kopie setzt
- **Paket geprüft:** `packaging/diag.spec` baut jetzt eine Prüf-Exe für drei
  Dinge, die nur eingefroren brechen können; gebaut und ausgeführt: Modell aus
  dem Paket **OK**, Modell aus nicht-ASCII-Pfad **OK**, Kameranamen über
  `pygrabber`/`comtypes` **OK**
- **neue Laufzeitabhängigkeit:** `pygrabber==0.2` (zieht `comtypes==1.4.17`),
  nur unter Windows; ohne sie werden Kameras durchnummeriert
- Tests: 2202 → **2387**; Regressionsdurchlauf **9 von 9**

## v1.4 — 2026-09-30 — Kalibrierung für flache Lidschläge, nachgeführte Grundlinie, Kameraauswahl, Windows-Paket

Zwei der in v1.1/v1.3 gemessenen Verbesserungen sind umgesetzt, jede gegen
dieselbe Testmatrix nachgemessen. Dazu die Kameraauswahl und das
Windows-Paket, beide bis hierhin nicht versioniert, und zwei Fehler, die eine
Durchsicht der Kameraauswahl gefunden hat.

- **neu (Verbesserung 5.7):** `MAX_CLOSED_OPEN_RATIO` 0,5 → **0,72**. Die
  Grenze war an simulierten Kalibrierungen gesetzt; echte Aufnahmen zeigen
  Lidschlagmoden bis 0,645 (`glasses_on` 0,616, `sidelight` 0,645), während
  blinzelfreie Stichproben aus echten Aufnahmen erst bei **0,857** beginnen.
  Ergebnis: `glasses_on` **F1 0,154 → 0,979**, `sidelight` Trefferquote
  0,706 → 1,000
- **Befund, offen:** `sidelight` erhält dabei **11 zusätzliche Erkennungen**
  (Präzision 1,000 → 0,607, F1 0,828 → 0,756). Alle elf fallen mit einem
  Blinzelkoeffizienten des Modells von 0,37–0,66 zusammen (echte Lidschläge
  0,54–0,68) und sind flach (EAR-Tiefe 0,075–0,142). Die Annotation dieser
  Aufnahme wurde per Schwellenwertsuche vorgeschlagen und dann bestätigt —
  flache Lidschläge unter der Suchschwelle konnte sie nicht vorschlagen, wie
  schon zweimal in `glasses_off`. Die elf Stellen sind **Kandidaten für eine
  Nachannotation**, keine bestätigten Fehler; die Referenz wurde bewusst
  **nicht** angepasst, um die eigene Änderung nicht schönzurechnen
- **neu (Verbesserung 5.6):** `calibration.BaselineTracker` — die
  Blinzelschwellen folgen dem geöffneten Auge (85. Perzentil der letzten 30 s
  im Zustand `OPEN`), `ear_closed` bleibt fest, beide Kalibrierprüfungen
  gelten weiter. **PERCLOS bleibt an der Kalibrierung verankert**, und die
  Literaturwerte werden nie nachgeführt. Abschaltbar über
  `signal.track_baseline`. Ergebnis: `dim` **F1 0,954 → 0,970**; der
  vorhergesagte Wegfall des Fehlalarms bei 21,8 s tritt **nicht** ein — ein
  30-s-Fenster ist dort noch nicht gefüllt. 20 s entfernten ihn (P 1,000),
  kosteten aber einen Treffer; bei gleichem F1 blieb das vorsichtigere Fenster
- `pipeline.blink_thresholds` / `worker.blink_thresholds`: der EAR-Verlauf der
  Oberfläche und `step5_perclos.py` zeigen die Schwellen, gegen die tatsächlich
  gezählt wird; `thresholds` und das `_meta.json` bleiben die Kalibrierung
- **neu:** Kameraauswahl (`ui/camera_picker.py`, Knopf **Kamera wählen**) mit
  Vorschaubild je Gerät; die Wahl wird in `config/settings.json` gespeichert
- **behoben:** **Abbrechen** während der Suche gab **Start** frei, obwohl der
  Suchthread noch ein Gerät hielt. Der Dialog verschwindet jetzt sofort, meldet
  sich aber erst nach Ende des Threads ab, und **Start** bleibt bis dahin
  gesperrt. Ein Treiber, der wirft, lässt den Dialog nicht mehr endlos warten
- **behoben:** eine nicht speicherbare Kameraauswahl (Programmordner ohne
  Schreibrecht) erzeugte einen Traceback statt einer Meldung. Die Wahl gilt
  jetzt für die laufende Sitzung, und die Statuszeile sagt, dass sie nicht
  gespeichert wurde (`camera.picker_not_saved`)
- **neu:** Windows-Paket über PyInstaller (`packaging/blinkdetect.spec`,
  `--onedir`). `config.REPO_ROOT` (beschreibbar, neben der .exe) und
  `config.RESOURCE_ROOT` (nur lesend, Modell im Paket) sind getrennt
- **entfernt:** `docs/` ist nicht mehr Teil des Repositorys.
  `testprotokoll.csv` wird jetzt standardmäßig nach `data/` geschrieben und ist
  aus den Aufnahmen und den versionierten `*.truth.json` jederzeit
  reproduzierbar; README und Codekommentare verweisen nicht mehr auf `docs/`
- Testmatrix (8 von 12 Bedingungen, `tools/run_matrix.py`): mittlerer F1
  **0,748 → 0,844**; ohne `slow_blink` (F1 0,111, beabsichtigt) **0,949**
- Tests: 2148 → **2202**; Regressionsdurchlauf **9 von 9**

## Aufgabe 8 — 2026-08-21 — Test und Auswertung

Das Protokoll wird nachrechenbar. Greedy-Zuordnung mit ±300 ms, Kennzahlen und
Ergebnistabelle in `src/blinkdetect/evaluation.py`; Annotation, Einzel- und
Sammelauswertung in `tools/`.

- Referenzclip: **F1 0,988**, Präzision 1,000, Trefferquote 0,976, **null
  Fehlalarme** in 35,5 s; Zeitversatz +50 ms ± 25 ms
- Zuordnung ist eins zu eins, damit doppeltes Auslösen nicht als zwei Treffer
  belohnt wird; Referenzzeiten in Medienzeit; Kalibrierfenster ausgeschnitten
- der eine verpasste Blinzler ist die dokumentierte 30-FPS-Grenze, keine
  falsche Schwelle
- Verbesserungsvorschlag ist gemessen, nicht argumentiert: `eyeBlinkLeft/Right`
  trennt alle 56 annotierten Blinzler mit einem Abstand von +0,230 ohne
  Überlappung
- Tests: 1386 → 1625

## Aufgabe 7 — 2026-08-21 — CSV-Export

Drei Dateien je Sitzung: 23 Messspalten, eine Zeile je Blinzler, ein
`_meta.json`. Die Trennung ist Excels Werk — eine Metadatenzeile in der CSV
zerstört die Spaltenerkennung, auf die diese Aufgabe geprüft wird.

- als Bytes festgehalten: `EF BB BF` am Dateianfang, `;` als Trenner, `,` im
  Dezimalzeichen, `\r\n` als Zeilenende
- die Aufzeichnung läuft im Aufnahme-Thread, nicht in der Oberfläche
- fehlende Messwerte sind leere Zellen, niemals `0`
- ein Bild mit Blinzelereignis wird unabhängig von `sample_every_n` geschrieben
- Referenzclip: 1351 Zeilen, 41 Blinzelereignisse, PERCLOS 16,4 %
- Tests: 1006 → 1386

## Aufgabe 6 — 2026-08-21 — Benutzeroberfläche

Tkinter-Fenster mit Livebild, allen Messwerten, EAR-Verlauf und sieben
Bedienelementen. Die Kamera wird im Arbeitsthread geöffnet, damit die 3,5 s
von MSMF hinter einem Status stattfinden statt in einem eingefrorenen Fenster.

- Warteschlange der Tiefe 1: bei Rückstand gehen Bilder verloren statt
  Verzögerung aufzubauen
- Steuerbefehle werden als Anfragen unter einer Sperre hinterlegt; die Pipeline
  bleibt einthreadig durch Konstruktion
- die gesamte Anzeigelogik ist eine reine Funktion über `Metrics`
  (`ui/presenter.py`) und ohne Fenster testbar
- Fenster und `step5_perclos.py` liefern auf demselben Clip dieselben Zahlen
- Tests: 840 → 1006

## Aufgabe 5 — 2026-08-21 — PERCLOS und Pipeline

Zeitgewichteter PERCLOS-Wert über ein gleitendes Fenster, eigene P80-Definition
statt der Blinzelschwelle, und `pipeline.py` als einzige Stelle, die alle
Stufen zusammenführt.

- ungültige Bilder verlassen den Nenner; unter 50 % Gültigkeit erscheint „—“
  plus Warnung statt einer Zahl
- Zeitgewichtung mit Kontrollgruppe: dieselbe Minute ungleichmäßig abgetastet
  ergibt 20,17 % gewichtet gegen 2,46 % bildgezählt
- der Blinzelautomat wird nur mit gültigen Bildern gefüttert
- Referenzclip: PERCLOS 16,4 % bei 100 % Gültigkeit
- Tests: 696 → 840

## Aufgabe 4 — 2026-08-21 — Blinzelerkennung

Zustandsautomat mit vier Zuständen statt einer Bedingung. Drei Eigenschaften
sind dadurch strukturell und nicht erkauft.

- eine lange Schließung ist eine zusammenhängende `CLOSED`-Episode und wird
  genau einmal gemeldet
- zwischen den beiden Schwellen ist kein Übergang definiert; zusammengelegt
  erzeugen 2 s eines halboffenen Auges 10 Blinzler statt 0
- der Automat liest nie selbst die Uhr; jede Grenze ist eine Dauer gegen einen
  übergebenen Zeitstempel
- Referenzclip: 41 Blinzler nach Kalibrierung, Ø 163 ms, keine lange Schließung
- Tests: 599 → 696

## Aufgabe 3 — 2026-08-21 — Augenöffnungswert

EAR je Auge, Median-3 im Entscheidungspfad, Kopfhaltung über `solvePnP` und
eine Kalibrierung, die die Schwellen aus der Person ableitet.

- das Sechs-Punkte-Kopfmodell des Plans hatte vertauschte x-Vorzeichen; der
  Spiegelfit passt bei gleichem Reprojektionsfehler und liefert einen
  umgedrehten Kopf — korrigiert und durch einen Test festgehalten
- `solvePnP` wird frontal vorbelegt, weil das Modell nahezu eben ist und
  ungeseedet in bis zu 55 % der verrauschten Bilder kippte
- globale Perzentile finden den geschlossenen Modus nicht; die Stichprobe wird
  erst in ihre zwei Moden getrennt (Otsu unterhalb des Medians)
- Referenzclip: offen 0,299 / geschlossen 0,080; Otsu-Schwelle liegt im
  Hysteresefenster
- Tests: 383 → 599

## Aufgabe 2 — 2026-08-21 — Gesichts- und Landmarkenerkennung

MediaPipe liegt hinter `FaceResult`; ein Test hält fest, dass kein anderes
Kernmodul es importiert.

- die Iris-Blöcke wurden **gemessen** statt aus einem Tutorial übernommen:
  `468–472` ist das anatomisch **rechte** Auge, in 100 % von 1351 Bildern
- `overlay.render_frame()` ist die einzige Stelle im Projekt, die spiegelt —
  Bild und Koordinaten zusammen, damit die Augenbeschriftungen nicht tauschen
- Referenzclip: Erkennungsrate 100 %, Inferenz median 9,9 ms
- Tests: 289 → 383

## Aufgabe 1 — 2026-08-21 — Kamera und Bildrate

Bildquellen fertig. `CameraSource` beweist ein Backend mit einem echten
Probebild, bevor es akzeptiert wird — das trennt „öffnet“ von „funktioniert“.

- `VideoFileSource` teilt die gesamte Schnittstelle einschließlich der
  Zeitstempel, wodurch jede spätere Stufe ohne Webcam prüfbar ist
- `config.Settings` enthält bereits alle Schwellen der Aufgaben 2–8
- Beschriftungen werden mit Pillow gezeichnet, weil Hershey-Schriften keine
  Umlaute haben
- Tests: 171 → 289

## Grundlage — 2026-08-21 — Umgebung

- MediaPipe 0.10.35 hat `mp.solutions` entfernt; die Tasks-API ist der einzige
  Weg, das Modell wird reproduzierbar geladen
- Kamera vermessen: MSMF 29,7 FPS gegen DSHOW 19,9 FPS, MJPG-Anforderungen
  werden ignoriert, die Treiber-FPS ist unbrauchbar
- zweisprachige Schicht (`i18n` + `LocalizedError` + UTF-8-Konsole)
- Tests: **171**

---

# Changelog

*[Deutsche Fassung oben](#änderungsverlauf) · English version (informative)*

One section per work package. The work followed `plans/`; each plan was
executed and completed in its own session. The detailed reasoning behind every
decision is in the progress log in [`plans/README.md`](plans/README.md), the
substance in the docstrings of the modules concerned.

The Aufgaben were built on **2026-08-21**; the addenda from v1.1 on are dated
individually. The test count is the number `pytest` reported at the end of
that package.

## v1.0 — 2026-08-21 — Delivery

A full regression sweep over all nine demo scripts, cross-cutting architecture
and language checks written as tests, a fresh install verified from an empty
directory, and the complete bilingual documentation set.

- **new:** `scripts/run_all_steps.py` — runs every demo script against a
  recording and checks its output against the message catalogue
- **new:** `python -m blinkdetect` as an entry point; `scripts/step6_gui.py`
  calls it instead of repeating the wiring
- **new:** `tests/test_integration.py` — the architecture, language, threshold
  and shutdown rules as tests rather than as a checklist
- **new:** `README.md` (rewritten), `docs/README.md`,
  `docs/09_architektur.md`, this file
- **new:** `BlinkApp.measuring` and `BlinkApp.last_metrics` — read-only, so the
  regression sweep can drive the window without reaching into it
- **fixed:** a corrupted `config/settings.json` produced a traceback from
  `python -m blinkdetect` and `scripts/step6_gui.py` instead of the translated
  line every other script prints — `Settings.load()` sat in front of the error
  handler rather than inside it
- **fixed:** two gaps in the regression sweep itself — an expectation with no
  usable literal piece counted silently as met, and `check.ready` ("BEREIT") is
  contained in `check.not_ready` ("NICHT BEREIT"), so the output check proved
  nothing for step 0. An expectation with no piece now counts as **un**met,
  `Step.forbid` names output that must *not* appear, and a test checks at
  authoring time that every expectation can match at all
- Tests: 1625 → **2099**

## v1.1 — 2026-08-22 — Second protocol row, and Excel measured

An addendum to the delivery. No change to the core logic — both items are
measurements that had previously been recorded as "needs a person".

- **new:** `recordings/dim.truth.json` — `dim.mp4` had been sitting unannotated
  on disk since 21 Aug and is now evaluated: **F1 0.954**, precision 0.969,
  recall 0.939, TP 31 / FP 1 / FN 2, PERCLOS 19.8 %, face detection 100 %. The
  protocol now has **two of twelve** rows
- **finding:** the `dim` recording is **not dark**. Mean frame brightness 145.9
  against 143.9 in the normal recording, constant to two grey levels over 50 s;
  what the weaker room light produced is **20 % less sharpness** (Laplacian
  variance 508 against 635). That confirms the prediction in section 5.3: the
  automatic mode lengthens the exposure time instead of raising the gain
- **finding:** this row's single false alarm is diagnosed. The open EAR falls by
  **0.058 (−18 %)** after the calibration window, leaving `t_open` only 2.5
  standard deviations below the open eye instead of six, and a squint is enough.
  That produced the new improvement **5.6 "Track the calibration baseline"**
- **new:** `docs/07` §Measured in real Excel — Excel 16.0 was driven through COM
  automation with the generated files and the grid read back. On this en-US
  system `--dialect standard --lang en` gives 23 columns, a correct header and
  real numbers; `excel_de` collapses into one column there, and `standard` with
  `--lang de` loses the umlauts to the ANSI code page
- Tests unchanged: **2099**

## v1.2 — 2026-08-22 — A false alarm in the sweep, and the docs caught up

Out of a full pass over code, tests and documentation. One real defect, two
places that had fallen behind — and one finding that deliberately produced
**no** change.

- **fixed:** `scripts/run_all_steps.py` reported `step6_gui` as failed although
  the window ran correctly. `GUI_SECONDS` stood at 60 s, set on the assumption
  that a 45.5 s recording is processed in roughly real time. It is not:
  inference is in the loop, and how long it takes depends on what else the
  machine is doing. Two runs over the same clip, same code: **31 s** on an idle
  machine, **83 s** on a busy one. The honest figure is therefore a *band*, and
  60 s sat inside it — which is why the step passed for as long as it did and
  then failed without anything changing. On the slow run the window was not
  broken: given the time it reported the documented 41 blinks and 16.4 % and
  shut its thread down cleanly. The console steps span the same band (64–109 s)
  and were never affected, because they run under the 600 s subprocess timeout.
  The ceiling is now **240 s**, and the docstring carries both measurements so
  it cannot fall back to a guess
- **fixed:** `scripts/step4_blinks.py` kept its own copy of `frame_clock()` —
  exactly what the docstring in `camera.py` argues against. Behaviour was
  identical, but a later change to the clock choice would have reached eight
  entry points and missed the ninth. The copy is gone; its one unique
  statement — why the frame index rather than `CAP_PROP_POS_MSEC` — now lives
  in `camera.frame_clock()`
- **fixed:** `docs/06` still described the **CSV export** as "present and
  disabled, Aufgabe 7 enables it" and listed it under *Known limits*. Aufgabe 7
  enabled it long ago. The table now names eight controls instead of seven (the
  **CSV format** combo box was missing entirely), describes what the button
  actually does, and the window plan shows the format selector and "Recording –
  n rows". German and English, plus the cross-references in `docs/README.md`
- **fixed:** four lines of the two ASCII window plans were one character wider
  than their frame
- **new:** `docs/06` §To check on the live image lists the two still-open
  points 9 and 10 — the **calibrated** live run and the CSV export in a real
  Excel. The eight checked points stand unchanged beside them
- **not changed:** `requirements.txt`. `matplotlib`, `sounddevice` and
  `opencv-contrib-python` are imported by no file and therefore looked
  redundant. They are not: `mediapipe` 0.10.35 declares all three as runtime
  dependencies. Removing them would have made `pip` pull them back in as
  dependencies of `mediapipe` — only **unpinned**, which defeats the entire
  purpose of the frozen file. All 28 entries are reachable from the five roots,
  none is spare
- Tests unchanged: **2099**; regression sweep back to **9 of 9**

## v1.3 — 2026-08-22 — Six conditions measured

Six of the ten previously unannotated rows of the test matrix are now
measured, plus a seventh deliberately evaluated with no blink row. No change
to the core logic — every new number comes from a real recording, annotated
frame-accurately and run through the tool built for Aufgabe 8.

- **new:** `recordings/{sidelight,glasses_on,glasses_off,slow_blink,
  occlusion,headmove}.truth.json` — six new reference annotations, every
  single span confirmed on enlarged eye-region contact sheets (not just found
  by a threshold). `docs/testprotokoll.csv` grows from two to eight rows, F1
  between 0.111 and 1.000, mean 0.748
- **finding:** `glasses_on` and `sidelight` fail for the same reason —
  calibration finds real but shallow blink modes
  (`ear_closed / ear_open` 0.62-0.65) and rejects them via
  `MAX_CLOSED_OPEN_RATIO = 0.5`, even though the "nobody blinked" range
  originally measured for that ratio sits at 0.79-0.84. Both sessions fall
  back to the literature values; for `glasses_on` those do not fit the person
  and recall collapses to 0.083. That produced the new improvement **5.7** in
  `docs/08`
- **finding:** `distance_150` (~150 cm) deliberately gets **no** row in the
  table. Face detection itself collapses to 10.9 % (face box 57 px against
  171 px at 70 cm) — a forced blink reference there would have measured the
  annotator's own guessing confidence, not detection. The detection rate
  alone fully answers the open question about 150 cm from `docs/08` §6.1
- **finding:** in `occlusion` two genuine hand-covering events (2-4 s each)
  overlap none of the 22 confirmed blinks, and the covering itself triggers
  nothing — F1 1.000. In `headmove` the same gesture hides only one eye; a
  genuine blink of the visible eye is still correctly counted
- **finding:** `slow_blink` confirms the blink/long-closure boundary at 500 ms
  exactly — all 20 deliberately held closures last 538-1145 ms and are
  correctly scored as long closures, not blinks (F1 0.111, entirely by
  design)
- **correction made during annotation:** two automatically found candidates
  in `headmove` looked like a hand gesture and were first dropped; a
  full-frame check showed the visible, uncovered eye clearly shut — both were
  added back (F1 0.895 → 0.950). Two candidates in `glasses_off` fell below
  the automatic search threshold but showed a real, if shallow, eyelid drop
  at 6x magnification — added afterwards too (F1 0.950 → 1.000)
- Tests unchanged: **2099**

## v2.0 — 2026-10-02 — Robustness, System Evaluation and Hand-over

- **Client-package follow-up:** bilingual `START.txt` explains full eye/mouth calibration, index warm-up, manual thresholds and the short sample's limits; README explains ZIP delivery without Python or private session files. No blanket antivirus exclusions recommended.

- **Measurements:** 25 present conditions, 17 new v2 truth files after headless contact-sheet review; schedule timestamps used only for navigation. Raw/gamma review cannot resolve `dark` event boundaries: empty lists mean unknown here, scores stay blank. `person2_normal`/`person3_normal` missing because no other persons were available; `two_people` not recorded. `closures` recorded for 70 rather than 60 s to fit calibration/gaps. Old v1 event marks unchanged, finding notes added.
- **Aufgabe 10/13:** robustness CSV includes face/bridging, EAR separation/spread, all four event types/false alarms, MAR/EAR/pose, level times and manual findings; `step10_robustness.py` and extended matrix. A–E event table, latency/throughput, CSV and chart with versioned copy. No threshold tuning. Full-directory demos 8/10/13 use a 2400 s verification ceiling rather than 600 s for the now 25 clips; detector timing unchanged.
- **Question 1:** not available, 1 person only (P1); not a multi-person study. 24 scorable clips, micro-F1 fixed **0.801**, personal **0.813**, difference **+0.011**. Glasses on **0.154→0.979**, E **0.927→0.789**; benefit depends on condition.
- **Question 2:** actual post-20-s speech/laughter max MAR **0.305/0.319**, thresholds **0.320 fallback / 0.488 personal**, each **0 FP** there. Whole span each **1 FP yawn** at 18–20 s from delayed calibration opening; whole-span max MAR **0.806/0.839** includes those tails. Timing/phase validation proposed, no higher default.
- **Question 3:** E **1 TP/1 FN/0 FP** against two truth drops; reading controls `gaze_down`/`talking` each **0 FP**. First gesture only **1.45 s**; strong movement **1 FP**. Weight **10** remains provisional; acted P1 gestures do not validate tiredness.
- **Question 4:** A not green only, B not at most yellow: false RED. C/E RED via closure warning below numerical index 61; D yellow/red, but RED accompanies false closures. Whole-clip times:

| Seq | Max Index | Green s | Yellow s | Red s | Unknown s |
|---|---|---|---|---|---|
| A | 42.454 | 25.724 | 13.397 | 2.806 | 37.216 |
| B | 59.264 | 0.000 | 40.635 | 1.748 | 38.282 |
| C | 47.772 | 6.651 | 41.317 | 3.292 | 39.436 |
| D | 40.261 | 6.685 | 62.387 | 2.822 | 38.937 |
| E | 60.455 | 0.000 | 92.110 | 14.551 | 34.478 |

- **Defect fixed:** restoring one manual eye threshold to Auto could invert hysteresis (0.400/0.210); an identical 200 ms closure at 30 FPS counts **1 blink** with valid pair 0.400/0.500, but **0** after unsafe reset to 0.400/0.210. `ThresholdSet.without_override` refuses inversion; recalibration releases both manual halves atomically. Regression tests cover both directions, unchanged pipeline state and recalibration. Explicit exception to documentation-only scope.
- **Hand-over:** both README languages cover all 71 Settings fields (AST test), dependency pins/reasons, 14 demos, module/data-flow map, limits and ranked measured proposals. User consented to the 6.746 s / 1,046,254-byte sample clip; 200 rows/43 columns, seven blinks, event CSV/sidecar. No other face videos versioned.
- **Verified:** full pytest **3502 passed**; actual fresh install with independent venv/model download **3490 passed, 12 recording-dependent skips**. Windows package rebuilt, four new core modules checked in archive, actual headless `--source` startup/exit 0. Manual review since `5cd492c` replaces unavailable slash command; calibration/pose/reference findings deferred with reasons. Complete demo sweep and all three measurement commands documented in plan log.

## v1.7 — 2026-10-01 — Fatigue index and event evaluation

- Rule-based 0–100 index over six features with the PLAN-11 anchors,
  time-weighted coverage, 30 s warm-up, available-weight renormalisation,
  four-point level hysteresis and immediate red override for a current closure warning.
- Traffic light with text, index, six contribution bars and modal **Weights…**:
  integer weights 0–100, preview, defaults and persisted save; the worker
  applies changes between frames and retains the windows.
- `Metrics.fatigue`, nine appended CSV columns (43 total), level changes and
  maximum in metadata. Detectors unchanged. Reference maximum 40.88,
  `slow_blink` 66.67; the deliberate reference rate of about 69/min stays high.
- V2 interval truth and sequence, unchanged v1 compatibility, greedy largest
  overlap 1:1 matching, emission/warning latency, processing FPS separate from
  recording FPS, bilingual CSV/Markdown tables and a Pillow PNG chart.
  Blink point truth has no end, so the corresponding end latency stays blank.
- L/Y/H toggle intervals; open intervals at EOF/save are errors. Both
  `step12_fatigue.py` and `step13_evaluation.py` have sweep output checks.
  Missing A–E sequences are explicit; new recordings belong to PLAN-12.
- The index is unvalidated, not an MDR medical device; fitted weights need
  labelled drowsy data this project does not have.
- Tests: 2975 → **3385**, all passing, without a live camera.

## v1.6 — 2026-10-01 — Guided calibration, threshold panel, long closures, head posture

Aufgaben 9 and 11 of the second task package (PLAN-10).

- **new: guided calibration** — eyes (10 s, unchanged), mouth closed (3 s),
  mouth wide open (3 s), each preceded by a 1 s gap whose frames are
  discarded. From it: the eye thresholds as before, the **yawn threshold**
  (`MAR_closed + 0.6·(MAR_open − MAR_closed)`) and the **neutral head pose**
  (median over the eye phase). Each part falls back on its own; the mouth, for
  an opening under 0.15, to the fixed 0.32 — **on all nine recordings**, which
  predate the mouth phases, and the program says so. The window starts the
  calibration by itself on every **Start** (`ui.calibrate_on_start`)
- **eye path unchanged, shown:** the reference clip still gives open
  **0.2996** / closed **0.0801**, 41 blinks, PERCLOS 16.4 % in `step5`;
  counting starts at the end of the eye phase, and during the mouth phases
  only the yawn detector rests
- **new: `thresholds.py` and the Thresholds panel** — six thresholds with an
  automatic value, a manual box, **↺ auto** and an `auto`/`manual`/`literature`
  tag. A manual value freezes the tracking, an inverted hysteresis is refused
  with a message, a new calibration replaces only the automatic values.
  Overrides go to `_meta.json`, never to `settings.json`
- **new: long closures** — closure in progress, **warning from 1000 ms while
  the eyes are still shut**, in the status line directly below "no face"; the
  event records whether the warning was reached. `slow_blink`: 16 long
  closures, one warned
- **new: `head_posture.py`** — five classes relative to the neutral pose with
  3° hysteresis, anatomical left/right; **signs measured on `headmove.mp4`**
  and pinned by a test (yaw > 0 = the person's left, pitch > 0 = up).
  **Head drop**: > 15° below neutral for ≥ 2 s, counted once at its end, not
  gated on the head-pose limit
- **event file** (`_blinks.csv`, name kept) now also holds yawns and head
  drops, plus the ISO start, "warning reached" and the peak value; the
  measurement file has **34 instead of 28 columns**, every new one appended
- **new: `compare_thresholds()` and `step9_calibration.py --compare`** — fixed
  against personal thresholds over the same span; `glasses_on` F1 0.154 →
  0.979, `sidelight` 0.828 → 0.756, equal or better elsewhere. **One person**
  on every recording — table and README say so
- **new:** `step9_calibration.py`, `step11_features.py`, both in the
  regression sweep with output checks
- **finding for PLAN-12:** on `headmove.mp4` three long closures (1.9–4.5 s)
  with a warning arise during the head turns — real closures or
  foreshortening from the turn is open
- minimum window height 600 → **680 px** (measured: 675 px with the new rows
  and the threshold panel)
- Tests: 2387 → **2975**

## v1.5 — 2026-09-30 — Yawn detection, video in the window, camera names

Six features taken over from an earlier prototype (as of 31 Aug) — not copied
but rebuilt to this project's rules: milliseconds instead of frame counts, a
core module without Tkinter, every string bilingual, every claim tested.

- **new:** `yawn.py` — the mouth aspect ratio from three inner-lip distances
  and a state machine that counts an opening of `MAR ≥ 0.32` lasting
  **1.2 s** once, when the mouth closes; dips shorter than **250 ms** do not
  split a yawn. Deliberately **not** tied to the head pose (the head tips back
  while yawning); dropouts over 300 ms drop the opening in progress.
  `Metrics` carries `mar`, `mouth_state`, `yawn_count`,
  `last_yawn_duration_ms`, `yawn_event`; the window shows four new values, the
  image draws the mouth in magenta, the `_meta.json` records the yawn count
- **finding:** on all nine recordings the closed-mouth MAR sits at
  0.003–0.02 and never exceeds 0.196 — the full pipeline counts
  **0 yawns** there. No real yawn has been recorded yet; the thresholds are
  marked as unmeasured and the test plan is in the README
- **new:** **Open video file** in the window — the same route as `--source`,
  so in media time; **Select camera** switches back
- **new:** device names in the camera dialog through `pygrabber`
  (DirectShow), plus **Rescan**. Without a saved choice the program starts
  with the camera whose name contains "front"; the Windows Hello infrared
  camera is never chosen. The first choice in the dialog sets
  `camera.prefer_front` to `false`
- **new:** CSV column **Source** (file name or `camera:<index>`) and the four
  mouth columns — **28 instead of 23 columns**, all new ones **appended**, so
  every existing column position is unchanged
- **new:** `Esc` and `Q` close the window, `Esc` in the camera dialog only the
  dialog
- **two-row toolbar:** with the video button a single row needed **1223 px**
  against the 1120 px window, and the part cut off was the CSV export —
  measured before anybody had to see it. Language, CSV format and export now
  sit on a second row (each row ≤ 793 px, which also fits the 880 px minimum
  width); the minimum height rises from 560 to **600 px** because the window
  now asks for 587 px. A test pins both, in both languages
- **fixed:** the model is handed over as a byte buffer (`model_asset_buffer`).
  **Measured:** with `model_asset_path`, loading from a folder named
  `Jürgen_مستخدم` failed — exactly what a Windows user name with an umlaut or
  Arabic characters puts in front of every installed copy
- **package checked:** `packaging/diag.spec` now builds a check exe for three
  things that can only break when frozen; built and run: model from the bundle
  **OK**, model from a non-ASCII path **OK**, camera names through
  `pygrabber`/`comtypes` **OK**
- **new runtime dependency:** `pygrabber==0.2` (pulls in `comtypes==1.4.17`),
  Windows only; without it the cameras are numbered
- Tests: 2202 → **2387**; regression sweep **9 of 9**

## v1.4 — 2026-09-30 — Calibration for shallow blinks, a tracked baseline, camera selection, Windows package

Two of the improvements measured in v1.1/v1.3 are implemented, each
re-measured against the same test matrix. Plus the camera picker and the
Windows package, both unversioned until now, and two defects a review of the
picker found.

- **new (improvement 5.7):** `MAX_CLOSED_OPEN_RATIO` 0.5 → **0.72**. The limit
  had been placed on simulated calibrations; real recordings show blink modes
  up to 0.645 (`glasses_on` 0.616, `sidelight` 0.645), while blink-free samples
  from real recordings start at **0.857**. Result: `glasses_on`
  **F1 0.154 → 0.979**, `sidelight` recall 0.706 → 1.000
- **finding, open:** `sidelight` gains **11 extra detections** in the process
  (precision 1.000 → 0.607, F1 0.828 → 0.756). All eleven coincide with a model
  blink coefficient of 0.37–0.66 (genuine blinks 0.54–0.68) and are shallow
  (EAR depth 0.075–0.142). This recording's annotation was proposed by a
  threshold search and then confirmed — it could not propose shallow blinks
  below the search threshold, as happened twice in `glasses_off` already. The
  eleven moments are **candidates for re-annotation**, not confirmed errors;
  the reference was deliberately **not** edited, so as not to flatter the
  change being measured
- **new (improvement 5.6):** `calibration.BaselineTracker` — the blink
  thresholds follow the open eye (85th percentile of the last 30 s in state
  `OPEN`), `ear_closed` stays fixed, both calibration guards still apply.
  **PERCLOS stays anchored to the calibration**, and the literature fallback is
  never tracked. Switchable via `signal.track_baseline`. Result: `dim`
  **F1 0.954 → 0.970**; the predicted removal of the false alarm at 21.8 s does
  **not** happen — a 30 s window is not yet filled there. 20 s removed it
  (P 1.000) but cost a hit; at equal F1 the more conservative window stayed
- `pipeline.blink_thresholds` / `worker.blink_thresholds`: the window's EAR
  trace and `step5_perclos.py` show the thresholds actually counted against;
  `thresholds` and the `_meta.json` remain the calibration
- **new:** camera selection (`ui/camera_picker.py`, button **Select camera**)
  with a preview per device; the choice is saved to `config/settings.json`
- **fixed:** **Cancel** during the scan re-enabled **Start** although the scan
  thread still held a device. The dialog now disappears at once but only
  reports closed after the thread has ended, and **Start** stays locked until
  then. A driver that throws no longer leaves the dialog waiting forever
- **fixed:** a camera choice that could not be saved (program folder without
  write access) produced a traceback instead of a message. The choice now
  applies to the running session and the status line says it was not saved
  (`camera.picker_not_saved`)
- **new:** Windows package via PyInstaller (`packaging/blinkdetect.spec`,
  `--onedir`). `config.REPO_ROOT` (writable, next to the .exe) and
  `config.RESOURCE_ROOT` (read-only, the model inside the bundle) are separate
- **removed:** `docs/` is no longer part of the repository.
  `testprotokoll.csv` is now written to `data/` by default and can be
  reproduced at any time from the recordings and the versioned `*.truth.json`;
  README and code comments no longer point at `docs/`
- Test matrix (8 of 12 conditions, `tools/run_matrix.py`): mean F1
  **0.748 → 0.844**; without `slow_blink` (F1 0.111, by design) **0.949**
- Tests: 2148 → **2202**; regression sweep **9 of 9**

## Aufgabe 8 — 2026-08-21 — Testing and evaluation

The protocol stops being an opinion. A greedy ±300 ms matcher, the metrics
derived from it and the results table live in `src/blinkdetect/evaluation.py`;
annotation and single/batch scoring live in `tools/`.

- reference clip: **F1 0.988**, precision 1.000, recall 0.976, **zero false
  alarms** in 35.5 s; timing offset +50 ms ± 25 ms
- matching is one to one, so double firing is not rewarded as two hits; ground
  truth in media time; the calibration window cut out of both lists
- the single missed blink is the documented 30 FPS limit, not a wrong threshold
- the improvement is measured rather than argued: `eyeBlinkLeft/Right`
  separates all 56 annotated blinks with a gap of +0.230 and no overlap
- Tests: 1386 → 1625

## Aufgabe 7 — 2026-08-21 — CSV export

Three files per session: 23 measurement columns, one row per blink, one
`_meta.json`. The split is Excel's doing — a metadata row inside the CSV breaks
the column detection this Aufgabe is graded on.

- pinned as bytes: `EF BB BF` at offset 0, `;` between fields, `,` inside
  numbers, `\r\n` as the line ending
- the recording runs on the capture thread, not in the interface
- missing measurements are empty cells, never `0`
- a frame carrying a blink event is written regardless of `sample_every_n`
- reference clip: 1351 rows, 41 blink events, PERCLOS 16.4 %
- Tests: 1006 → 1386

## Aufgabe 6 — 2026-08-21 — User interface

A Tkinter window with the live image, every measured value, the EAR trace and
seven controls. The camera is opened inside the worker so that the 3.5 s MSMF
costs are spent behind a status line rather than in a frozen window.

- depth-1 queue: falling behind loses frames instead of accumulating latency
- controls are recorded as requests under a lock; the pipeline stays
  single-threaded by construction
- all display logic is a pure function over `Metrics` (`ui/presenter.py`) and
  testable without a window
- the window and `step5_perclos.py` produce the same numbers on the same clip
- Tests: 840 → 1006

## Aufgabe 5 — 2026-08-21 — PERCLOS and pipeline

A time-weighted PERCLOS value over a sliding window, with its own P80
definition rather than the blink threshold, and `pipeline.py` as the single
place where every stage comes together.

- invalid frames leave the denominator; below 50 % validity an em dash plus a
  warning appears instead of a number
- time weighting with a control group: the same minute sampled unevenly reads
  20.17 % weighted against 2.46 % frame-counted
- the blink machine is fed on valid frames only
- reference clip: PERCLOS 16.4 % at 100 % validity
- Tests: 696 → 840

## Aufgabe 4 — 2026-08-21 — Blink detection

A four-state machine instead of a condition. Three properties become structural
rather than bought.

- a long closure is one uninterrupted `CLOSED` episode and is reported exactly
  once
- no transition is defined between the two thresholds; collapsed onto one,
  2 s of a half-open eye produces 10 blinks instead of 0
- the machine never reads a clock itself; every gate is a duration against a
  supplied timestamp
- reference clip: 41 blinks after calibration, avg 163 ms, no long closure
- Tests: 599 → 696

## Aufgabe 3 — 2026-08-21 — Eye openness

EAR per eye, median-3 in the decision path, head pose through `solvePnP`, and a
calibration that derives the thresholds from the person.

- the plan's six-point head model had its x signs swapped; the mirror solution
  fits at the same reprojection error and returns an upside-down head —
  corrected and pinned by a test
- `solvePnP` is seeded at a frontal pose, because the model is near-planar and
  unseeded fits flipped in up to 55 % of noisy frames
- global percentiles cannot find the closed mode; the sample is split into its
  two modes first (Otsu, restricted to below the median)
- reference clip: open 0.299 / closed 0.080; Otsu's threshold lands inside the
  hysteresis band
- Tests: 383 → 599

## Aufgabe 2 — 2026-08-21 — Face and landmark detection

MediaPipe now sits behind `FaceResult`; a test keeps any other core module from
importing it.

- the iris blocks were **measured** rather than copied from a tutorial:
  `468–472` is the anatomically **right** eye, in 100 % of 1351 frames
- `overlay.render_frame()` is the only place in the project that mirrors
  anything — image and coordinates together, so the eye labels cannot swap
- reference clip: detection rate 100 %, inference median 9.9 ms
- Tests: 289 → 383

## Aufgabe 1 — 2026-08-21 — Camera and frame rate

Frame sources done. `CameraSource` proves a backend with a real probe frame
before accepting it, which is what separates "opens" from "works".

- `VideoFileSource` shares the whole interface including timestamps, which is
  what makes every later stage verifiable without a webcam
- `config.Settings` already carries every threshold of Aufgaben 2–8
- labels are drawn with Pillow because Hershey fonts have no umlauts
- Tests: 171 → 289

## Baseline — 2026-08-21 — Environment

- MediaPipe 0.10.35 removed `mp.solutions`; the Tasks API is the only path, and
  the model is fetched reproducibly
- camera characterised: MSMF 29.7 FPS against DSHOW 19.9 FPS, MJPG requests
  ignored, the driver's FPS unusable
- the bilingual layer (`i18n` + `LocalizedError` + UTF-8 console)
- Tests: **171**
