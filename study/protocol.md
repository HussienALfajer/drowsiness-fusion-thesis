# Studienprotokoll: Kamerabasierter Müdigkeitsindex und subjektive Schläfrigkeit

**Stand:** Entwurf, Version 1. **Es wurden noch keine Daten erhoben.**

> Dieser Entwurf ersetzt keine Prüfung. Vor der ersten Sitzung klärt die
> verantwortliche Person mit der Betreuung und der zuständigen Stelle der
> Hochschule, ob ein Ethikvotum und eine Abstimmung mit dem Datenschutz nötig
> sind. Angaben in eckigen Klammern sind vorher auszufüllen.

## 1 Zweck

Die vorhandenen 25 Aufnahmen zeigen eine Person, die Müdigkeit überwiegend
**spielt**. Die Studie erhebt erstmals Aufnahmen mit einer Selbstauskunft zur
Schläfrigkeit. Sie soll zeigen,

1. ob der Müdigkeitsindex mit der Karolinska-Schläfrigkeitsskala (KSS) steigt,
2. ob sich die Fusionsansätze darin unterscheiden,
3. ob das bei Personen gilt, deren Daten nicht zur Anpassung dienten.

Die Studie ist explorativ. Mit wenigen Personen lässt sich ein starker
Zusammenhang erkennen, aber kein Verfahren als allgemein überlegen belegen.

## 2 Teilnahme

| Punkt | Festlegung |
|---|---|
| Umfang | angestrebt 10 bis 12 Personen, mindestens 5; je 3 Sitzungen |
| Einschluss | volljährig, einwilligungsfähig, Sehhilfe erlaubt (wird notiert) |
| Ausschluss | bekannte Schlafstörung, Epilepsie, akute Erkrankung, Medikamente oder Alkohol, die müde machen |
| Freiwilligkeit | Abbruch jederzeit, ohne Grund und ohne Nachteil |
| Aufwandsentschädigung | [Angabe] |

**Kein Schlafentzug.** Niemand wird gebeten, weniger zu schlafen. Die
Schläfrigkeit soll allein durch die Tageszeit schwanken.

**Sicherheit.** Die Aufnahme findet am Schreibtisch statt, nie beim Fahren oder
Bedienen von Maschinen. Wer nach einer Sitzung schläfrig ist (KSS 7 oder höher),
fährt nicht selbst nach Hause. Der Index ist keine Diagnose und wird der Person
nicht als Befund mitgeteilt.

## 3 Ablauf

Drei Sitzungen zu je 20 Minuten an verschiedenen Tagen oder mit mindestens drei
Stunden Abstand:

| Sitzung | Zeit | Erwartung |
|---|---|---|
| 1 | Vormittag, etwa 10 Uhr | eher wach |
| 2 | nach dem Mittagessen, etwa 14 Uhr | mittel |
| 3 | später Abend, etwa 22 Uhr | eher schläfrig |

Die Erwartung ist keine Bezugsgröße. Es zählt nur die KSS-Angabe. Die
Reihenfolge wechselt zwischen den Personen, damit Tageszeit und Gewöhnung nicht
zusammenfallen.

Eine Sitzung:

1. **Aufklärung und Einwilligung** (nur beim ersten Mal, Abschnitt 5).
2. **Aufbau:** Kamera auf Augenhöhe, 50 bis 80 cm Abstand, Licht von vorn, kein
   Fenster im Rücken. Alle Sitzungen am selben Platz mit derselben Kamera.
3. **Notieren:** Kürzel, Sitzung, Uhrzeit, Schlafdauer der letzten Nacht,
   Koffein in den letzten 4 Stunden, Brille.
4. **Start:** `python -m drowsyfusion serve`, Seite „Live“, Kamera wählen,
   Messung starten, Kalibrierung nach Anweisung durchführen.
5. **Aufzeichnen:** Kürzel eingeben, „Studienmodus“ mit 5 Minuten Abstand,
   Einwilligung bestätigen. Index und Merkmale sind im Studienmodus
   ausgeblendet, damit sie die Selbstauskunft nicht beeinflussen.
6. **Aufgabe:** 20 Minuten einen ruhigen, gleichförmigen Text am Bildschirm
   lesen. Kein Telefon, kein Gespräch.
7. **KSS:** Das Programm fragt zu Beginn und danach alle 5 Minuten. Eine
   Angabe beschreibt die **vorangegangenen** 5 Minuten.
8. **Ende:** Aufzeichnung beenden, Sitzung unter „Aufnahmen“ prüfen.

**Abbruch** bei Unwohlsein, auf Wunsch oder wenn die Person einschläft. Eine
abgebrochene Sitzung bleibt mit Vermerk erhalten, wenn die Person zustimmt.

## 4 Auswertung (vorab festgelegt)

Die Auswertung steht in `experiments/labelled/own.json` und läuft mit
`python -m drowsyfusion run experiments/labelled/own.json`.

- **Einheit** ist der Abschnitt vor einer KSS-Angabe, nicht das Einzelbild.
- **Klassen:** KSS 1 bis 3 wach, 6 bis 7 wenig wach, 8 bis 9 schläfrig.
  KSS 4 und 5 bleiben ohne Klasse und gehen nur in die Rangkorrelation ein.
- **Hauptmaß:** Rangkorrelation (Spearman) zwischen Index und KSS sowie AUC
  wach gegen schläfrig, mit Bootstrap über Personen.
- **Anpassung** überwachter Verfahren nur ohne die ausgewertete Person
  (Leave-one-subject-out). Ergebnisse je Person werden immer mit angegeben.
- **Ausschluss** nur nach Regeln, die vor der Auswertung feststehen: kein
  gültiger Index im Abschnitt oder fehlgeschlagene Kalibrierung. Jeder
  Ausschluss wird berichtet.

**Bekannte Schwächen:** Die KSS ist eine Selbstauskunft. Lesen verändert
Blickrichtung und Lidschlag. Die Abfrage selbst macht wacher. Die Versuchsleitung
kennt die Tageszeit.

## 5 Information und Einwilligung (Vorlage)

**Titel:** Kamerabasierte Schätzung von Müdigkeit
**Verantwortlich:** [Name, Hochschule, Kontakt]
**Betreuung:** [Name, Kontakt]
**Datenschutzbeauftragte Stelle der Hochschule:** [Kontakt]

> Sie nehmen an drei Sitzungen von je etwa 30 Minuten teil. Dabei lesen Sie am
> Bildschirm, während eine Kamera Ihr Gesicht filmt. Alle 5 Minuten geben Sie an,
> wie schläfrig Sie sich fühlen.
>
> **Welche Daten entstehen?** Ein Video Ihres Gesichts ohne Ton, daraus berechnete
> Messwerte (zum Beispiel Augenöffnung), Ihre Angaben zur Schläfrigkeit und die
> Notizen aus dem Vorgespräch.
>
> **Wo liegen die Daten?** Nur auf dem Computer der verantwortlichen Person. Sie
> werden nicht ins Internet übertragen und nicht im Quelltextverzeichnis der
> Arbeit veröffentlicht. Statt Ihres Namens steht ein Kürzel. Die Liste, die
> Kürzel und Namen verbindet, wird getrennt und verschlossen aufbewahrt.
>
> **Was wird veröffentlicht?** Zusammengefasste Zahlen und Kurven unter dem
> Kürzel. Bilder von Ihnen nur, wenn Sie dem unten gesondert zustimmen.
>
> **Wie lange?** Videos bis zum Abschluss des Prüfungsverfahrens, längstens bis
> [Datum]. Danach werden sie gelöscht. Messwerte ohne Bild und ohne Namen bleiben
> so lange erhalten, wie es die Hochschule für den Nachweis verlangt.
>
> **Ihre Rechte.** Die Teilnahme ist freiwillig. Sie können jederzeit abbrechen
> und die Einwilligung ohne Angabe von Gründen widerrufen. Sie haben das Recht auf
> Auskunft, Berichtigung, Löschung und Beschwerde bei einer
> Datenschutzaufsichtsbehörde. Nach Vernichtung der Namensliste lassen sich
> einzelne Messwerte nicht mehr zuordnen und deshalb nicht mehr löschen.
>
> **Risiken.** Sie können müde werden. Fahren Sie in diesem Fall nicht selbst.
> Das Ergebnis ist keine medizinische Aussage.

☐ Ich habe die Information gelesen, konnte Fragen stellen und bin volljährig.
☐ Ich willige in die Teilnahme und die Videoaufnahme meines Gesichts ein.
☐ *Freiwillig:* Einzelbilder dürfen in der Abschlussarbeit gezeigt werden.

Kürzel: ________  Ort, Datum: ________________  Unterschrift: ________________

## 6 Datenschutz in der Praxis

| Regel | Umsetzung |
|---|---|
| Keine Namen | Das Programm nimmt nur ein Kürzel aus höchstens 16 Zeichen an |
| Nur lokal | Der Server ist nur auf diesem Computer erreichbar; Sitzungen liegen in `data/sessions/` |
| Nicht versioniert | `data/` ist von Git ausgeschlossen; vor jedem Hochladen `git status` prüfen |
| Verschlüsselung | Laufwerk verschlüsseln (zum Beispiel BitLocker) |
| Löschen auf Wunsch | Seite „Aufnahmen“, Datensatz „Eigene Sitzungen“, Sitzung löschen (entfernt Video, Messwerte und KSS-Angaben); danach Sicherungskopien löschen und die Auswertung neu ausführen |

## 7 Checkliste vor der ersten Sitzung

- [ ] Freigabe der Betreuung, Ethik und Datenschutz geklärt
- [ ] Platzhalter in Abschnitt 5 ausgefüllt, Vordrucke ausgedruckt
- [ ] Laufwerk verschlüsselt, Platz für Videos vorhanden
- [ ] Probesitzung mit der verantwortlichen Person selbst, vollständig bis zur
      Auswertung
- [ ] Reihenfolge der Tageszeiten je Kürzel festgelegt
