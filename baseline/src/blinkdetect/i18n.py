"""Bilingual message catalogue (German / English).

Design rule: core modules never format user-facing text. They raise a
`LocalizedError` or return a message key; only the presentation layer (GUI,
`scripts/`) turns a key into text through a `Translator`. This keeps the core
free of language decisions and makes both languages testable — see
`tests/test_i18n.py`, which fails if a key is missing in one language or if the
placeholders drift apart between them.

    from blinkdetect.i18n import Translator
    t = Translator("de")
    t("camera.not_found", index=0)
"""
from __future__ import annotations

import re
from typing import Final, Literal

Lang = Literal["de", "en"]
LANGUAGES: Final[tuple[Lang, ...]] = ("de", "en")
DEFAULT_LANGUAGE: Final[Lang] = "de"

_PLACEHOLDER = re.compile(r"\{(\w+)")

# Keys are grouped by domain: <domain>.<message>. Keep both languages in the
# same entry so a translation cannot be forgotten unnoticed.
MESSAGES: Final[dict[str, dict[str, str]]] = {
    # -- application ---------------------------------------------------------
    "app.title": {
        "de": "Prototyp zur kamerabasierten Blinzelerkennung",
        "en": "Camera-based blink detection prototype",
    },
    "app.language": {"de": "Sprache", "en": "Language"},

    # -- configuration -------------------------------------------------------
    "config.invalid": {
        "de": "Konfigurationsdatei ist fehlerhaft: {path} ({error})",
        "en": "Configuration file is invalid: {path} ({error})",
    },

    # -- camera --------------------------------------------------------------
    "camera.not_found": {
        "de": "Keine Kamera an Index {index} gefunden.",
        "en": "No camera found at index {index}.",
    },
    "camera.none_available": {
        "de": "Keine Kamera erkannt. Ist eine Webcam angeschlossen und wird "
              "sie gerade von einem anderen Programm (Teams, Zoom) belegt?",
        "en": "No camera detected. Is a webcam connected, and is another "
              "program (Teams, Zoom) currently using it?",
    },
    "camera.open_failed": {
        "de": "Kamera {index} konnte mit keinem Backend geöffnet werden.",
        "en": "Camera {index} could not be opened with any backend.",
    },
    "camera.no_frame": {
        "de": "Kamera {index} wurde geöffnet, liefert aber kein Bild.",
        "en": "Camera {index} opened but delivers no image.",
    },
    "camera.file_missing": {
        "de": "Videodatei nicht gefunden: {path}",
        "en": "Video file not found: {path}",
    },
    "camera.file_unreadable": {
        "de": "Videodatei konnte nicht gelesen werden: {path}",
        "en": "Video file could not be read: {path}",
    },
    "camera.opening": {
        "de": "Kamera wird geöffnet …",
        "en": "Opening camera …",
    },
    "camera.opened": {
        "de": "Kamera {index} geöffnet über {backend}: {width}x{height}",
        "en": "Camera {index} opened via {backend}: {width}x{height}",
    },
    "camera.fallback": {
        "de": "{primary} nicht verfügbar, weiche auf {fallback} aus.",
        "en": "{primary} unavailable, falling back to {fallback}.",
    },
    "camera.source_ended": {
        "de": "Ende der Videodatei erreicht.",
        "en": "End of video file reached.",
    },
    "camera.list_header": {
        "de": "Verfügbare Kameras:",
        "en": "Available cameras:",
    },
    "camera.list_entry": {
        "de": "Index {index}: {width}x{height} ({backend})",
        "en": "Index {index}: {width}x{height} ({backend})",
    },
    "camera.picker_title": {
        "de": "Kamera auswählen",
        "en": "Select camera",
    },
    "camera.picker_scanning": {
        "de": "Suche Kameras …",
        "en": "Scanning for cameras …",
    },
    "camera.picker_none_found": {
        "de": "Keine Kamera gefunden.",
        "en": "No camera found.",
    },
    "camera.picker_label": {
        "de": "Kamera {index}",
        "en": "Camera {index}",
    },
    "camera.picker_label_named": {
        "de": "Kamera {index} – {name}",
        "en": "Camera {index} – {name}",
    },
    "camera.picker_rescan": {"de": "Neu suchen", "en": "Rescan"},
    "camera.picker_selected": {
        "de": "Kamera {index} ausgewählt und gespeichert.",
        "en": "Camera {index} selected and saved.",
    },
    "camera.picker_not_saved": {
        "de": "Kamera {index} ausgewählt, aber nicht gespeichert: {error}",
        "en": "Camera {index} selected, but not saved: {error}",
    },

    # -- model download ------------------------------------------------------
    "model.present": {
        "de": "Bereits vorhanden: {path} ({size} Bytes)",
        "en": "Already present: {path} ({size} bytes)",
    },
    "model.downloading": {"de": "Lade {url}", "en": "Downloading {url}"},
    "model.saved": {
        "de": "Gespeichert: {path} ({size} Bytes)",
        "en": "Saved: {path} ({size} bytes)",
    },
    "model.download_failed": {
        "de": "FEHLER: Download fehlgeschlagen ({error}). Internetverbindung "
              "prüfen oder Datei manuell nach {path} legen.",
        "en": "ERROR: download failed ({error}). Check the internet connection "
              "or place the file manually at {path}.",
    },
    "model.too_small": {
        "de": "FEHLER: Antwort zu klein ({size} Bytes) – das ist kein Modell.",
        "en": "ERROR: response too small ({size} bytes) – not a model file.",
    },
    "model.missing": {
        "de": "Modelldatei fehlt – bitte scripts/fetch_model.py ausführen.",
        "en": "Model file missing – please run scripts/fetch_model.py.",
    },

    # -- environment check ---------------------------------------------------
    "check.title": {
        "de": "Umgebungsprüfung – Prototyp Blinzelerkennung",
        "en": "Environment check – blink detection prototype",
    },
    "check.section.versions": {"de": "Versionen", "en": "Versions"},
    "check.section.model": {"de": "Modelldatei", "en": "Model file"},
    "check.section.graph": {"de": "MediaPipe-Graph", "en": "MediaPipe graph"},
    "check.section.cameras": {"de": "Kameras", "en": "Cameras"},
    "check.section.live": {
        "de": "Live-Test an Index {index} ({seconds} s) – bitte in die Kamera "
              "schauen",
        "en": "Live test on index {index} ({seconds} s) – please look at the "
              "camera",
    },
    "check.numpy_required": {
        "de": "{version} (erforderlich: <2.0)",
        "en": "{version} (required: <2.0)",
    },
    "check.graph_built": {"de": "Graph gebaut", "en": "Graph built"},
    "check.graph_failed": {
        "de": "Graph konnte nicht ausgeführt werden",
        "en": "Graph could not be executed",
    },
    "check.inference_blank": {
        "de": "Inferenz auf leerem Bild",
        "en": "Inference on blank image",
    },
    "check.faces_expected_zero": {
        "de": "{ms} ms, {faces} Gesichter (erwartet: 0)",
        "en": "{ms} ms, {faces} faces (expected: 0)",
    },
    "check.camera_index": {"de": "Index {index}", "en": "Index {index}"},
    "check.measured_fps": {
        "de": "gemessene FPS",
        "en": "measured FPS",
    },
    "check.fps_note": {
        "de": "{fps} (Treiberangabe ist hier unbrauchbar)",
        "en": "{fps} (the driver-reported value is useless here)",
    },
    "check.detection_rate": {
        "de": "Gesichtserkennungsrate",
        "en": "Face detection rate",
    },
    "check.detection_detail": {
        "de": "{rate}% ({hits}/{total} Bilder)",
        "en": "{rate}% ({hits}/{total} frames)",
    },
    "check.low_fps_warning": {
        "de": "FPS unter 15 – kurze Blinzler können verloren gehen. "
              "Beleuchtung verbessern.",
        "en": "FPS below 15 – short blinks may be missed. Improve lighting.",
    },
    "check.result": {"de": "ERGEBNIS", "en": "RESULT"},
    "check.ready": {"de": "BEREIT", "en": "READY"},
    "check.not_ready": {"de": "NICHT BEREIT", "en": "NOT READY"},

    # -- face and eye detection (Aufgabe 2) ----------------------------------
    "face.detected": {"de": "Gesicht erkannt", "en": "Face detected"},
    "face.not_detected": {
        "de": "Kein Gesicht erkannt",
        "en": "No face detected",
    },
    "face.multiple": {
        "de": "{count} Gesichter erkannt – Messung am größten Gesicht",
        "en": "{count} faces detected – measuring the largest",
    },

    # -- eye openness (Aufgabe 3) --------------------------------------------
    "eye.open": {"de": "offen", "en": "open"},
    "eye.closed": {"de": "geschlossen", "en": "closed"},
    "pose.invalid": {
        "de": "Kopf zu stark gedreht – Messung unsicher",
        "en": "Head turned too far – measurement unreliable",
    },

    # -- calibration (Aufgabe 3) ---------------------------------------------
    "calibration.running": {
        "de": "Kalibrierung läuft … {percent}%",
        "en": "Calibrating … {percent}%",
    },
    "calibration.instruction": {
        "de": "Bitte normal blinzeln und in die Kamera schauen",
        "en": "Please blink normally and look at the camera",
    },
    "calibration.done": {
        "de": "Kalibrierung abgeschlossen: offen {open}, geschlossen {closed}",
        "en": "Calibration complete: open {open}, closed {closed}",
    },
    "calibration.insufficient": {
        "de": "Kalibrierung unzureichend (Trennung {separation}) – bitte "
              "während der Kalibrierung blinzeln",
        "en": "Calibration insufficient (separation {separation}) – please "
              "blink during calibration",
    },
    "calibration.too_few": {
        "de": "Zu wenige Messwerte für die Kalibrierung ({count})",
        "en": "Too few samples for calibration ({count})",
    },
    "calibration.skipped": {
        "de": "Nicht kalibriert – Standardwerte aktiv",
        "en": "Not calibrated – default values active",
    },

    # -- guided calibration (Aufgabe 9) --------------------------------------
    # One prompt per phase, built by `CalibrationPhase.message_key`. These can
    # reach the CSV status column, so no `;` and no `"` in any of them.
    "calibration.phase.eyes": {
        "de": "Auf den Bildschirm schauen und normal blinzeln",
        "en": "Look at the screen and blink normally",
    },
    "calibration.phase.mouth_closed": {
        "de": "Entspannen, Mund geschlossen halten",
        "en": "Relax and keep your mouth closed",
    },
    "calibration.phase.mouth_open": {
        "de": "Mund weit öffnen, wie beim Gähnen",
        "en": "Open your mouth wide, as for a yawn",
    },
    "calibration.mouth_insufficient": {
        "de": "Mundkalibrierung unzureichend (Öffnung {separation}) – feste "
              "Gähnschwelle aktiv",
        "en": "Mouth calibration insufficient (opening {separation}) – fixed "
              "yawn threshold active",
    },
    "calibration.progress": {
        "de": "{prompt} … {percent}%",
        "en": "{prompt} … {percent}%",
    },
    "calibration.result_title": {
        "de": "Ergebnis der Kalibrierung",
        "en": "Calibration result",
    },
    "calibration.eyes_result": {
        "de": "Augen: offen {open}, geschlossen {closed} ({source})",
        "en": "Eyes: open {open}, closed {closed} ({source})",
    },
    "calibration.mouth_result": {
        "de": "Mund: geschlossen {closed}, geöffnet {open} ({source})",
        "en": "Mouth: closed {closed}, open {open} ({source})",
    },
    "calibration.neutral_result": {
        "de": "Neutrale Kopfhaltung: Gieren {yaw}°, Nicken {pitch}° ({source})",
        "en": "Neutral head pose: yaw {yaw}°, pitch {pitch}° ({source})",
    },
    "calibration.threshold_line": {
        "de": "{name}: {value} ({source})",
        "en": "{name}: {value} ({source})",
    },
    "calibration.mouth_samples": {
        "de": "Mundphasen: {closed} Bilder geschlossen, {open} Bilder geöffnet",
        "en": "Mouth phases: {closed} frames closed, {open} frames open",
    },

    # -- on-screen display (Aufgabe 1 onwards) -------------------------------
    "hud.resolution": {"de": "Auflösung", "en": "Resolution"},
    "hud.fps": {"de": "FPS", "en": "FPS"},
    "hud.source": {"de": "Quelle", "en": "Source"},
    "hud.backend": {"de": "Backend", "en": "Backend"},
    "hud.status": {"de": "Status", "en": "Status"},
    "hud.inference": {"de": "Inferenz", "en": "Inference"},
    # Anatomical: the person's own left and right, not the side of the screen.
    "hud.eye_left": {"de": "Auge links", "en": "Left eye"},
    "hud.eye_right": {"de": "Auge rechts", "en": "Right eye"},
    "hud.ear_left": {"de": "EAR links", "en": "EAR left"},
    "hud.ear_right": {"de": "EAR rechts", "en": "EAR right"},
    "hud.ear_mean": {"de": "EAR Mittelwert", "en": "EAR mean"},
    "hud.openness": {"de": "Öffnung", "en": "Openness"},
    "hud.threshold": {"de": "Schwelle", "en": "Threshold"},
    "hud.pose": {"de": "Kopfhaltung", "en": "Head pose"},
    "hud.pose_angles": {
        "de": "Abweichung: Gieren {dyaw}°, Nicken {dpitch}°",
        "en": "Deviation: yaw {dyaw}°, pitch {dpitch}°",
    },
    "hud.face": {"de": "Gesicht", "en": "Face"},
    "hud.quit": {"de": "q = Beenden", "en": "q = quit"},
    "hud.recalibrate": {
        "de": "c = neu kalibrieren",
        "en": "c = recalibrate",
    },
    "hud.reset": {"de": "r = Messung zurücksetzen", "en": "r = reset measurement"},
    "hud.window_toggle": {
        "de": "w = Zeitfenster 30/60 s",
        "en": "w = time window 30/60 s",
    },

    # -- blink detection and counting (Aufgabe 4) ----------------------------
    "blink.count": {"de": "Blinzler", "en": "Blinks"},
    "blink.last_duration": {
        "de": "Letzte Blinzeldauer",
        "en": "Last blink duration",
    },
    "blink.per_minute": {
        "de": "Blinzler pro Minute",
        "en": "Blinks per minute",
    },
    "blink.per_minute_estimated": {
        "de": "{value} (hochgerechnet)",
        "en": "{value} (extrapolated)",
    },
    "blink.long_closure": {
        "de": "Lange Schließungen",
        "en": "Long closures",
    },
    "blink.state": {"de": "Augenstatus", "en": "Eye state"},
    "blink.closure_duration": {
        "de": "Aktuelle Schließdauer",
        "en": "Current closure",
    },
    "blink.last_long_closure": {
        "de": "Letzte lange Schließung",
        "en": "Last long closure",
    },
    "blink.summary": {
        "de": "{blinks} Blinzler, {closures} lange Schließungen, "
              "Ø {mean_ms} ms, {bpm}/min",
        "en": "{blinks} blinks, {closures} long closures, avg {mean_ms} ms, "
              "{bpm}/min",
    },

    # The four states of the blink machine. `EyeState.message_key` builds
    # these keys from the enum value, so a state added there without a
    # translation here shows up as `<state.x>` on screen and fails the
    # catalogue test rather than silently rendering nothing.
    "state.open": {"de": "offen", "en": "open"},
    "state.closing": {"de": "schließt", "en": "closing"},
    "state.closed": {"de": "geschlossen", "en": "closed"},
    "state.reopening": {"de": "öffnet", "en": "reopening"},

    # -- long closures and head posture (Aufgabe 11) --------------------------
    # The warning reaches the CSV status column: no `;` and no `"`.
    "status.long_closure_warning": {
        "de": "Augen seit {seconds} s geschlossen",
        "en": "Eyes closed for {seconds} s",
    },
    # The posture classes, tabulated in `head_posture.POSTURE_KEYS`. Left and
    # right are the person's own, like the eye labels.
    "posture.straight": {"de": "gerade", "en": "straight"},
    "posture.turned_left": {"de": "nach links gedreht", "en": "turned left"},
    "posture.turned_right": {"de": "nach rechts gedreht", "en": "turned right"},
    "posture.tilted_down": {"de": "nach unten geneigt", "en": "tilted down"},
    "posture.tilted_up": {"de": "nach oben geneigt", "en": "tilted up"},
    "posture.unknown": {"de": "unbekannt", "en": "unknown"},
    "posture.head_drops": {"de": "Kopfabsenkungen", "en": "Head drops"},

    # -- the threshold panel (Aufgabe 9) ------------------------------------
    "ui.thresholds": {"de": "Grenzwerte", "en": "Thresholds"},
    "ui.threshold_auto": {"de": "↺ auto", "en": "↺ auto"},
    "ui.threshold_column_auto": {"de": "Automatisch", "en": "Automatic"},
    "ui.threshold_column_manual": {"de": "Manuell", "en": "Manual"},
    "threshold.t_close": {
        "de": "Schließschwelle (EAR)",
        "en": "Closing threshold (EAR)",
    },
    "threshold.t_open": {
        "de": "Öffnungsschwelle (EAR)",
        "en": "Opening threshold (EAR)",
    },
    "threshold.perclos_closed": {
        "de": "PERCLOS geschlossen (EAR)",
        "en": "PERCLOS closed (EAR)",
    },
    "threshold.yawn_mar": {"de": "Gähnschwelle (MAR)", "en": "Yawn threshold (MAR)"},
    "threshold.long_closure_warn_ms": {
        "de": "Warnung nach (ms)",
        "en": "Warn after (ms)",
    },
    "threshold.head_drop_deg": {
        "de": "Kopfabsenkung ab (°)",
        "en": "Head drop from (°)",
    },
    # The tag beside each row, built by `ThresholdSource.message_key`.
    "threshold.source.auto": {"de": "auto", "en": "auto"},
    "threshold.source.manual": {"de": "manuell", "en": "manual"},
    "threshold.source.fallback": {"de": "Literatur", "en": "literature"},
    "threshold.invalid": {
        "de": "Kein gültiger Grenzwert: {value}",
        "en": "Not a valid threshold: {value}",
    },
    "threshold.hysteresis": {
        "de": "Abgelehnt: die Öffnungsschwelle ({t_open}) muss über der "
              "Schließschwelle ({t_close}) liegen",
        "en": "Refused: the opening threshold ({t_open}) must lie above the "
              "closing threshold ({t_close})",
    },

    # -- step 11 summary (Aufgabe 11) ---------------------------------------
    "features.title": {
        "de": "Längeres Augenschließen und Kopfhaltung",
        "en": "Long closures and head posture",
    },
    "features.long_closures": {
        "de": "Lange Schließungen: {count}",
        "en": "Long closures: {count}",
    },
    "features.long_closure_item": {
        "de": "  #{index} bei {start} s, Dauer {duration} ms, Warnung: {warning}",
        "en": "  #{index} at {start} s, duration {duration} ms, warning: {warning}",
    },
    "features.warnings": {
        "de": "Warnungen ausgelöst: {count}",
        "en": "Warnings raised: {count}",
    },
    "features.head_drops": {
        "de": "Kopfabsenkungen: {count}",
        "en": "Head drops: {count}",
    },
    "features.head_drop_item": {
        "de": "  #{index} bei {start} s, Dauer {duration} ms, bis {depth}° unter neutral",
        "en": "  #{index} at {start} s, duration {duration} ms, down to {depth}° below neutral",
    },
    "features.posture_title": {
        "de": "Zeitanteile der Kopfhaltung:",
        "en": "Time share per head posture:",
    },
    "features.posture_share": {
        "de": "  {posture}: {percent}%",
        "en": "  {posture}: {percent}%",
    },

    # -- mouth and yawning -----------------------------------------------------
    "hud.mar": {"de": "Mundöffnung (MAR)", "en": "Mouth opening (MAR)"},
    "mouth.state": {"de": "Mundstatus", "en": "Mouth state"},
    "yawn.count": {"de": "Gähnvorgänge", "en": "Yawns"},
    "yawn.last_duration": {"de": "Letzte Gähndauer", "en": "Last yawn duration"},
    # The three states of the yawn machine, built by `MouthState.message_key`
    # exactly as `EyeState` builds `state.*`.
    "mouth.closed": {"de": "geschlossen", "en": "closed"},
    "mouth.open": {"de": "offen", "en": "open"},
    "mouth.closing": {"de": "schließt", "en": "closing"},

    # -- PERCLOS and the unified pipeline (Aufgabe 5) ------------------------
    "perclos.label": {"de": "PERCLOS", "en": "PERCLOS"},
    "perclos.window": {"de": "Zeitfenster", "en": "Time window"},
    "perclos.valid_frames": {"de": "Gültige Bilder", "en": "Valid frames"},
    # The em dash stands where a number would be. PERCLOS is deliberately not
    # shown as `0.0 %` when the window is too blind to judge: a zero looks
    # exactly as measured as a real value, and this one is not.
    "perclos.unavailable": {"de": "—", "en": "—"},
    "perclos.unreliable": {
        "de": "PERCLOS unsicher – nur {validity}% gültige Bilder",
        "en": "PERCLOS unreliable – only {validity}% valid frames",
    },
    "perclos.no_face_warning": {
        "de": "Kein Gesicht erkannt – Bilder werden nicht gewertet",
        "en": "No face detected – frames are not counted",
    },
    "pipeline.bridged": {
        "de": "Kurzer Erkennungsausfall überbrückt",
        "en": "Short detection dropout bridged",
    },

    "measurement.reset": {"de": "Messung zurückgesetzt", "en": "Measurement reset"},

    # -- graphical interface (Aufgabe 6) -------------------------------------
    "ui.start": {"de": "Start", "en": "Start"},
    "ui.stop": {"de": "Stopp", "en": "Stop"},
    "ui.calibrate": {"de": "Kalibrieren", "en": "Calibrate"},
    "ui.reset": {"de": "Zurücksetzen", "en": "Reset"},
    "ui.select_camera": {"de": "Kamera wählen", "en": "Select camera"},
    "ui.cancel": {"de": "Abbrechen", "en": "Cancel"},
    "ui.open_video": {"de": "Videodatei öffnen", "en": "Open video file"},
    "ui.video_files": {"de": "Videodateien", "en": "Video files"},
    "ui.all_files": {"de": "Alle Dateien", "en": "All files"},
    "ui.export_csv": {"de": "CSV-Export", "en": "Export CSV"},
    "ui.mirror": {"de": "Spiegeln", "en": "Mirror"},
    "ui.window_30": {"de": "30 s", "en": "30 s"},
    "ui.window_60": {"de": "60 s", "en": "60 s"},
    "ui.measurements": {"de": "Messwerte", "en": "Measurements"},
    "ui.session": {"de": "Sitzung", "en": "Session"},
    "ui.signal": {
        "de": "EAR-Verlauf ({seconds} s)",
        "en": "EAR trace ({seconds} s)",
    },
    "ui.ready": {"de": "Bereit", "en": "Ready"},
    "ui.stopped": {"de": "Gestoppt", "en": "Stopped"},
    "ui.running": {"de": "Messung läuft", "en": "Measuring"},
    # The capture thread must never die with a bare traceback, so anything it
    # cannot name precisely is still reported through a key of its own.
    "worker.failed": {
        "de": "Unerwarteter Fehler in der Aufnahme: {error}",
        "en": "Unexpected capture error: {error}",
    },

    # -- CSV export (Aufgabe 7) ---------------------------------------------
    # Column headers. The Aufgabe asks for comprehensible labels, so these are
    # full German words rather than the field names of `Metrics`: the CSV is
    # read by a supervisor in Excel, not by a programmer in an editor. The
    # column *keys* are what stays stable across languages — only the visible
    # header text is translated, so an English export has the same 23 columns
    # in the same order.
    #
    # None of these, and none of the status sentences that can land in
    # `csv.status`, may contain the `;` an Excel-DE file separates fields with.
    # `tests/test_recorder.py` asserts that for every key the recorder can
    # write, because a separator inside a cell is the one CSV defect that
    # survives a code review and shows up in Excel.
    "csv.timestamp_iso": {
        "de": "Zeitstempel (ISO 8601)",
        "en": "Timestamp (ISO 8601)",
    },
    "csv.timestamp_unix": {
        "de": "Zeitstempel (Unix-Sekunden)",
        "en": "Timestamp (Unix seconds)",
    },
    "csv.frame": {"de": "Bildnummer", "en": "Frame number"},
    "csv.fps": {"de": "Bilder pro Sekunde", "en": "Frames per second"},
    "csv.ear_left": {
        "de": "Augenöffnungswert links",
        "en": "Eye openness left",
    },
    "csv.ear_right": {
        "de": "Augenöffnungswert rechts",
        "en": "Eye openness right",
    },
    "csv.ear_mean": {
        "de": "Augenöffnungswert Mittelwert",
        "en": "Eye openness mean",
    },
    "csv.openness": {
        "de": "Normierte Augenöffnung (0 bis 1)",
        "en": "Normalised eye openness (0 to 1)",
    },
    "csv.eye_state": {"de": "Augenstatus", "en": "Eye state"},
    "csv.blink_count": {"de": "Blinzler gesamt", "en": "Blinks total"},
    "csv.last_blink_ms": {
        "de": "Letzte Blinzeldauer in ms",
        "en": "Last blink duration in ms",
    },
    "csv.blinks_per_minute": {
        "de": "Blinzler pro Minute",
        "en": "Blinks per minute",
    },
    "csv.long_closures": {
        "de": "Lange Schließungen gesamt",
        "en": "Long closures total",
    },
    "csv.perclos": {"de": "PERCLOS in Prozent", "en": "PERCLOS percent"},
    "csv.perclos_window": {
        "de": "PERCLOS-Zeitfenster in Sekunden",
        "en": "PERCLOS time window in seconds",
    },
    "csv.valid_frames": {
        "de": "Gültige Bilder im Zeitfenster",
        "en": "Valid frames in the window",
    },
    "csv.face_detected": {"de": "Gesicht erkannt", "en": "Face detected"},
    "csv.face_count": {"de": "Anzahl Gesichter", "en": "Number of faces"},
    "csv.pose_valid": {
        "de": "Kopfhaltung im gültigen Bereich",
        "en": "Head pose within limits",
    },
    "csv.yaw": {
        "de": "Kopfdrehung (Gieren) in Grad",
        "en": "Head yaw in degrees",
    },
    "csv.pitch": {
        "de": "Kopfneigung (Nicken) in Grad",
        "en": "Head pitch in degrees",
    },
    "csv.calibrated": {"de": "Kalibriert", "en": "Calibrated"},
    "csv.status": {"de": "Statusmeldung", "en": "Status message"},
    "csv.mar": {"de": "Mundöffnungswert (MAR)", "en": "Mouth aspect ratio (MAR)"},
    "csv.mouth_state": {"de": "Mundstatus", "en": "Mouth state"},
    "csv.yawn_count": {"de": "Erkannte Gähnvorgänge", "en": "Yawns detected"},
    "csv.last_yawn_ms": {
        "de": "Dauer des letzten Gähnens in ms",
        "en": "Last yawn duration in ms",
    },
    "csv.source": {"de": "Quelle", "en": "Source"},
    "csv.closure_ms": {
        "de": "Laufende Schließdauer in ms",
        "en": "Current closure in ms",
    },
    "csv.long_closure_warning": {
        "de": "Warnung lange Schließung",
        "en": "Long closure warning",
    },
    "csv.posture": {"de": "Kopfhaltung", "en": "Head posture"},
    "csv.dyaw": {
        "de": "Gieren relativ zur Neutralhaltung in Grad",
        "en": "Yaw relative to neutral in degrees",
    },
    "csv.dpitch": {
        "de": "Nicken relativ zur Neutralhaltung in Grad",
        "en": "Pitch relative to neutral in degrees",
    },
    "csv.head_drop_count": {
        "de": "Kopfabsenkungen gesamt",
        "en": "Head drops total",
    },

    # Columns of the companion file, one row per completed closure.
    "csv.blink_index": {"de": "Laufende Nummer", "en": "Sequential number"},
    "csv.blink_start": {"de": "Beginn in Sekunden", "en": "Start in seconds"},
    "csv.blink_end": {"de": "Ende in Sekunden", "en": "End in seconds"},
    "csv.blink_duration_ms": {"de": "Dauer in ms", "en": "Duration in ms"},
    "csv.blink_min_ear": {
        "de": "Kleinster Augenöffnungswert",
        "en": "Minimum eye openness",
    },
    "csv.blink_type": {"de": "Art des Ereignisses", "en": "Event type"},
    "csv.type_blink": {"de": "Blinzler", "en": "Blink"},
    "csv.type_long_closure": {"de": "Lange Schließung", "en": "Long closure"},
    "csv.type_yawn": {"de": "Gähnen", "en": "Yawn"},
    "csv.type_head_drop": {"de": "Kopfabsenkung", "en": "Head drop"},
    "csv.event_start_iso": {
        "de": "Beginn (ISO 8601)",
        "en": "Start (ISO 8601)",
    },
    "csv.event_warning": {
        "de": "Warnung erreicht",
        "en": "Warning reached",
    },
    "csv.event_peak": {
        "de": "Spitzenwert (MAR oder Grad)",
        "en": "Peak value (MAR or degrees)",
    },

    # Messages around the export itself.
    "csv.exported": {
        "de": "Export erfolgreich: {path} ({rows} Zeilen)",
        "en": "Export successful: {path} ({rows} rows)",
    },
    "csv.export_failed": {
        "de": "Export fehlgeschlagen: {error}",
        "en": "Export failed: {error}",
    },
    "csv.file_locked": {
        "de": "Datei ist in einem anderen Programm geöffnet: {path}",
        "en": "File is open in another program: {path}",
    },
    "csv.dialect": {"de": "CSV-Format", "en": "CSV format"},
    "csv.dialect_excel_de": {"de": "Excel (Deutsch)", "en": "Excel (German)"},
    "csv.dialect_standard": {"de": "Standard-CSV", "en": "Standard CSV"},
    "csv.recording": {
        "de": "Aufzeichnung läuft – {rows} Zeilen",
        "en": "Recording – {rows} rows",
    },
    "csv.file_metrics": {"de": "Messwertdatei", "en": "Measurement file"},
    "csv.file_blinks": {"de": "Ereignisse", "en": "Events"},
    "csv.file_meta": {"de": "Metadaten", "en": "Metadata"},
    "csv.preview": {"de": "Erste Zeilen", "en": "First lines"},

    # `True` / `False` never reach a cell as English literals: a German export
    # writes `ja` / `nein`, which is what Excel-DE and a supervisor both read.
    "bool.yes": {"de": "ja", "en": "yes"},
    "bool.no": {"de": "nein", "en": "no"},

    # -- evaluation (Aufgabe 8) ----------------------------------------------
    # Column headers of the protocol table (testprotokoll.csv). They land in CSV cells, so no
    # entry here may contain a `;` or a `"` — see the guard in
    # tests/test_evaluate.py.
    "eval.condition": {"de": "Bedingung", "en": "Condition"},
    "eval.clip": {"de": "Aufnahme", "en": "Clip"},
    "eval.duration": {"de": "Messdauer (s)", "en": "Measured time (s)"},
    "eval.fps": {"de": "Bilder/s", "en": "Frames/s"},
    "eval.detection_rate": {
        "de": "Gesichtserkennung (%)",
        "en": "Face detection (%)",
    },
    "eval.truth_blinks": {
        "de": "Blinzeln Referenz",
        "en": "Blinks reference",
    },
    "eval.detected_blinks": {"de": "Blinzeln erkannt", "en": "Blinks detected"},
    "eval.true_positives": {"de": "Treffer (TP)", "en": "True positives (TP)"},
    "eval.false_positives": {
        "de": "Fehlalarme (FP)",
        "en": "False positives (FP)",
    },
    "eval.false_negatives": {
        "de": "Verpasst (FN)",
        "en": "False negatives (FN)",
    },
    "eval.precision": {"de": "Präzision", "en": "Precision"},
    "eval.recall": {"de": "Trefferquote", "en": "Recall"},
    "eval.f1": {"de": "F1", "en": "F1"},
    "eval.count_error": {"de": "Zählfehler", "en": "Count error"},
    "eval.count_error_percent": {
        "de": "Zählfehler (%)",
        "en": "Count error (%)",
    },
    "eval.offset_mean": {
        "de": "Zeitversatz Mittel (ms)",
        "en": "Timing offset mean (ms)",
    },
    "eval.offset_std": {
        "de": "Zeitversatz Streuung (ms)",
        "en": "Timing offset SD (ms)",
    },
    "eval.ear_stability": {
        "de": "EAR-Streuung offen",
        "en": "EAR spread while open",
    },
    "eval.perclos": {"de": "PERCLOS (%)", "en": "PERCLOS (%)"},
    "eval.validity": {"de": "Gültige Bilder (%)", "en": "Valid frames (%)"},
    "eval.long_closures": {
        "de": "Lange Schließungen",
        "en": "Long closures",
    },

    # Console text of scripts/step8_eval.py.
    "eval.title": {
        "de": "Aufgabe 8 – Auswertung gegen die Referenzannotation",
        "en": "Task 8 – evaluation against the reference annotation",
    },
    "eval.tolerance": {
        "de": "Zuordnungstoleranz: ±{ms} ms",
        "en": "Matching tolerance: ±{ms} ms",
    },
    "eval.no_clips": {
        "de": "Keine annotierten Aufnahmen in {path} gefunden. Zuerst "
              "tools/annotate.py ausführen.",
        "en": "No annotated recordings found in {path}. Run tools/annotate.py "
              "first.",
    },
    "eval.clip_running": {
        "de": "Werte {clip} aus …",
        "en": "Evaluating {clip} …",
    },
    "eval.clip_result": {
        "de": "{condition}: F1 {f1}, Treffer {tp}, Fehlalarme {fp}, "
              "verpasst {fn}",
        "en": "{condition}: F1 {f1}, hits {tp}, false alarms {fp}, "
              "missed {fn}",
    },
    "eval.written": {
        "de": "Tabelle geschrieben: {path} ({rows} Zeilen)",
        "en": "Table written: {path} ({rows} rows)",
    },
    "eval.summary": {
        "de": "{clips} Aufnahmen ausgewertet, F1 im Mittel {f1}.",
        "en": "{clips} recordings evaluated, mean F1 {f1}.",
    },
    "eval.worst": {
        "de": "Schwächste Bedingung: {condition} mit F1 {f1}.",
        "en": "Weakest condition: {condition} with F1 {f1}.",
    },
    "eval.truth_missing": {
        "de": "Keine Referenzannotation gefunden: {path}",
        "en": "No reference annotation found: {path}",
    },
    "eval.truth_invalid": {
        "de": "Referenzannotation ist fehlerhaft: {path} ({error})",
        "en": "Reference annotation is invalid: {path} ({error})",
    },
    "eval.not_measured": {"de": "nicht gemessen", "en": "not measured"},

    # -- regression sweep over every demo script -----------------------------
    # `scripts/run_all_steps.py`. It is a script, not a tool, so its output
    # follows the same bilingual rule as every other entry point.
    "sweep.title": {
        "de": "Regressionsdurchlauf – alle Demoskripte gegen eine Aufnahme",
        "en": "Regression sweep – every demo script against a recording",
    },
    "sweep.clip": {"de": "Aufnahme: {path}", "en": "Recording: {path}"},
    "sweep.step": {
        "de": "[{index}/{total}] {name}",
        "en": "[{index}/{total}] {name}",
    },
    "sweep.passed": {
        "de": "{name} – {seconds} s",
        "en": "{name} – {seconds} s",
    },
    "sweep.failed_code": {
        "de": "{name} – Rückgabewert {code}",
        "en": "{name} – exit code {code}",
    },
    "sweep.failed_output": {
        "de": "{name} – erwartete Ausgabe fehlt: {expected}",
        "en": "{name} – expected output missing: {expected}",
    },
    "sweep.forbidden_output": {
        "de": "{name} – unerwünschte Ausgabe gefunden: {expected}",
        "en": "{name} – unwanted output found: {expected}",
    },
    "sweep.failed_timeout": {
        "de": "{name} – Zeitüberschreitung nach {seconds} s",
        "en": "{name} – timed out after {seconds} s",
    },
    "sweep.skipped": {
        "de": "{name} – übersprungen",
        "en": "{name} – skipped",
    },
    "sweep.gui_note": {
        "de": "Das Fenster läuft bis zum Ende der Aufnahme, höchstens "
              "{seconds} s, und schließt sich dann selbst.",
        "en": "The window runs until the end of the recording, at most "
              "{seconds} s, and then closes itself.",
    },
    "sweep.tail": {"de": "Letzte Ausgabezeilen:", "en": "Last output lines:"},
    "sweep.threads_left": {
        "de": "Nach dem Schließen des Fensters laufen noch Threads: {names}",
        "en": "Threads still running after the window closed: {names}",
    },
    "sweep.threads_clean": {
        "de": "Fenster geschlossen, keine laufenden Threads mehr.",
        "en": "Window closed, no threads left running.",
    },
    "sweep.summary_ok": {
        "de": "Alle {total} Schritte erfolgreich, {seconds} s gesamt.",
        "en": "All {total} steps succeeded, {seconds} s in total.",
    },
    "sweep.summary_failed": {
        "de": "{failed} von {total} Schritten fehlgeschlagen.",
        "en": "{failed} of {total} steps failed.",
    },

    # -- fixed vs personal thresholds (Aufgabe 9) ---------------------------
    # Column headers of threshold_comparison.csv; the scores reuse `eval.*`.
    "compare.person": {"de": "Person", "en": "Person"},
    "compare.mode": {"de": "Grenzwerte", "en": "Thresholds"},
    "compare.persons": {"de": "Personen", "en": "Persons"},
    "compare.mode_fixed": {"de": "fest", "en": "fixed"},
    "compare.mode_personal": {"de": "persönlich", "en": "personal"},
    "compare.title": {
        "de": "Feste gegen persönliche Grenzwerte",
        "en": "Fixed against personal thresholds",
    },
    "compare.clip_running": {
        "de": "{clip}: {mode} …",
        "en": "{clip}: {mode} …",
    },
    "compare.persons_note": {
        "de": "Personen in dieser Tabelle: {persons}. Solange es eine ist, "
              "zeigt die Tabelle keinen Vergleich zwischen Personen.",
        "en": "Persons in this table: {persons}. As long as that is one, the "
              "table shows no comparison between persons.",
    },
    "compare.written": {
        "de": "Vergleich geschrieben: {path}",
        "en": "Comparison written: {path}",
    },

    "fatigue.green": {"de": "keine auffälligen Müdigkeitsmerkmale", "en": "no unusual fatigue signs"},
    "fatigue.yellow": {"de": "erste bzw. zunehmende Müdigkeitsmerkmale", "en": "early or increasing fatigue signs"},
    "fatigue.red": {"de": "deutliche Müdigkeitsmerkmale", "en": "clear fatigue signs"},
    "fatigue.unknown": {"de": "Unbekannt – zu wenig gültige Messzeit", "en": "Unknown – insufficient valid measurement time"},
    "fatigue.warmup": {"de": "Aufwärmphase: 30 s gültige Messzeit nach Kalibrierung benötigt", "en": "Warm-up: 30 s valid time needed after calibration"},
    "fatigue.title": {"de": "Müdigkeitsindex", "en": "Fatigue index"},
    "fatigue.weights": {"de": "Gewichtung…", "en": "Weights…"},
    "fatigue.defaults": {"de": "Standard", "en": "Defaults"},
    "fatigue.save": {"de": "Speichern", "en": "Save"},
    "fatigue.invalid_weights": {"de": "Gewichte müssen nichtnegativ sein; mindestens eines muss größer als 0 sein.", "en": "Weights must be nonnegative; at least one must exceed 0."},
    "fatigue.weight_range": {"de": "Bitte ganze Gewichte von 0 bis 100 eingeben.", "en": "Enter integer weights from 0 to 100."},
    "fatigue.maximum": {"de": "Maximaler Müdigkeitsindex: {value}", "en": "Maximum fatigue index: {value}"},
    "fatigue.timeline": {"de": "Farbwechsel bei {time} s: {level} (Index {value}, Override {override})", "en": "Level change at {time} s: {level} (index {value}, override {override})"},
    "fatigue.components": {"de": "Teilwerte am Ende der Messung", "en": "Final feature components"},
    "fatigue.component": {"de": "{name}: Rohwert {raw}; Teilwert {score}; Gewicht {weight}; verfügbar {available}", "en": "{name}: raw {raw}; score {score}; weight {weight}; available {available}"},
    "fatigue.override": {"de": "Override: langes Augenschließen", "en": "Override: long closure"},
    "csv.fatigue_index": {"de": "Müdigkeitsindex", "en": "Fatigue index"},
    "csv.fatigue_level": {"de": "Müdigkeitsstufe", "en": "Fatigue level"},
    "csv.fatigue_override": {"de": "Müdigkeits-Override", "en": "Fatigue override"},
    "eventeval.title": {"de": "Evaluierung des Gesamtsystems", "en": "Whole-system event evaluation"},
    "eventeval.empty": {"de": "Keine Sequenzen mit Wahrheit v2 vorhanden.", "en": "No sequences with v2 truth available."},
    "eventeval.missing": {"de": "Noch fehlende Sequenzen A–E: {sequences}", "en": "Sequences A–E still missing: {sequences}"},
    "eventeval.written": {"de": "Evaluierung geschrieben: {csv}; Diagramm: {png}", "en": "Evaluation written: {csv}; chart: {png}"},
    "eventeval.sequence": {"de": "Sequenz", "en": "Sequence"},
    "eventeval.clip": {"de": "Aufnahme", "en": "Clip"},
    "eventeval.event_type": {"de": "Ereignistyp", "en": "Event type"},
    "eventeval.truth_count": {"de": "Referenzanzahl", "en": "Truth count"},
    "eventeval.tp": {"de": "TP (korrekt erkannt)", "en": "TP (correctly recognised)"},
    "eventeval.fn": {"de": "FN (nicht erkannt)", "en": "FN (missed)"},
    "eventeval.fp": {"de": "FP (Fehlalarme)", "en": "FP (false alarms)"},
    "eventeval.recall": {"de": "Erkennungsrate", "en": "Recall"},
    "eventeval.precision": {"de": "Präzision", "en": "Precision"},
    "eventeval.f1": {"de": "F1", "en": "F1"},
    "eventeval.mean_latency_s": {"de": "Mittlere Latenz ab Start (s)", "en": "Mean latency from start (s)"},
    "eventeval.median_latency_s": {"de": "Mediane Latenz ab Start (s)", "en": "Median latency from start (s)"},
    "eventeval.latency_after_end_s": {"de": "Mittlere Latenz nach Ende (s)", "en": "Mean latency after end (s)"},
    "eventeval.warning_latency_s": {"de": "Warnlatenz ab Start (s)", "en": "Warning latency from start (s)"},
    "eventeval.processing_fps": {"de": "Verarbeitungsrate (FPS)", "en": "Processing rate (FPS)"},
    "eventeval.recording_fps": {"de": "Aufnahme-FPS", "en": "Recording FPS"},
    "eventeval.max_fatigue_index": {"de": "Maximaler Müdigkeitsindex", "en": "Maximum fatigue index"},
    "eventeval.green_s": {"de": "Grün (s)", "en": "Green (s)"},
    "eventeval.yellow_s": {"de": "Gelb (s)", "en": "Yellow (s)"},
    "eventeval.red_s": {"de": "Rot (s)", "en": "Red (s)"},
    "eventeval.unknown_s": {"de": "Unbekannt (s)", "en": "Unknown (s)"},
    "eventeval.blink": {"de": "Blinzler", "en": "Blink"},
    "eventeval.long_closure": {"de": "Langes Augenschließen", "en": "Long closure"},
    "eventeval.yawn": {"de": "Gähnen", "en": "Yawn"},
    "eventeval.head_drop": {"de": "Kopfsenken", "en": "Head drop"},
    "eventeval.latency_note": {"de": "Blinzler-Wahrheit enthält nur Zeitpunkte: Ende und Latenz nach Ende unbekannt; Startlatenz relativ zum markierten Zeitpunkt.", "en": "Blink truth has points only: end and latency after end unknown; start latency is relative to the marked point."},
    "fatigue.feature_perclos": {"de": "PERCLOS (P80)", "en": "PERCLOS (P80)"},
    "csv.fatigue_perclos": {"de": "PERCLOS (P80) Teilwert", "en": "PERCLOS (P80) sub-score"},
    "fatigue.feature_long_closure": {"de": "Langes Augenschließen", "en": "Long closures"},
    "csv.fatigue_long_closure": {"de": "Langes Augenschließen Teilwert", "en": "Long closures sub-score"},
    "fatigue.feature_blink_duration": {"de": "Blinzeldauer", "en": "Blink duration"},
    "csv.fatigue_blink_duration": {"de": "Blinzeldauer Teilwert", "en": "Blink duration sub-score"},
    "fatigue.feature_yawn": {"de": "Gähnen", "en": "Yawns"},
    "csv.fatigue_yawn": {"de": "Gähnen Teilwert", "en": "Yawns sub-score"},
    "fatigue.feature_head_drop": {"de": "Kopfsenken", "en": "Head drops"},
    "csv.fatigue_head_drop": {"de": "Kopfsenken Teilwert", "en": "Head drops sub-score"},
    "fatigue.feature_blink_rate": {"de": "Blinzelrate", "en": "Blink rate"},
    "csv.fatigue_blink_rate": {"de": "Blinzelrate Teilwert", "en": "Blink rate sub-score"},

    "robust.title": {"de": "Robustheitsübersicht", "en": "Robustness overview"},
    "robust.missing": {"de": "Nicht gemessene Bedingungen: {conditions}", "en": "Unmeasured conditions: {conditions}"},
    "robust.written": {"de": "Robustheit geschrieben: {path}", "en": "Robustness written: {path}"},
    "robust.running": {"de": "Auswertung: {clip}", "en": "Evaluating: {clip}"},
    "robust.reliable": {"de": "zuverlässig", "en": "reliable"},
    "robust.limited": {"de": "eingeschränkt", "en": "limited"},
    "robust.unreliable": {"de": "nicht zuverlässig", "en": "unreliable"},
    "robust.detection_rate": {"de": "Gesichtserkennung (%)", "en": "Face detection (%)"},
    "robust.bridged_share": {"de": "Überbrückte Bilder (%)", "en": "Bridged frames (%)"},
    "robust.separation": {"de": "EAR-Trennung", "en": "EAR separation"},
    "robust.eye_state_works": {"de": "Augenstatus brauchbar", "en": "Eye state works"},
    "robust.max_mar": {"de": "Max MAR", "en": "Max MAR"},
    "robust.min_open_ear": {"de": "Min EAR bei offenen Augen", "en": "Min EAR while open"},
    "robust.pitch_min": {"de": "Min Pitch (°)", "en": "Min pitch (°)"},
    "robust.pitch_max": {"de": "Max Pitch (°)", "en": "Max pitch (°)"},
    "robust.yaw_min": {"de": "Min Yaw (°)", "en": "Min yaw (°)"},
    "robust.yaw_max": {"de": "Max Yaw (°)", "en": "Max yaw (°)"},
    "robust.pose_invalid_share": {"de": "Pose-ungültige Bilder (%)", "en": "Pose-invalid frames (%)"},
    "robust.verdict": {"de": "Urteil", "en": "Verdict"},
    "robust.note": {"de": "Beobachtung", "en": "Observation"},

    # -- generic status labels ----------------------------------------------
    "status.ok": {"de": "OK", "en": "OK"},
    "status.failed": {"de": "FEHL", "en": "FAIL"},
    "status.hint": {"de": "HINW", "en": "HINT"},
}


class Translator:
    """Turns message keys into text in one language.

    Instances are cheap; the GUI keeps one and swaps `language` when the user
    picks another entry, then re-renders. No module-level mutable state.
    """

    def __init__(self, language: Lang = DEFAULT_LANGUAGE) -> None:
        self.language = language

    @property
    def language(self) -> Lang:
        return self._language

    @language.setter
    def language(self, value: Lang) -> None:
        if value not in LANGUAGES:
            raise ValueError(
                f"unsupported language {value!r}, expected one of {LANGUAGES}")
        self._language = value

    def __call__(self, key: str, **params: object) -> str:
        entry = MESSAGES.get(key)
        if entry is None:
            # Never crash the UI over a missing string: show the key so the
            # gap is obvious in a screenshot, and let the test suite catch it.
            return f"<{key}>"
        template = entry.get(self._language) or entry[DEFAULT_LANGUAGE]
        try:
            return template.format(**params)
        except (KeyError, IndexError):
            return template


def placeholders(template: str) -> set[str]:
    """Names used as `{name}` in a template. Used by the parity test."""
    return set(_PLACEHOLDER.findall(template))


def language_from_argv(argv: list[str]) -> Lang:
    """Reads `--lang de|en` from a command line, falling back to the default.

    Shared by every script so the flag behaves identically everywhere. An
    unknown value falls back rather than aborting a diagnostic run.
    """
    if "--lang" in argv:
        index = argv.index("--lang") + 1
        if index < len(argv) and argv[index] in LANGUAGES:
            return argv[index]  # type: ignore[return-value]
    return DEFAULT_LANGUAGE
