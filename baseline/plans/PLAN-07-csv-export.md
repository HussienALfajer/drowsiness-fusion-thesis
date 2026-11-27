# PLAN-07 — CSV export

> **Aufgabe 7** — CSV-Export ergänzen.
> Prerequisite: PLAN-06 complete and committed.
> Read `plans/00-CONTEXT.md`, then `CLAUDE.md`, then this file.

## Objective

Write the measurements to a file that opens correctly in German Excel on the
first double-click. That sentence hides the entire difficulty: German Excel
expects a semicolon separator and a decimal comma, and a UTF-8 file without a
BOM shows `Ã¼` where `ü` belongs. A CSV that lands as one mangled column is the
first thing a supervisor notices.

## Scope

### Deliver

| File | Purpose |
|---|---|
| `src/blinkdetect/recorder.py` | `CsvDialect`, `MetricsRecorder`, `BlinkEventRecorder`, `SessionMeta` |
| `src/blinkdetect/ui/app.py` | export button enabled and wired |
| `scripts/step7_export.py` | headless recording demo for Aufgabe 7 |
| `tests/test_recorder.py` | |
| `docs/07_csv_export.md` | bilingual documentation |

### Do NOT do in this plan

- No pandas. The stdlib `csv` module is sufficient and adds no dependency.
- Do not put metadata rows inside the CSV — they break Excel's import. Metadata
  goes into a JSON sidecar.
- Do not change `Metrics`. PLAN-05 was specified so every needed field already
  exists. If something is genuinely missing, note it in `plans/README.md` and
  add it as a narrow, tested change.

---

## Specification

### Dialects

```python
@dataclass(frozen=True)
class CsvDialect:
    name: str
    delimiter: str
    decimal: str
    encoding: str

EXCEL_DE = CsvDialect("excel_de", ";", ",", "utf-8-sig")
STANDARD = CsvDialect("standard", ",", ".", "utf-8")
DIALECTS = {d.name: d for d in (EXCEL_DE, STANDARD)}
```

Three details that are individually small and collectively decisive:

- `newline=""` in every `open()` — otherwise Windows writes blank lines between
  rows.
- `utf-8-sig` writes the BOM Excel needs to recognise UTF-8.
- Floats are formatted with `f"{value:.4f}"` and then `.replace(".", decimal)`.
  Never rely on locale.

### `MetricsRecorder`

```python
class MetricsRecorder:
    def __init__(
        self,
        path: Path,
        t: Translator,
        dialect: CsvDialect = EXCEL_DE,
        sample_every_n: int = 1,
    ) -> None: ...
    def __enter__(self) -> "MetricsRecorder": ...
    def __exit__(self, *exc) -> None: ...
    def write(self, metrics: Metrics) -> None: ...
    def close(self) -> None: ...
    @property
    def row_count(self) -> int: ...
```

**Streaming, not buffered.** Open the file on construction, write the header
immediately, flush every N rows. A ten-minute session at 30 FPS is 18,000 rows;
holding it in RAM to lose it on a crash is the wrong trade.

`sample_every_n` (from `CsvSettings`) writes every Nth frame. The counter must
be based on `metrics.frame_index`, not an internal tally, so gaps stay visible.

**Rows that always get written regardless of sampling:** any frame where
`metrics.blink_event is not None`. Losing the frame a blink completed on would
make the CSV inconsistent with the counter.

### Columns

Order is fixed; headers come from i18n, so an English session exports English
headers. Column *keys* stay stable — only the visible header text translates.

| # | key | source |
|---|---|---|
| 1 | `csv.timestamp_iso` | ISO 8601 local time with seconds |
| 2 | `csv.timestamp_unix` | `time.time()` at frame capture |
| 3 | `csv.frame` | `metrics.frame_index` |
| 4 | `csv.fps` | `metrics.fps` |
| 5 | `csv.ear_left` | `metrics.ear_left` |
| 6 | `csv.ear_right` | `metrics.ear_right` |
| 7 | `csv.ear_mean` | `metrics.ear_mean` |
| 8 | `csv.openness` | `metrics.openness` |
| 9 | `csv.eye_state` | translated `metrics.eye_state` |
| 10 | `csv.blink_count` | `metrics.blink_count` |
| 11 | `csv.last_blink_ms` | `metrics.last_blink_duration_ms` |
| 12 | `csv.blinks_per_minute` | `metrics.blinks_per_minute` |
| 13 | `csv.long_closures` | `metrics.long_closure_count` |
| 14 | `csv.perclos` | `metrics.perclos.percent` |
| 15 | `csv.perclos_window` | `metrics.perclos.window_s` |
| 16 | `csv.valid_frames` | `metrics.perclos.valid_frames` |
| 17 | `csv.face_detected` | `metrics.face_detected` |
| 18 | `csv.face_count` | `metrics.face_count` |
| 19 | `csv.pose_valid` | `metrics.pose_valid` |
| 20 | `csv.yaw` / 21 `csv.pitch` | `metrics.pose` |
| 22 | `csv.calibrated` | `metrics.calibrated` |
| 23 | `csv.status` | translated `metrics.status_key`, empty when `None` |

Empty values are written as an **empty cell**, never as `None`, `nan` or `0`.
Booleans use the localised `ja`/`nein` and `yes`/`no`.

### `BlinkEventRecorder`

A second, much smaller file, `<name>_blinks.csv`: one row per completed blink
with start, end, duration, minimum EAR and whether it was classified as a blink
or a long closure. This is what makes PLAN-08's evaluation straightforward.

### `SessionMeta`

Written as `<name>_meta.json` next to the CSV. UTF-8, indented, machine
readable:

- start and end timestamps, duration, total frames, rows written
- calibration values (`ear_open`, `ear_closed`, `separation`, all four
  thresholds) and whether calibration ran
- settings actually in force (`asdict(settings)`)
- resolution, camera backend, mean/min/max FPS
- app version, language used, dialect used
- the counts: blinks, long closures, final PERCLOS, validity ratio

### UI wiring

Enable the export button from PLAN-06:

- Recording starts automatically when the measurement starts, into
  `data/session_<YYYYMMDD_HHMMSS>.csv`.
- The button opens `filedialog.asksaveasfilename` (default name
  `blinzeln_<timestamp>.csv`) and copies the session file plus its two
  companions to the chosen location.
- On success, a status message naming the path and row count. On
  `PermissionError` — the classic "file is open in Excel" — a translated,
  actionable message, never a traceback.
- A dialect selector next to the button: Excel (DE) / Standard.

### `scripts/step7_export.py`

Headless: runs the pipeline over `--source` and writes all three files, then
prints their paths, the row count and the first two lines of the CSV. This is
what makes the export verifiable without opening a GUI.

### i18n keys to add

All 23 `csv.*` header keys, plus:

| Key | de | en |
|---|---|---|
| `csv.exported` | `Export erfolgreich: {path} ({rows} Zeilen)` | `Export successful: {path} ({rows} rows)` |
| `csv.export_failed` | `Export fehlgeschlagen: {error}` | `Export failed: {error}` |
| `csv.file_locked` | `Datei ist in einem anderen Programm geöffnet: {path}` | `File is open in another program: {path}` |
| `csv.dialect_excel_de` | `Excel (Deutsch)` | `Excel (German)` |
| `csv.dialect_standard` | `Standard-CSV` | `Standard CSV` |
| `csv.recording` | `Aufzeichnung läuft – {rows} Zeilen` | `Recording – {rows} rows` |
| `bool.yes` | `ja` | `yes` |
| `bool.no` | `nein` | `no` |

German header examples: `csv.ear_left` → `Augenöffnungswert links` /
`Eye openness left`; `csv.eye_state` → `Augenstatus` / `Eye state`;
`csv.perclos` → `PERCLOS in Prozent` / `PERCLOS percent`. Use full, readable
German words — the Aufgabe explicitly asks for comprehensible column labels.

---

## Tests — `tests/test_recorder.py`

Use `tmp_path` and a factory that builds a realistic `Metrics`.

- **Header:** 23 columns in the specified order; German and English sessions
  produce different header text but identical column counts.
- **Excel-DE dialect:** the raw bytes start with the UTF-8 BOM `\xef\xbb\xbf`;
  the separator is `;`; a value of `0.2731` appears as `0,2731`.
- **Standard dialect:** no BOM, `,` separator, `.` decimal.
- **No blank lines:** read the file in binary and assert no `\r\r\n`.
- **Round trip:** read back with `csv.reader` using the same delimiter and
  encoding; the row count and the parsed values match what was written.
- **Umlauts survive:** a German header containing `ö` reads back identically.
- **`None` handling:** a `Metrics` with `ear_left=None` and
  `perclos.percent=None` yields empty cells, not the string `None`.
- **Sampling:** `sample_every_n=5` over 20 frames writes 4 rows — plus any
  frame carrying a `blink_event`, which is written regardless. Test both.
- **Streaming:** after writing 10 rows without closing, the file already
  contains them (open and read while the recorder is alive).
- **`close()` is idempotent**, and the context manager closes on exception.
- **`SessionMeta`:** valid JSON, contains the calibration block and the
  settings, and reloads to an equal dict.
- **`BlinkEventRecorder`:** one row per event, long closures flagged distinctly.
- **Excel-import simulation:** split the raw first data line on `;` and assert
  the field count equals the header field count — this is exactly what Excel
  does, and it catches an unescaped separator inside a translated status text.

---

## Verification

```bash
.venv/Scripts/python.exe -m pytest
```

```bash
.venv/Scripts/python.exe scripts/step7_export.py --source recordings/reference_normal.mp4 --lang de --dialect excel_de
```

```bash
.venv/Scripts/python.exe scripts/step7_export.py --source recordings/reference_normal.mp4 --lang en --dialect standard
```

```bash
.venv/Scripts/python.exe -c "print(open([p for p in __import__('pathlib').Path('data').glob('*.csv')][-1],'rb').read(3))"
```

The last must print `b'\xef\xbb\xbf'` for an Excel-DE file.

---

## Manual verification by the user

Run the GUI, measure for about a minute, export, then:

1. **Double-click the CSV in Windows Explorer.** Does Excel put each value in
   its own column, or is everything crammed into column A?
2. Are the German column headers readable, with `ö` and `ä` intact?
3. Do the numbers show as numbers Excel can chart — select the EAR column and
   check the status bar shows a sum — or are they text?
4. Does the blink count in the last row match what the app displayed?
5. Leave the file open in Excel and export again to the same name. Is there a
   clear message rather than a crash?
6. Open the `_meta.json` — are the calibration values there?

---

## Documentation — `docs/07_csv_export.md`

Bilingual. Cover: the full column table with the meaning of each; the two
dialects and why German Excel needs one of them; where the export is triggered
in the UI; why metadata lives in a JSON sidecar; the streaming write and its
crash-safety rationale; and the sampling option with its effect on file size.
Include a three-row example of real output.

---

## Definition of Done

- [ ] All five deliverable files exist.
- [ ] `pytest` green, count grown by at least 25.
- [ ] The BOM, separator and decimal-comma assertions pass for Excel-DE.
- [ ] All 23 columns present, in order, with translated headers.
- [ ] Blink-event frames are never dropped by sampling.
- [ ] The export button is enabled and handles a locked file gracefully.
- [ ] `Metrics` was not modified — or, if it had to be, the reason is recorded
      in `plans/README.md`.
- [ ] `docs/07_csv_export.md` complete in both languages.
- [ ] `plans/README.md` row 07 updated.

## On completion

```
git add -A && git commit -m "PLAN-07: streaming CSV export with German Excel dialect

Writes 23 translated columns with semicolon separator, decimal comma and a
UTF-8 BOM so German Excel imports the file correctly on first open. Metadata
goes to a JSON sidecar; blink events get their own file.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```
