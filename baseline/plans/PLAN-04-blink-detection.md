# PLAN-04 — Blink detection and counting

> **Aufgabe 4** — Blinzler erkennen und zählen.
> Prerequisite: PLAN-03 complete and committed.
> Read `plans/00-CONTEXT.md`, then `CLAUDE.md`, then this file.

## Objective

A state machine that counts a blink exactly once, refuses to count a long
closure as a blink at all, and does not chatter at the threshold. This is the
smallest module in the project and the one most likely to be wrong, so it is
also the most heavily tested — every case is reproducible from a synthetic EAR
sequence, with no camera and no model involved.

## Scope

### Deliver

| File | Purpose |
|---|---|
| `src/blinkdetect/blink.py` | `EyeState`, `BlinkEvent`, `BlinkDetector` |
| `scripts/step4_blinks.py` | standalone demo for Aufgabe 4 |
| `tests/test_blink_fsm.py` | the core test suite of this project |
| `docs/04_blinzelerkennung.md` | bilingual documentation |

### Do NOT do in this plan

- No PERCLOS — PLAN-05.
- No `pipeline.py`, no GUI, no CSV.
- Do not make the detector read a clock itself. Every timestamp arrives as an
  argument; that is what makes the tests exact.
- Do not add extra smoothing inside the detector. Filtering happened in
  `ear.py`; doing it twice hides real blinks.

---

## Specification

### `blink.py`

```python
class EyeState(Enum):
    OPEN = "open"
    CLOSING = "closing"       # below T_close, not yet long enough to confirm
    CLOSED = "closed"
    REOPENING = "reopening"   # above T_open, not yet long enough to confirm


@dataclass(frozen=True)
class BlinkEvent:
    start: float           # seconds, when the closure began
    end: float
    duration_ms: float
    min_ear: float         # deepest EAR reached during the closure
    is_blink: bool         # False => long closure, counted separately


class BlinkDetector:
    def __init__(
        self,
        thresholds: Thresholds,
        settings: BlinkSettings | None = None,
    ) -> None: ...

    def update(self, ear: float, timestamp: float) -> BlinkEvent | None: ...

    @property
    def state(self) -> EyeState: ...
    @property
    def is_closed(self) -> bool: ...          # state is CLOSED or REOPENING
    @property
    def blink_count(self) -> int: ...
    @property
    def long_closure_count(self) -> int: ...
    @property
    def last_event(self) -> BlinkEvent | None: ...
    @property
    def last_blink_duration_ms(self) -> float | None: ...
    @property
    def closure_duration_ms(self) -> float: ...   # of the closure in progress, else 0

    def blinks_per_minute(self, now: float) -> float: ...
    def update_thresholds(self, thresholds: Thresholds) -> None: ...  # recalibration
    def reset(self) -> None: ...
```

### The transition table — implement exactly this

Thresholds come from `Thresholds`; durations from `BlinkSettings`
(`min_closed_ms=70`, `max_blink_ms=500`, `reopen_ms=40`).

| From | Condition | To | Side effect |
|---|---|---|---|
| `OPEN` | `ear < t_close` | `CLOSING` | record `start = timestamp`, `min_ear = ear` |
| `CLOSING` | `ear >= t_open` | `OPEN` | discard — noise, nothing counted |
| `CLOSING` | held `>= min_closed_ms` | `CLOSED` | — |
| `CLOSED` | `ear >= t_open` | `REOPENING` | record `reopen_start` |
| `REOPENING` | `ear < t_close` | `CLOSED` | discard the reopen, closure continues |
| `REOPENING` | held `>= reopen_ms` | `OPEN` | **emit event** |

On emit: `duration_ms = (reopen_start − start) × 1000`. Then
`is_blink = min_closed_ms <= duration_ms <= max_blink_ms`; increment
`blink_count` or `long_closure_count` accordingly. `update()` returns the event
on that frame and `None` on all others.

`min_ear` tracks the minimum across `CLOSING` + `CLOSED` + `REOPENING`.

**Why this cannot double-count:** a long closure is one uninterrupted
`CLOSED` episode, so exactly one event is emitted when it ends. The property
comes from the structure, not from a guard somebody could delete.

**Why the band between `t_close` and `t_open` matters:** inside it no
transition fires at all, so a value dithering around the boundary produces
nothing. That is the hysteresis.

`blinks_per_minute(now)`: a `deque` of blink timestamps, count those within the
last 60 s. Before 60 s of runtime, extrapolate
(`count / elapsed × 60`) and expose `is_extrapolated` so the UI can mark it —
never present an extrapolation as a measurement.

`reset()` clears counters, timestamps and state but **keeps the thresholds** —
resetting a measurement is not the same as discarding a calibration.

### `scripts/step4_blinks.py`

Flags: `--source`, `--lang`, `--calibrate/--no-calibrate`.

Displays what the Aufgabe requires: number of blinks detected, current eye
state, duration of the last blink, blinks per minute, current EAR — plus the
live EAR strip with both threshold lines, and the long-closure count.

Key `r` resets the measurement, `c` recalibrates, `q`/`ESC` quits.

On a video file, print a summary line at the end: total blinks, long closures,
mean duration, blinks/minute over the clip. That summary is what PLAN-08's
evaluation compares against ground truth.

### i18n keys to add

| Key | de | en |
|---|---|---|
| `blink.count` | `Blinzler` | `Blinks` |
| `blink.last_duration` | `Letzte Blinzeldauer` | `Last blink duration` |
| `blink.per_minute` | `Blinzler pro Minute` | `Blinks per minute` |
| `blink.per_minute_estimated` | `{value} (hochgerechnet)` | `{value} (extrapolated)` |
| `blink.long_closure` | `Lange Schließungen` | `Long closures` |
| `blink.state` | `Augenstatus` | `Eye state` |
| `blink.summary` | `{blinks} Blinzler, {closures} lange Schließungen, Ø {mean_ms} ms, {bpm}/min` | `{blinks} blinks, {closures} long closures, avg {mean_ms} ms, {bpm}/min` |
| `state.open` | `offen` | `open` |
| `state.closing` | `schließt` | `closing` |
| `state.closed` | `geschlossen` | `closed` |
| `state.reopening` | `öffnet` | `reopening` |
| `measurement.reset` | `Messung zurückgesetzt` | `Measurement reset` |

---

## Tests — `tests/test_blink_fsm.py`

Write a helper that feeds a scripted sequence:

```python
def feed(detector, segments, fps=30.0):
    """segments: list of (ear_value, duration_ms). Returns emitted events."""
```

so each test reads as a description of a physical event. Cover all of:

1. **Normal blink** — open 1000 ms @ 0.30, closed 200 ms @ 0.10, open 1000 ms.
   → exactly one event, `is_blink is True`, `blink_count == 1`,
   `duration_ms` within ±40 ms of 200.
2. **Long closure, 3000 ms** — exactly one event, `is_blink is False`,
   `blink_count == 0`, `long_closure_count == 1`. Assert `update()` returned
   `None` on every intermediate frame — this is the "must not be counted
   repeatedly" requirement of the Aufgabe, tested directly.
3. **Threshold chatter** — 60 frames alternating just above and just below
   `t_close`, never reaching `t_open`. → **zero** events. Then repeat the same
   test with the hysteresis collapsed (`t_open == t_close`) and assert it *does*
   produce spurious events, proving the hysteresis is what prevents it.
4. **Sub-threshold flicker** — a 30 ms dip below `t_close` → no event, state
   returns to `OPEN`.
5. **Blink at the boundary** — exactly `min_closed_ms` and exactly
   `max_blink_ms` are both inclusive and count as blinks; `max_blink_ms + 40`
   does not.
6. **Two blinks in quick succession** — 150 ms apart → two events, both blinks.
7. **Interrupted reopening** — closure, brief rise above `t_open` for 20 ms
   (below `reopen_ms`), then closed again, then a proper reopen → **one** event
   whose duration spans the whole episode.
8. **`blinks_per_minute`** — 10 blinks over 30 s → 20/min extrapolated,
   `is_extrapolated is True`; 15 blinks spread over 90 s → the 60 s window
   value, `is_extrapolated is False`; blinks older than 60 s drop out.
9. **`reset()`** — counters return to zero, state to `OPEN`, thresholds
   unchanged.
10. **`update_thresholds()`** mid-closure does not emit a spurious event.
11. **Frame-rate independence** — run test 1 at 15, 30 and 60 FPS; the blink
    count is identical and the measured duration agrees within ±1 frame. This
    is the formal proof of the "milliseconds, not frames" rule.
12. **Time monotonicity** — a timestamp going backwards is ignored rather than
    producing a negative duration.

Also add a gated integration test: run the detector over
`recordings/reference_normal.mp4` and assert the blink rate is physiologically
plausible (5–40 per minute). A wildly wrong threshold shows up here even
without ground truth.

---

## Verification

```bash
.venv/Scripts/python.exe -m pytest
```

```bash
.venv/Scripts/python.exe -m pytest tests/test_blink_fsm.py -v
```

```bash
.venv/Scripts/python.exe scripts/step4_blinks.py --source recordings/reference_normal.mp4 --lang en
```

Read the printed summary and sanity-check it: a 45 s clip of normal blinking
should give roughly 10–20 blinks. Report the number rather than assuming it.

---

## Manual verification by the user

```bash
D:/blink-detection-prototype/.venv/Scripts/python.exe D:/blink-detection-prototype/scripts/step4_blinks.py
```

Ask exactly:

1. Blink deliberately **ten times**, slowly. What does the counter show?
   (Anything other than 10 is the number that matters — report it, do not
   round it off.)
2. **Close your eyes for five seconds.** Does the counter stay unchanged, and
   does the long-closure count go up by exactly one?
3. Hold your eyes half-open, right at the threshold, for a few seconds. Does
   the counter creep upward?
4. What duration does it report for a normal blink? (Expected 100–400 ms.)
5. After a minute of natural blinking, what is the blinks-per-minute value?
   (Typical humans: 15–20.)
6. Press `r` — do all counters reset while the calibration stays?

---

## Documentation — `docs/04_blinzelerkennung.md`

Bilingual. Include:

- The state diagram, drawn as a table or ASCII diagram, with every condition.
- Why a long closure is structurally impossible to double-count.
- Why hysteresis, with the chatter experiment from test 3 as evidence.
- Why all thresholds are in milliseconds, with the frame-rate independence test
  as evidence.
- The four values the Aufgabe requires on screen, and where each comes from.
- The optional calibration phase, and what happens without it.
- The known limit: blinks shorter than ~70 ms are undetectable at 30 FPS.

---

## Definition of Done

- [ ] All four deliverable files exist.
- [ ] `pytest` green, count grown by at least 30.
- [ ] All twelve numbered test scenarios exist and pass.
- [ ] `BlinkDetector` contains no call to `time.perf_counter()` or `time.time()`.
- [ ] The frame-rate independence test passes at 15, 30 and 60 FPS.
- [ ] `step4_blinks.py` prints a summary at end of file.
- [ ] `docs/04_blinzelerkennung.md` complete in both languages.
- [ ] `plans/README.md` row 04 updated, with the reference-clip blink count in
      the Notes column.

## On completion

```
git add -A && git commit -m "PLAN-04: blink state machine and counting

Four-state FSM with hysteresis and millisecond thresholds. A long closure is
one continuous CLOSED episode, so it is emitted once and never counted as a
blink. Covered by twelve synthetic scenarios including frame-rate independence.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```
