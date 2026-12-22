# PLAN-06 — Backend API & live engine

FastAPI service that exposes the cache, the fusers, the experiments and a
live camera stream to the frontend. No science here: it calls
`drowsyfusion` functions.

## Deliverables

- `src/drowsyfusion/api/` — `create_app()`; started with
  `python -m drowsyfusion serve [--port 8765] [--source <path|index>]`.
  In production it also serves the built frontend (`frontend/dist`).
- REST (JSON, OpenAPI documented, pydantic models):
  - `GET /api/datasets`, `GET /api/recordings?dataset=`
  - `GET /api/recordings/{id}/series?fields=&step=` — downsampled cache
  - `GET /api/recordings/{id}/truth`
  - `GET /api/recordings/{id}/video` — range requests for the mp4
  - `GET /api/fusers` — names, parameter schema, defaults
  - `POST /api/fuse` — {recording, fuser, params, windows} → index series,
    levels, contributions (computed from cache, < 300 ms for 140 s clip)
  - `GET /api/experiments`, `GET /api/experiments/{id}/results`,
    `POST /api/experiments/{id}/run` (background job, progress via SSE)
  - `GET /api/evaluation/summary` — tables from PLAN-05
- WebSocket `/ws/live`: camera or file source via
  `blinkdetect.worker`-style capture thread → per frame: JPEG (mirrored for
  display, overlay optional), compact metrics, and the index of **every
  enabled fuser in parallel**. Back-pressure: latest-frame-wins.
  Control messages: start/stop, calibrate, select camera, fuser params.
- KSS endpoint for PLAN-08: `POST /api/live/kss` stores a timestamped
  self-report in the session recording.
- Live sessions can be recorded (video + cache + KSS) into
  `data/sessions/<id>/` and then appear as a recording of dataset `own`.

## Definition of Done

- [x] OpenAPI contract committed (`frontend/src/api/schema.ts` generated
      from it — the frontend's single source of types).
- [x] Tests with `httpx`/`TestClient`: every endpoint, error cases, the WS
      against a recorded file source (never a camera).
- [x] `/api/fuse` for `WeightedLinearFuser` returns the baseline index.

## Verification

```
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe -m drowsyfusion serve --source baseline/recordings/seq_E_combined.mp4
```

Commit: `PLAN-06: FastAPI backend with fusion, experiments and live WebSocket`
