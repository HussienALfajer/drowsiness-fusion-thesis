"""The HTTP application. Routes only; the work is in `service`.

The server is a local tool: it listens on this computer, answers only to
local host names and accepts state-changing requests and WebSockets only
from its own pages. Without that, any web site open in the same browser
could switch the camera on.
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, AsyncIterator
from urllib.parse import urlsplit

from fastapi import FastAPI, Query, Request, Response, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.datastructures import Headers
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

import drowsyfusion
from drowsyfusion import sessions
from drowsyfusion.api import live_ws, service
from drowsyfusion.api import models as m
from drowsyfusion.api.service import ApiError
from drowsyfusion.datasets import REPO_ROOT
from drowsyfusion.external import DatasetError
from drowsyfusion.live import LiveEngine

DIST = REPO_ROOT / "frontend" / "dist"
HOSTS = ["localhost", "127.0.0.1", "testserver"]
_ERRORS: dict[int | str, dict[str, Any]] = {code: {"model": m.ErrorResponse} for code in (404, 409, 422)}


def same_origin(origin: str | None) -> bool:
    """Requests without an Origin come from tools on this computer, not from
    a web page."""
    return origin is None or urlsplit(origin).hostname in HOSTS


class _OwnPages:
    """Compression for JSON (never for video or event streams, where it would
    break seeking and delay events) and the origin check."""

    def __init__(self, app: ASGIApp) -> None:
        self.app, self.zipped = app, GZipMiddleware(app, minimum_size=2000, compresslevel=5)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        origin = Headers(scope=scope).get("origin")
        if scope["method"] not in ("GET", "HEAD", "OPTIONS") and not same_origin(origin):
            await JSONResponse({"detail": "foreign origin"}, status_code=403)(scope, receive, send)
            return
        plain = scope["path"].endswith(("/video", "/events"))
        await (self.app if plain else self.zipped)(scope, receive, send)


def create_app(engine: LiveEngine | None = None, dist: Path | None = None) -> FastAPI:
    live = engine or LiveEngine(references=service.references)
    jobs = service.Jobs()
    pages = (dist or DIST).resolve()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await asyncio.to_thread(sessions.recover)
        yield
        await asyncio.to_thread(live.stop)
        jobs.shutdown()

    app = FastAPI(title="DrowsyFusion", version=drowsyfusion.__version__, lifespan=lifespan, responses=_ERRORS,
                  description="Measurement, fusion and evaluation of a camera-based drowsiness index. Not a medical device.")
    app.state.live, app.state.jobs = live, jobs
    app.add_middleware(_OwnPages)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)

    @app.exception_handler(ApiError)
    async def api_error(_: Request, e: ApiError) -> JSONResponse:
        return JSONResponse({"detail": e.detail.model_dump()}, status_code=e.status)

    @app.exception_handler(DatasetError)
    async def dataset_error(_: Request, e: DatasetError) -> JSONResponse:
        return JSONResponse({"detail": service.message("dataset.config", {"detail": str(e)}).model_dump()}, status_code=409)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, e: RequestValidationError) -> JSONResponse:
        first = e.errors()[0]
        text = f"{'.'.join(str(x) for x in first['loc'] if x not in ('body', 'query'))}: {first['msg']}"
        return JSONResponse({"detail": service.message("fuser.invalid", {"detail": text}).model_dump()}, status_code=422)

    # ------------------------------------------------------------ recordings
    @app.get("/api/datasets", tags=["recordings"])
    def get_datasets() -> list[m.DatasetInfo]:
        return service.datasets()

    @app.get("/api/recordings", tags=["recordings"])
    def get_recordings(dataset: str = "baseline") -> list[m.RecordingInfo]:
        return service.recordings(dataset)

    @app.get("/api/recordings/{recording}/series", tags=["recordings"])
    def get_series(recording: str, dataset: str = "baseline", fields: Annotated[str, Query(description="Comma-separated")] = "ear_mean,mar",
                   step: Annotated[float, Query(ge=0.03, le=10)] = 0.2) -> m.SeriesResponse:
        return service.series(dataset, recording, [f for f in fields.split(",") if f], step)

    @app.get("/api/recordings/{recording}/truth", tags=["recordings"])
    def get_truth(recording: str, dataset: str = "baseline") -> m.TruthResponse:
        return service.truth(dataset, recording)

    @app.get("/api/recordings/{recording}/video", tags=["recordings"], response_class=FileResponse)
    def get_video(recording: str, dataset: str = "baseline") -> FileResponse:
        return FileResponse(service.browser_video(dataset, recording), media_type="video/mp4")

    # ---------------------------------------------------------------- fusion
    @app.get("/api/fusers", tags=["fusion"])
    def get_fusers() -> m.FusersResponse:
        return service.fusers()

    @app.post("/api/fuse", tags=["fusion"])
    def post_fuse(request: m.FuseRequest) -> m.FuseResponse:
        return service.fuse(request)

    # ----------------------------------------------------------- experiments
    @app.get("/api/experiments", tags=["experiments"])
    def get_experiments() -> list[m.ExperimentInfo]:
        return service.experiments()

    @app.get("/api/experiments/{experiment}/results", tags=["experiments"])
    def get_results(experiment: str) -> m.ExperimentResults:
        return service.results(experiment)

    @app.get("/api/experiments/{experiment}/figures/{name}.{suffix}", tags=["experiments"], response_class=FileResponse)
    def get_figure(experiment: str, name: str, suffix: str) -> FileResponse:
        if suffix not in ("png", "pdf"):
            raise ApiError(404, "experiment.no_figure")
        return FileResponse(service.figure(experiment, name, suffix))

    @app.post("/api/experiments/{experiment}/run", tags=["experiments"], status_code=202)
    def post_run(experiment: str) -> m.JobInfo:
        return jobs.start(experiment)

    @app.get("/api/jobs/current", tags=["experiments"])
    def get_current_job() -> m.JobInfo | None:
        return jobs.current()

    @app.get("/api/jobs/{job}/events", tags=["experiments"], response_class=StreamingResponse)
    async def get_job_events(job: str) -> StreamingResponse:
        """Server-sent events: `line` for every progress line, `end` with the
        final state."""
        jobs.get(job)

        async def stream() -> AsyncIterator[str]:
            sent = 0
            while True:
                info = jobs.get(job)
                for line in info.lines[sent:]:
                    yield f"event: line\ndata: {json.dumps(line, ensure_ascii=False)}\n\n"
                sent = len(info.lines)
                if info.state != "running":
                    yield f"event: end\ndata: {json.dumps(info.state)}\n\n"
                    return
                await asyncio.sleep(0.25)
        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/api/evaluation/summary", tags=["evaluation"])
    def get_evaluation() -> m.EvaluationSummary:
        return service.evaluation_summary()

    # ------------------------------------------------------------------ live
    @app.get("/api/live/status", tags=["live"])
    def get_live(history: bool = True) -> m.LiveStatus:
        return m.LiveStatus(message=live_ws.update_model(live.latest, live.overlay), history=[live_ws.tick_model(t) for t in live.history] if history else [],
                            fusers=live.configs)

    @app.post("/api/live/cameras", tags=["live"])
    def get_cameras() -> list[m.CameraModel]:
        """Opens every camera for a moment; only on the user's request. A POST,
        so that the origin check keeps other web sites out."""
        from blinkdetect.camera import enumerate_cameras
        if live.running:
            raise ApiError(409, "live.recording" if live.recording else "job.busy")
        return [m.CameraModel(index=c.index, width=c.width, height=c.height) for c in enumerate_cameras()]

    @app.post("/api/live/kss", tags=["live"], status_code=201)
    def post_kss(request: m.KssRequest) -> m.KssResponse:
        try:
            return m.KssResponse(t=live.add_kss(request.value), value=request.value)
        except RuntimeError:
            raise ApiError(409, "live.not_recording") from None

    @app.get("/api/sessions", tags=["live"])
    def get_sessions() -> list[m.SessionInfo]:
        return [m.SessionInfo(**s) for s in sessions.list_sessions()]

    @app.delete("/api/sessions/{session}", tags=["live"], status_code=204)
    def delete_session(session: str) -> Response:
        """Deletes video, measurements and self-reports for good."""
        if (live.recording or {}).get("id") == session:
            raise ApiError(409, "session.active")
        try:
            service.delete_session(session)
        except PermissionError:
            raise ApiError(409, "session.busy") from None
        except (ValueError, FileNotFoundError):
            raise ApiError(404, "session.unknown") from None
        return Response(status_code=204)

    @app.get("/api/live/protocol", tags=["live"], include_in_schema=True)
    def get_protocol() -> dict[str, m.LiveCommand | m.LiveReply | None]:
        """Documentation only: puts the WebSocket messages into the schema."""
        return {"command": None, "reply": None}

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket) -> None:
        if not same_origin(ws.headers.get("origin")):
            await ws.close(code=1008)
            return
        await live_ws.serve(ws, live)

    # -------------------------------------------------------------- frontend
    @app.get("/api/{rest:path}", include_in_schema=False)
    def unknown_api(rest: str) -> Response:
        return JSONResponse({"detail": "not found"}, status_code=404)

    @app.get("/{path:path}", include_in_schema=False)
    def page(path: str) -> Response:
        """Built files; every other address is a page of the single-page app."""
        index = pages / "index.html"
        if not index.is_file():
            return Response("The user interface has not been built yet. Run `npm install` and `npm run build` in frontend/.\n"
                            "The API is documented at /docs.\n", status_code=503, media_type="text/plain")
        target = (pages / path).resolve()
        if path and pages in target.parents and target.is_file():
            cache = "public, max-age=31536000, immutable" if path.startswith("assets/") else "no-cache"
            return FileResponse(target, headers={"Cache-Control": cache})
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return app


__all__ = ["create_app", "same_origin"]
