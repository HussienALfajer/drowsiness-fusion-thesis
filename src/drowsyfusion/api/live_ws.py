"""The live view over one WebSocket.

Server -> viewer, binary: 4 bytes big-endian length n, n bytes JSON
(`LiveMessage`), then the JPEG of the mirrored frame (possibly empty).
Server -> viewer, text: `LiveReply`, the answer to a command.
Viewer -> server, text: `LiveCommand`.

Latest frame wins: a viewer is sent the newest state whenever it has taken
the previous one. A slow viewer sees fewer frames, never old ones.
"""
from __future__ import annotations

import asyncio
import struct
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from blinkdetect.i18n import MESSAGES as BASELINE_MESSAGES

from drowsyfusion.api import models as m
from drowsyfusion.api import service
from drowsyfusion.api.service import ApiError, message
from drowsyfusion.live import LiveEngine, LiveSource, LiveUpdate, Tick
from drowsyfusion.sessions import PARTICIPANT, SessionWriter


def _r(v: float | None, digits: int = 4) -> float | None:
    return None if v is None or v != v else round(float(v), digits)


def tick_model(tick: Tick) -> m.LiveTick:
    return m.LiveTick(
        number=tick.number, t=round(tick.t, 3), values={k: _r(v) for k, v in tick.values.items()},
        coverage={k: round(v, 4) for k, v in tick.coverage.items()}, baseline_index=_r(tick.baseline_index), baseline_level=tick.baseline_level,
        fusers=[m.LiveFuserOutput(name=n, index=_r(o.index), level=o.level, confidence=round(o.confidence, 4), override=o.override,
                                  contributions={k: round(v, 3) for k, v in o.contributions.items()}) for n, o in tick.outputs.items()])


def update_model(u: LiveUpdate, overlay: str) -> m.LiveMessage:
    metrics = None
    if u.metrics is not None:
        x = u.metrics
        text = message(x.status_key, x.status_params) if x.status_key in BASELINE_MESSAGES else None
        metrics = m.LiveMetrics(
            face=x.face_detected, face_count=x.face_count, frame_valid=x.frame_valid, openness=_r(x.openness), ear=_r(x.ear_mean), mar=_r(x.mar),
            pitch=_r(x.dpitch, 2), yaw=_r(x.dyaw, 2), eye_state=x.eye_state.name, posture=x.posture.name, perclos=_r(x.perclos.percent, 2),
            perclos_validity=round(float(x.perclos.validity), 3), blink_count=x.blink_count, long_closure_count=x.long_closure_count,
            yawn_count=x.yawn_count, head_drop_count=x.head_drop_count, blinks_per_minute=round(float(x.blinks_per_minute), 2),
            long_closure_warning=x.long_closure_warning, calibrated=x.calibrated, calibrating=x.calibrating,
            calibration_phase=None if x.calibration_phase is None else x.calibration_phase.name,
            calibration_progress=round(float(x.calibration_phase_progress if x.calibration_phase else x.calibration_progress), 3),
            message_de=text.message_de if text else None, message_en=text.message_en if text else None)
    return m.LiveMessage(
        seq=u.seq, state=u.state, source=u.source, width=u.size[0] if u.size else None, height=u.size[1] if u.size else None, fps=round(u.fps, 1),
        overlay=overlay, metrics=metrics, tick=tick_model(u.tick) if u.tick else None,
        events=[m.LiveEventModel(id=e.id, t=round(e.t, 3), kind=e.kind, duration_ms=_r(e.duration_ms, 1), value=e.value) for e in u.events],
        recording=m.LiveRecording(**u.recording) if u.recording else None, unavailable=list(u.unavailable),
        error=message(u.error, u.error_params) if u.error else None)


def packet(u: LiveUpdate, overlay: str) -> bytes:
    head = update_model(u, overlay).model_dump_json().encode("utf-8")
    return struct.pack(">I", len(head)) + head + (u.jpeg or b"")


def execute(engine: LiveEngine, command: m.LiveCommand) -> None:
    """Carry out one command; raises `ApiError` with an explanation."""
    if command.action == "start":
        if command.camera is not None:
            engine.start(LiveSource("camera", index=command.camera, label=f"camera:{command.camera}"))
        elif command.dataset and command.recording:
            r = service.find(command.dataset, command.recording)
            if not r.video.is_file():
                raise ApiError(404, "recording.no_video", name=r.id)
            engine.start(LiveSource("file", path=r.video, label=r.id))
        else:
            raise ApiError(422, "live.source")
    elif command.action == "stop":
        engine.stop()
    elif command.action == "calibrate":
        if not engine.running:
            raise ApiError(409, "live.not_running")
        engine.calibrate()
    elif command.action == "overlay":
        engine.set_overlay(command.overlay or "none")
    elif command.action == "fusers":
        configs = [c.config() for c in command.fusers or []]
        for c in configs:
            service.check_fuser(c)
        try:
            engine.set_fusers(configs)
        except ValueError as e:
            raise ApiError(422, "fuser.invalid", detail=str(e)) from None
    elif command.action == "record":
        if not engine.running:
            raise ApiError(409, "live.not_running")
        if engine.recording:
            raise ApiError(409, "live.recording")
        if not command.consent:
            raise ApiError(422, "live.consent")
        if not PARTICIPANT.fullmatch(command.participant or ""):
            raise ApiError(422, "live.participant")
        session = SessionWriter(command.participant or "", video=command.video, source=engine.latest.source or "", note=command.note,
                                kss_interval_min=command.kss_interval_min, study=command.study)
        try:
            engine.start_recording(session)
        except RuntimeError:
            session.discard()
            raise
    elif command.action == "stop_recording":
        if engine.stop_recording() is None:
            raise ApiError(409, "live.not_recording")


async def serve(ws: WebSocket, engine: LiveEngine) -> None:
    await ws.accept()
    loop = asyncio.get_running_loop()
    fresh = asyncio.Event()
    fresh.set()
    unsubscribe = engine.subscribe(lambda: loop.call_soon_threadsafe(fresh.set))

    async def send() -> None:
        while True:
            await fresh.wait()
            fresh.clear()
            await ws.send_bytes(packet(engine.latest, engine.overlay))

    async def receive() -> None:
        while True:
            text = await ws.receive_text()
            action = "?"
            try:
                command = m.LiveCommand.model_validate_json(text)
                action = command.action
                await run_in_threadpool(execute, engine, command)
                reply = m.LiveReply(type="ok", action=action)
            except ApiError as e:
                reply = m.LiveReply(type="error", action=action, error=e.detail)
            except ValidationError as e:
                first: Any = e.errors()[0]
                where = ".".join(map(str, first["loc"]))
                reply = m.LiveReply(type="error", action=action, error=message("live.command", {"detail": f"{where}: {first['msg']}"}))
            except OSError as e:
                reply = m.LiveReply(type="error", action=action, error=message("session.not_saved", {"detail": str(e)}))
            except RuntimeError as e:
                reply = m.LiveReply(type="error", action=action, error=message("live.failed", {"detail": str(e)}))
            await ws.send_text(reply.model_dump_json())
            fresh.set()

    tasks = [asyncio.create_task(send()), asyncio.create_task(receive())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            error = task.exception()
            if error is not None and not isinstance(error, (WebSocketDisconnect, RuntimeError)):
                raise error
    finally:
        unsubscribe()
        for task in tasks:
            task.cancel()
        # not gather(): cancelled while waiting, it raises a new CancelledError
        # that the cancel scope of the server does not recognise as its own
        await asyncio.wait(tasks)
        for task in tasks:
            if not task.cancelled():
                task.exception()  # marks it as seen
