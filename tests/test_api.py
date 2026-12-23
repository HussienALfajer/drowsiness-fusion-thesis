"""PLAN-06: every endpoint, its error cases, and the live engine on a recorded
clip. No test opens a camera."""
from __future__ import annotations

import json
import struct
import sys
import threading
import time

import cv2
import numpy as np
import pandas as pd
import pytest
from conftest import VIDEOS
from fastapi.testclient import TestClient

from drowsyfusion import sessions
from drowsyfusion.api import create_app, service
from drowsyfusion.datasets import BASELINE_ROOT, iter_recordings
from drowsyfusion.extract import cache_path, load_cache
from drowsyfusion.fusion.base import batch_from_cache
from drowsyfusion.fusion.registry import build_fuser
from drowsyfusion.live import LiveEngine, LiveSource, OnlineFeatures
from drowsyfusion.windows import CORE_FEATURES

CLIP = "seq_E_combined"


@pytest.fixture(scope="module")
def recording():
    if not VIDEOS:
        pytest.skip("baseline videos not present")
    r = next(iter_recordings("baseline", [CLIP]))
    if not cache_path(r).is_file():
        pytest.skip("feature cache missing; run `python -m drowsyfusion extract`")
    return r


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(sessions, "SESSIONS_ROOT", tmp_path / "sessions")
    monkeypatch.setattr(service, "PREVIEWS", tmp_path / "preview")
    return tmp_path


@pytest.fixture()
def client(root, recording):
    with TestClient(create_app(dist=root / "dist")) as c:
        yield c


def code(response) -> str:
    detail = response.json()["detail"]
    assert detail["message_de"] and detail["message_en"] and "{" not in detail["message_de"]
    return detail["code"]


# --------------------------------------------------------------- recordings
def test_datasets_and_recordings(client) -> None:
    found = {d["name"]: d for d in client.get("/api/datasets").json()}
    assert found["baseline"]["recordings"] == 25 and found["baseline"]["label_kind"] == "staged"
    assert found["own"]["recordings"] == 0
    recs = client.get("/api/recordings").json()
    clip = next(r for r in recs if r["id"] == CLIP)
    assert clip["scenario"] == "combined" and clip["cached"] and clip["has_truth"] and clip["duration_s"] > 100
    assert code(client.get("/api/recordings?dataset=x")) == "dataset.unknown"


def test_series_is_downsampled_and_keeps_blinks(client, recording) -> None:
    cache = load_cache(recording)
    s = client.get(f"/api/recordings/{CLIP}/series?fields=ear_mean,mar,f_perclos,f_yawn&step=0.5").json()
    n = len(s["t"])
    assert set(s["fields"]) == {"ear_mean", "mar", "f_perclos", "f_yawn"}
    assert all(len(v) == n for v in s["fields"].values()) and len(s["in_segment"]) == n < len(cache) / 10
    assert min(v for v in s["fields"]["ear_mean"] if v is not None) == pytest.approx(cache["ear_mean"].min(), abs=1e-4)
    assert code(client.get(f"/api/recordings/{CLIP}/series?fields=nose")) == "field.unknown"
    assert code(client.get("/api/recordings/nope/series")) == "recording.unknown"
    assert client.get(f"/api/recordings/{CLIP}/series?step=0").status_code == 422
    assert client.get("/api/recordings/..%2F..%2Fsecret/series").status_code == 404


def test_truth_separates_missing_annotation_from_no_event(client) -> None:
    t = client.get(f"/api/recordings/{CLIP}/truth").json()
    assert {"blink", "yawn", "long_closure", "head_drop"} == set(t["annotated"])
    assert t["blinks"] and t["intervals"] and any(d["kind"] == "long_closure" for d in t["detected"])
    assert t["kss"] == []


def test_video_is_converted_once_and_seekable(client, recording, root, monkeypatch) -> None:
    short = root / "short.mp4"
    writer = cv2.VideoWriter(str(short), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for i in range(30):
        writer.write(np.full((240, 320, 3), i * 8, np.uint8))
    writer.release()
    import dataclasses
    monkeypatch.setattr(service, "find", lambda d, r: dataclasses.replace(recording, video=short))
    full = client.get(f"/api/recordings/{CLIP}/video")
    if full.status_code == 500:
        pytest.skip("no H.264 encoder on this system")
    assert full.headers["content-type"] == "video/mp4" and "content-encoding" not in full.headers
    part = client.get(f"/api/recordings/{CLIP}/video", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    assert len(list((root / "preview").rglob("*.mp4"))) == 1


# ------------------------------------------------------------------- fusion
def test_fusers_catalogue(client) -> None:
    data = client.get("/api/fusers").json()
    assert [f["type"] for f in data["fusers"] if f["available"]] == ["linear", "power", "decorrelated", "fuzzy", "bayes", "evidential"]
    assert [f["name"] for f in data["features"]] == list(CORE_FEATURES)
    assert sum(f["weight"] for f in data["features"]) == pytest.approx(100)


def test_linear_fuse_returns_the_baseline_index(client, recording) -> None:
    body = client.post("/api/fuse", json={"recording": CLIP, "fuser": {"type": "linear"}, "step_s": 0.5}).json()
    cache = load_cache(recording)
    k = np.searchsorted(cache["t"].to_numpy(), np.array(body["t"]) - 1e-3)
    truth = cache["baseline_index"].to_numpy(float)[k]
    mine = np.array([np.nan if v is None else v for v in body["result"]["index"]])
    assert np.array_equal(np.isnan(truth), np.isnan(mine)) and np.nanmax(np.abs(truth - mine)) < 1e-3
    assert body["result"]["index"] == body["baseline"]["index"]
    assert body["summary"]["mean_abs_difference"] == 0 and body["monotone"]
    i = int(np.flatnonzero(np.isfinite(mine))[0])
    assert sum(v[i] for v in body["result"]["contributions"].values()) == pytest.approx(mine[i], abs=0.02)


def test_fuse_is_fast_enough_for_sliders(client) -> None:
    def post(fuser, windows=None):
        r = client.post("/api/fuse", json={"recording": CLIP, "fuser": fuser, "windows": windows or {}})
        assert r.status_code == 200, r.text
        return r.json()
    post({"type": "linear"})
    took = min(post({"type": "power", "params": {"p": p}}, {"yawn_s": 100})["elapsed_ms"] for p in (2, 3, 4))
    assert took < 300
    fitted = post({"type": "decorrelated", "normaliser": {"kind": "zscore"}, "smoothing": {"kind": "ema", "seconds": 5}})
    assert fitted["fitted_on"] == 24 and fitted["summary"]["mean_abs_difference"] > 0


@pytest.mark.parametrize("fuser,windows,expected", [
    ({"type": "magic"}, {}, "fuser.invalid"),
    ({"type": "logistic"}, {}, "fuser.needs_labels"),
    ({"type": "linear", "params": {"p": 2}}, {}, "fuser.invalid"),
    ({"type": "linear", "weights": {"perclos": 0}}, {}, "fuser.invalid"),
    ({"type": "linear"}, {"nose_s": 3}, "fuser.invalid"),
    ({"type": "linear"}, {"yawn_s": -3}, "fuser.invalid"),
    ({"type": "linear", "levels": {"yellow_from": 80, "red_from": 60}}, {}, "fuser.invalid"),
    ({"type": "linear", "colour": "red"}, {}, "fuser.invalid"),
])
def test_fuse_explains_bad_settings(client, fuser, windows, expected) -> None:
    r = client.post("/api/fuse", json={"recording": CLIP, "fuser": fuser, "windows": windows})
    assert r.status_code in (409, 422) and code(r) == expected


# -------------------------------------------------------------- experiments
def test_experiments_and_results(client) -> None:
    listed = {e["id"]: e for e in client.get("/api/experiments").json()}
    assert listed["04_subsets"]["status"] == "done" and "subset_ranking" in listed["04_subsets"]["figures"]
    r = client.get("/api/experiments/04_subsets/results").json()
    table = next(t for t in r["tables"] if t["name"] == "subsets")
    assert len(table["rows"]) == 378 and table["columns"][0] == "rule" and r["findings"]
    assert client.get("/api/experiments/04_subsets/figures/subset_ranking.png").headers["content-type"] == "image/png"
    assert code(client.get("/api/experiments/04_subsets/figures/none.png")) == "experiment.no_figure"
    assert client.get("/api/experiments/04_subsets/figures/run.json").status_code == 404
    assert code(client.get("/api/experiments/nope/results")) == "experiment.unknown"


def test_changed_config_counts_as_outdated(root, monkeypatch) -> None:
    config = json.loads((service.EXPERIMENTS / "04_subsets.json").read_text(encoding="utf-8"))
    config["top"] = 3
    (root / "x").mkdir()
    (root / "x" / "04_subsets.json").write_text(json.dumps(config), encoding="utf-8")
    config["output"] = "thesis/generated/none"
    (root / "x" / "new.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(service, "EXPERIMENTS", root / "x")
    assert {e.id: e.status for e in service.experiments()} == {"04_subsets": "outdated", "new": "missing"}
    with pytest.raises(service.ApiError) as e:
        service.results("new")
    assert e.value.detail.code == "experiment.no_results"


def test_run_streams_progress(client, monkeypatch) -> None:
    script = "import time\nprint('half', flush=True)\ntime.sleep(1)\nprint('ready ä')"
    monkeypatch.setattr(service.Jobs, "command", lambda self, path: [sys.executable, "-X", "utf8", "-c", script])
    job = client.post("/api/experiments/04_subsets/run")
    assert job.status_code == 202 and job.json()["state"] == "running"
    assert code(client.post("/api/experiments/04_subsets/run")) == "job.busy"
    text = client.get(f"/api/jobs/{job.json()['id']}/events").text
    assert text.index('"half"') < text.index('"ready ä"') < text.index('event: end\ndata: "done"')
    assert client.get("/api/jobs/current").json()["state"] == "done"
    assert code(client.get("/api/jobs/none/events")) == "job.unknown"
    assert code(client.post("/api/experiments/none/run")) == "experiment.unknown"


def test_evaluation_summary(client) -> None:
    e = client.get("/api/evaluation/summary").json()
    assert e["available"] and len(e["systems"]["rows"]) == 12 and e["criteria"]["rows"]


# ----------------------------------------------------------------- security
def test_foreign_pages_cannot_open_the_cameras(client) -> None:
    assert client.get("/api/live/cameras").status_code in (404, 405)
    assert client.post("/api/live/cameras", headers={"origin": "https://example.org"}).status_code == 403


def test_foreign_pages_are_refused(client) -> None:
    evil = {"Origin": "https://example.com"}
    assert client.post("/api/live/kss", json={"value": 3}, headers=evil).status_code == 403
    assert client.delete("/api/sessions/x", headers=evil).status_code == 403
    assert client.get("/api/datasets", headers={"Host": "attacker.test"}).status_code == 400
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/live", headers=evil) as ws:
            ws.receive_bytes()
    assert client.post("/api/live/kss", json={"value": 3}, headers={"Origin": "http://localhost:5173"}).status_code == 409


def test_pages(client, root) -> None:
    assert client.get("/").status_code == 503 and "npm run build" in client.get("/").text
    (root / "dist" / "assets").mkdir(parents=True)
    (root / "dist" / "index.html").write_text("<p>app</p>")
    (root / "dist" / "assets" / "a.js").write_text("1")
    (root / "secret.txt").write_text("no")
    assert client.get("/lab").text == "<p>app</p>" and client.get("/assets/a.js").text == "1"
    assert "no" != client.get("/..%2Fsecret.txt").text
    assert client.get("/api/nothing").status_code == 404


# --------------------------------------------------------------------- live
def test_online_features_equal_the_offline_cache(recording) -> None:
    cache = load_cache(recording)
    online, fuser = OnlineFeatures(), build_fuser({"type": "linear"})
    offline = batch_from_cache(cache, step_s=None)
    reference = fuser.run(offline)
    checked = 0
    for i, row in enumerate(cache.to_dict("records")):
        online.add(row)
        if i % 211 == 0:
            b = online.current()
            assert np.array_equal(b.values[0], offline.values[i], equal_nan=True) and np.array_equal(b.coverage[0], offline.coverage[i])
            assert b.valid_time[0] == offline.valid_time[i] and b.in_segment[0] == offline.in_segment[i]
            out = fuser.run(b)
            assert np.array_equal(out.index[0], reference.index[i], equal_nan=True)
            checked += np.isfinite(out.index[0])
    assert checked > 3


def test_buffer_is_cut_without_changing_the_features(recording, monkeypatch) -> None:
    from drowsyfusion import live
    from drowsyfusion.windows import WindowSpec
    spec = WindowSpec(**{k: 20.0 for k in vars(WindowSpec.baseline())})
    cache = load_cache(recording)
    full = OnlineFeatures(spec)
    rows = cache.to_dict("records")
    for row in rows:
        full.add(row)
    monkeypatch.setattr(live, "HISTORY_S", 60.0)
    short = OnlineFeatures(spec)
    for row in rows:
        short.add(row)
    a, b = full.current(), short.current()
    assert len(short._rows) < len(full._rows)
    assert np.allclose(a.values, b.values, equal_nan=True) and np.allclose(a.coverage, b.coverage)


def read(ws) -> tuple[dict, bytes] | dict:
    m = ws.receive()
    if m.get("text") is not None:
        return json.loads(m["text"])
    data = m["bytes"]
    n = struct.unpack(">I", data[:4])[0]
    return json.loads(data[4:4 + n]), data[4 + n:]


def until(ws, condition, limit_s: float = 60):
    end = time.time() + limit_s
    while time.time() < end:
        got = read(ws)
        if condition(got):
            return got
    raise AssertionError("condition not met in time")


def is_update(got, **wanted) -> bool:
    return isinstance(got, tuple) and all(got[0][k] == v for k, v in wanted.items())


@pytest.fixture()
def clip(root):
    """The first 20 s of a baseline clip, so that the live test stays short."""
    source = cv2.VideoCapture(str(BASELINE_ROOT / "recordings" / f"{CLIP}.mp4"))
    if not source.isOpened():
        pytest.skip("baseline recordings missing")
    path = root / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), source.get(cv2.CAP_PROP_FPS), (640, 480))
    for _ in range(600):
        writer.write(source.read()[1])
    writer.release()
    return path


def test_websocket_on_a_recorded_file(root, clip) -> None:
    engine = LiveEngine(references=service.references)
    with TestClient(create_app(engine, root / "dist")) as client, client.websocket_connect("/ws/live") as ws:
        assert is_update(read(ws), state="idle")

        def send(**command):
            ws.send_text(json.dumps(command))
            return until(ws, lambda g: isinstance(g, dict))
        assert send(action="record", participant="T1", consent=True)["error"]["code"] == "live.not_running"
        assert send(action="start")["error"]["code"] == "live.source"
        assert send(action="start", dataset="baseline", recording="nope")["error"]["code"] == "recording.unknown"
        assert send(action="dance")["error"]["code"] == "live.command"
        ws.send_text("not json")
        assert until(ws, lambda g: isinstance(g, dict))["error"]["code"] == "live.command"
        assert send(action="fusers", fusers=[{"type": "logistic"}])["error"]["code"] == "fuser.needs_labels"
        assert send(action="fusers", fusers=[{"type": "linear"}, {"type": "linear"}])["error"]["code"] == "fuser.invalid"
        assert send(action="fusers", fusers=[{"type": "linear"}, {"type": "decorrelated"}])["type"] == "ok"

        engine.start(LiveSource("file", path=clip, label="clip", speed=2.0))
        head, jpeg = until(ws, lambda g: is_update(g, state="running") and g[0]["tick"])
        assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape == (480, 640, 3)
        assert head["metrics"]["face"] and head["metrics"]["calibrating"] and head["metrics"]["message_de"]
        assert [f["name"] for f in head["tick"]["fusers"]] == ["linear", "decorrelated"]
        assert send(action="overlay", overlay="mesh")["type"] == "ok"

        assert send(action="record", participant="T1")["error"]["code"] == "live.consent"
        assert send(action="record", participant="../x", consent=True)["error"]["code"] == "live.participant"
        assert send(action="record", participant="T1", consent=True, study=True, kss_interval_min=5)["type"] == "ok"
        assert send(action="record", participant="T1", consent=True)["error"]["code"] == "live.recording"
        head, _ = until(ws, lambda g: is_update(g) and g[0]["recording"] and g[0]["recording"]["seconds"] > 2)
        session = head["recording"]["id"]
        assert code(client.delete(f"/api/sessions/{session}")) == "session.active"
        assert client.post("/api/live/kss", json={"value": 7}).status_code == 201
        assert client.post("/api/live/kss", json={"value": 10}).status_code == 422
        head, _ = until(ws, lambda g: is_update(g) and any(e["kind"] == "kss" for e in g[0]["events"]))
        assert head["recording"]["kss"] == 1

        head, _ = until(ws, lambda g: is_update(g, state="ended"))
        assert head["recording"] is None or until(ws, lambda g: is_update(g, recording=None))
        status = client.get("/api/live/status").json()
        assert len(status["history"]) > 20 and [f["type"] for f in status["fusers"]] == ["linear", "decorrelated"]

        info = client.get("/api/sessions").json()[0]
        assert info["id"] == session and info["kss"][0]["value"] == 7 and info["ended_at"] and info["study"]
        own = client.get("/api/recordings?dataset=own").json()[0]
        assert own["id"] == session and own["subject"] == "T1" and own["cached"] and own["has_video"]
        assert client.get(f"/api/recordings/{session}/truth?dataset=own").json()["kss"][0]["value"] == 7
        cache = pd.read_parquet(root / "sessions" / session / "cache.parquet")
        assert cache["t"].iloc[0] == 0 and len(cache) == info["frames"]
        video = cv2.VideoCapture(str(root / "sessions" / session / "video.mp4"))
        assert video.get(cv2.CAP_PROP_FRAME_COUNT) / video.get(cv2.CAP_PROP_FPS) == pytest.approx(info["duration_s"], abs=0.2)
        video.release()
        fused = client.post("/api/fuse", json={"dataset": "own", "recording": session, "fuser": {"type": "linear"}})
        assert fused.status_code == 200
        assert client.delete(f"/api/sessions/{session}").status_code == 204
        assert not (root / "sessions" / session).exists()
        assert client.delete(f"/api/sessions/{session}").status_code == 404


def test_missing_file_becomes_a_readable_error(root) -> None:
    engine = LiveEngine()
    engine.start(LiveSource("file", path=root / "none.mp4", label="none"))
    engine._thread.join(20)
    assert engine.latest.state == "error" and engine.latest.error == "camera.file_missing"
    engine.stop()
    with pytest.raises(RuntimeError):
        engine.add_kss(3)


def test_unfinished_sessions_are_recovered(root) -> None:
    w = sessions.SessionWriter("P7", video=False, source="clip")
    row = {"t": 5.0, "closure_start": np.nan, "closure_stop": np.nan, "yawn_start": np.nan, "head_drop_start": np.nan, "x": 1}
    for i in range(sessions.PART_ROWS + 5):  # the last 5 rows are lost in the crash
        w.write(row | {"t": 5.0 + i / 30}, None)
    w.add_kss(10.0, 4)
    assert not list(iter_recordings("own"))
    assert sessions.recover() == [], "a session that is still being written must stay untouched"
    w._release()  # the system does this when the process dies
    assert sessions.recover() == [w.id]
    r = next(iter_recordings("own"))
    assert len(load_cache(r)) == sessions.PART_ROWS and sessions.kss_reports(r)[0]["t"] == 5.0
    assert sessions.recover() == [] and not list(w.path.glob("part-*"))
    with pytest.raises(ValueError):
        sessions.SessionWriter("Max Mustermann", video=False, source="")
    with pytest.raises(ValueError):
        sessions.delete_session("..")


ROW = {"t": 0.0, "closure_start": np.nan, "closure_stop": np.nan, "yawn_start": np.nan, "head_drop_start": np.nan}


def test_a_damaged_part_costs_only_itself(root) -> None:
    w = sessions.SessionWriter("P8", video=False, source="clip")
    for i in range(2 * sessions.PART_ROWS):
        w.write(ROW | {"t": i / 30}, None)
    w._release()
    (w.path / "part-00002.parquet").write_bytes(b"PAR1 cut off")
    broken = root / "sessions" / "20260101-000000-P9"
    broken.mkdir()
    (broken / "session.json").write_text('{"ended_at": null}')
    assert sessions.recover() == [w.id]
    assert len(load_cache(next(iter_recordings("own", [w.id])))) == sessions.PART_ROWS
    assert (w.path / "damaged-part-00002.parquet").is_file()


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows keeps open files")
def test_deleting_an_open_video_can_be_repeated(root) -> None:
    w = sessions.SessionWriter("P1", video=False, source="clip")
    w.write(ROW, None)
    w.finish()
    (w.path / "video.mp4").write_bytes(b"x")
    copy = root / "preview" / "own" / f"{w.id}-abc.mp4"
    copy.parent.mkdir(parents=True)
    copy.write_bytes(b"x")
    with (w.path / "video.mp4").open("rb"), pytest.raises(PermissionError):
        service.delete_session(w.id)
    assert [s["id"] for s in sessions.list_sessions()] == [w.id]
    service.delete_session(w.id)
    assert not w.path.exists() and not copy.exists()


def test_live_measurements_are_never_extracted_again(root) -> None:
    from drowsyfusion.extract import extract
    w = sessions.SessionWriter("P1", video=False, source="clip")
    w.write(ROW, None)
    w.finish()
    assert extract(next(iter_recordings("own", [w.id])), force=True).skipped


def test_live_runs_without_reference_recordings(root, clip) -> None:
    engine = LiveEngine(references=lambda: [])
    engine.start(LiveSource("file", path=clip, label="clip", speed=0))
    engine._thread.join(60)
    assert engine.latest.state == "ended" and engine.latest.unavailable == ("decorrelated",)
    assert len(engine.latest.tick.outputs) == 5


def test_overlapping_starts_leave_one_thread(root, clip) -> None:
    engine = LiveEngine(references=lambda: [])
    source = LiveSource("file", path=clip, label="clip", speed=1.0)
    engine.start(source)
    calls = [threading.Thread(target=engine.start, args=(source,)) for _ in range(3)]
    for c in calls:
        c.start()
    for c in calls:
        c.join(60)
    assert sum(t.name == "live" for t in threading.enumerate()) == 1
    engine.stop()
    assert not any(t.name == "live" for t in threading.enumerate())


def test_a_failed_save_is_reported(root, clip, monkeypatch) -> None:
    def full(*_a, **_k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(sessions, "_complete", full)
    engine = LiveEngine(references=lambda: [])
    engine.start(LiveSource("file", path=clip, label="clip", speed=0))
    engine.start_recording(sessions.SessionWriter("P1", video=False, source="clip"))
    engine._thread.join(60)
    assert engine.latest.state == "error" and engine.latest.error == "session.not_saved" and engine.latest.recording is None


def test_personal_normalisation_needs_the_same_person(client, recording) -> None:
    w = sessions.SessionWriter("P2", video=False, source="clip")
    for row in load_cache(recording).head(300).to_dict("records"):
        w.write(row, None)
    w.finish()
    body = {"dataset": "own", "recording": w.id, "fuser": {"type": "linear", "normaliser": {"kind": "zscore"}}}
    assert code(client.post("/api/fuse", json=body)) == "fuser.other_person"
