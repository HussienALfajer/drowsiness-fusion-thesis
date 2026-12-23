"""Own recordings (`data/sessions/<id>/`), the dataset `own`.

A session holds `session.json` (pseudonym, times, KSS self-reports), the
feature cache in the format of `extract` and, if wanted, the video. Nothing
leaves the computer and nothing here is versioned.

Measurements are written in parts while recording, so a crash loses at most
the last part; `recover` completes such a session at the next start. A lock
that the system frees with the process keeps `recover` away from a session
that another running server is still writing.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Any, Mapping

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from blinkdetect.config import Settings

from drowsyfusion.datasets import DATA_ROOT, Recording

log = logging.getLogger(__name__)

SESSIONS_ROOT = DATA_ROOT / "sessions"
PART_ROWS = 900
VIDEO_FPS = 30.0
PARTICIPANT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,15}")
SESSION_ID = re.compile(r"\d{8}-\d{6}-[A-Za-z0-9][A-Za-z0-9_-]{0,15}")


def _lock(path: Path) -> IO[bytes] | None:
    """The open lock file of a session, or None while another writer has it."""
    handle = (path / "writer.lock").open("ab")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


class _Video:
    """H.264 at a constant rate. Frames are repeated or skipped so that the
    time in the video equals the time in the cache."""

    def __init__(self, path: Path, size: tuple[int, int]) -> None:
        self.path, self.written = path, 0
        self._writer = None
        for api, codec in ((cv2.CAP_MSMF, "avc1"), (cv2.CAP_ANY, "mp4v")):
            writer = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*codec), VIDEO_FPS, size)
            if writer.isOpened():
                self._writer, self.codec = writer, codec
                break
            writer.release()
        if self._writer is None:
            raise RuntimeError("no video encoder available")

    def write(self, t: float, image: np.ndarray) -> None:
        due = int(math.floor(t * VIDEO_FPS + 0.5)) + 1
        while self.written < due:
            self._writer.write(image)
            self.written += 1

    def close(self) -> None:
        self._writer.release()


class SessionWriter:
    """Writes one session. `write` runs on the capture thread, `add_kss` on a
    request thread."""

    def __init__(self, participant: str, *, video: bool, source: str, note: str = "", kss_interval_min: float | None = None,
                 study: bool = False, root: Path | None = None, now: datetime | None = None) -> None:
        if not PARTICIPANT.fullmatch(participant):
            raise ValueError("a pseudonym has 1 to 16 letters, digits, '-' or '_'")
        self.started = now or datetime.now().astimezone()
        self.id = f"{self.started:%Y%m%d-%H%M%S}-{participant}"
        self.path = (root or SESSIONS_ROOT) / self.id
        self.path.mkdir(parents=True, exist_ok=False)
        self.info: dict[str, Any] = {
            "id": self.id, "participant": participant, "started_at": self.started.isoformat(timespec="seconds"), "ended_at": None,
            "source": source, "study": study, "kss_interval_min": kss_interval_min, "note": note, "video": None, "duration_s": 0.0,
            "frames": 0, "kss": []}
        self._want_video = video
        self._video: _Video | None = None
        self._rows: list[dict[str, Any]] = []
        self._parts = 0
        self._t0: float | None = None
        self._lock = threading.RLock()
        self._closed = False
        self._owner = _lock(self.path)
        self._save()

    def _save(self) -> None:
        _write_info(self.path, self.info)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"id": self.id, "participant": self.info["participant"], "seconds": self.info["duration_s"], "kss": len(self.info["kss"]),
                    "last_kss_s": self.info["kss"][-1]["t"] if self.info["kss"] else None,
                    "video": self._want_video, "kss_interval_min": self.info["kss_interval_min"], "study": self.info["study"]}

    def write(self, row: Mapping[str, Any], image: np.ndarray | None) -> None:
        with self._lock:
            if self._closed:
                return
            if self._t0 is None:
                self._t0 = float(row["t"])
            shifted = dict(row)
            for key in ("t", "closure_start", "closure_stop", "yawn_start", "head_drop_start"):
                shifted[key] = row[key] - self._t0
            if self._want_video and image is not None:
                if self._video is None:
                    self._video = _Video(self.path / "video.mp4", (image.shape[1], image.shape[0]))
                    self.info["video"] = "video.mp4"
                self._video.write(shifted["t"], image)
            self._rows.append(shifted)
            self.info["duration_s"] = shifted["t"]
            self.info["frames"] += 1
            if len(self._rows) >= PART_ROWS:
                self._flush()

    def _flush(self) -> None:
        if self._rows:
            self._parts += 1
            part = self.path / f"part-{self._parts:05d}.parquet"
            tmp = part.with_suffix(".tmp")
            pd.DataFrame(self._rows).to_parquet(tmp, index=False)
            tmp.replace(part)
            self._rows = []
            self._save()

    def add_kss(self, t: float, value: int) -> None:
        """`t` on the engine's clock; stored relative to the session start."""
        if not 1 <= value <= 9:
            raise ValueError("KSS runs from 1 to 9")
        with self._lock:
            offset = 0.0 if self._t0 is None else max(0.0, t - self._t0)
            self.info["kss"].append({"t": round(offset, 3), "value": int(value), "at": datetime.now().astimezone().isoformat(timespec="seconds")})
            self._save()

    def finish(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._flush()
                if self._video is not None:
                    self._video.close()
                _complete(self.path, self.info)
            finally:  # after a full disk, `recover` can still complete the session
                self._release()

    def _release(self) -> None:
        if self._owner is not None:
            self._owner.close()
            self._owner = None

    def discard(self) -> None:
        """Remove a session that never started."""
        with self._lock:
            self._closed = True
            self._release()
            shutil.rmtree(self.path, ignore_errors=True)


def _complete(path: Path, info: dict[str, Any]) -> None:
    """Join the parts into the cache and mark the session as finished."""
    from drowsyfusion.extract import CACHE_VERSION, META_KEY, settings_hash
    parts, frames = [], []
    for part in sorted(path.glob("part-*.parquet")):
        try:
            frames.append(pd.read_parquet(part))
            parts.append(part)
        except (OSError, pa.ArrowInvalid):  # cut off by a power failure; the other parts are still good
            log.warning("%s: %s cannot be read and is left out", info["id"], part.name)
            part.replace(part.with_name(f"damaged-{part.name}"))
    if frames:
        frame = pd.concat(frames, ignore_index=True)
        info["duration_s"], info["frames"] = float(frame["t"].iloc[-1]), len(frame)
        cfg = Settings.load()
        meta = {"cache_version": CACHE_VERSION, "settings_hash": settings_hash(cfg), "recording": info["id"], "dataset": "own",
                "subject": info["participant"], "scenario": "self_report", "label_kind": "self_report", "live": True,
                "fps": len(frame) / max(1e-9, info["duration_s"]), "settings": cfg.to_dict()}
        table = pa.Table.from_pandas(frame, preserve_index=False)
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), META_KEY: json.dumps(meta)})
        tmp = path / "cache.tmp"
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(path / "cache.parquet")
    info["ended_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    _write_info(path, info)
    # Last, so that a crash in between never leaves fewer rows than were measured.
    for part in parts:
        part.unlink()


def _write_info(path: Path, info: Mapping[str, Any]) -> None:
    tmp = path / "session.tmp"
    tmp.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path / "session.json")


def read_session(path: Path) -> dict[str, Any] | None:
    try:
        info = json.loads((path / "session.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) and {"id", "participant", "ended_at"} <= info.keys() else None


def recover(root: Path | None = None) -> list[str]:
    """Complete sessions that a crash left open. Sessions that are still being
    written are left alone, and one broken session does not hide the others."""
    done = []
    for path in sorted((root or SESSIONS_ROOT).glob("*")):
        info = read_session(path)
        if info is None or info["ended_at"] is not None:
            continue
        owner = _lock(path)
        if owner is None:
            continue
        try:
            _complete(path, info)
            done.append(info["id"])
        except Exception:  # noqa: BLE001 - the server must start; the files stay for the next attempt
            log.exception("session %s cannot be completed", path.name)
        finally:
            owner.close()
    return done


def list_sessions(root: Path | None = None) -> list[dict[str, Any]]:
    found = [read_session(p) for p in sorted((root or SESSIONS_ROOT).glob("*"), reverse=True) if p.is_dir()]
    return [s for s in found if s is not None]


def delete_session(session_id: str, root: Path | None = None) -> None:
    """Remove a session with everything in it (a participant's right).

    The video goes first and `session.json` last: if a file is still open, the
    session stays listed and deleting can be repeated.
    """
    if not SESSION_ID.fullmatch(session_id):
        raise ValueError("not a session id")
    path = (root or SESSIONS_ROOT) / session_id
    if read_session(path) is None:
        raise FileNotFoundError(session_id)
    files = sorted((p for p in path.iterdir()), key=lambda p: (p.name == "session.json", p.suffix != ".mp4"))
    for file in files:
        for wait in (0.1, 0.3, 0.6, 1.0, None):  # the browser may just be closing the video
            try:
                file.unlink()
                break
            except PermissionError:
                if wait is None:
                    raise
                time.sleep(wait)
    path.rmdir()


@dataclass(frozen=True)
class OwnSessions:
    """Finished sessions as a dataset. Their label is the KSS self-report."""

    root: Path | None = None
    name: str = "own"

    def recordings(self) -> list[Recording]:
        root = self.root or SESSIONS_ROOT
        out = []
        for info in reversed(list_sessions(root)):
            if info["ended_at"] is None or not (root / info["id"] / "cache.parquet").is_file():
                continue
            out.append(Recording(id=info["id"], dataset=self.name, subject=info["participant"], video=root / info["id"] / "video.mp4", truth=None,
                                 scenario="self_report", label_kind="self_report", cache=root / info["id"] / "cache.parquet"))
        return out


def kss_reports(recording: Recording) -> list[dict[str, Any]]:
    info = read_session(recording.video.parent) if recording.dataset == "own" else None
    return list(info["kss"]) if info else []


__all__ = ["OwnSessions", "SessionWriter", "delete_session", "kss_reports", "list_sessions", "read_session", "recover"]
