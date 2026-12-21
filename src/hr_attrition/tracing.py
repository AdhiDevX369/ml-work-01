"""Append-only traces. A row stores timings and decisions, never a raw employee record."""

from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

BANNED = {"payload", "features", "employee", "records", "body", "frame"}
PREDICT_LIMIT = 2_000_000


def new_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_under(root: Path, relative: str, suffix: str) -> Path:
    if not isinstance(relative, str) or not relative or relative.startswith(("/", "\\")):
        raise RuntimeError("path is not allowed")
    parts = Path(relative).parts
    if ".." in parts or any(part.startswith("/") for part in parts):
        raise RuntimeError("path is not allowed")
    base = root.resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise RuntimeError("path is not allowed")
    if suffix and path.suffix != suffix:
        raise RuntimeError("file type is not allowed")
    return path


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class Tracer:
    def __init__(self, path: Path, run_id: str, rotate_bytes: int | None = None):
        self.path = path
        self.run_id = run_id
        self.rotate_bytes = rotate_bytes
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, kind: str, **fields) -> None:
        if set(fields) & BANNED:
            raise RuntimeError("trace cannot store raw inputs")
        clean = {"ts": _now(), "run_id": self.run_id, "event": kind}
        for key, value in fields.items():
            clean[key] = _plain(key, value)
        line = json.dumps(clean, separators=(",", ":")) + "\n"
        if len(line) > 2000:
            raise RuntimeError("trace row is too large")
        data = line.encode("utf-8")
        with self._lock:
            self._rotate()
            with self.path.open("ab") as handle:
                handle.write(data)

    @contextmanager
    def span(self, name: str, **fields):
        started = time.perf_counter()
        try:
            yield
        except Exception:
            self.event("span", name=name, ok=False, duration_ms=_ms(started), **fields)
            raise
        else:
            self.event("span", name=name, ok=True, duration_ms=_ms(started), **fields)

    def _rotate(self) -> None:
        if not self.rotate_bytes or not self.path.exists():
            return
        if self.path.stat().st_size < self.rotate_bytes:
            return
        backup = self.path.with_name(self.path.stem + ".1" + self.path.suffix)
        if backup.exists():
            backup.unlink()
        self.path.replace(backup)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)


def _plain(key: str, value):
    if not isinstance(key, str) or not key.isidentifier() or len(key) > 40:
        raise RuntimeError("trace field is not allowed")
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RuntimeError("trace value is not allowed")
        return value
    if isinstance(value, str) and len(value) <= 80:
        return value
    raise RuntimeError("trace value is not allowed")
