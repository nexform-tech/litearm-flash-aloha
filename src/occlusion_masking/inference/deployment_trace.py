"""Append versioned deployment events without writing files on the control loop."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic_ns
from typing import TYPE_CHECKING, Iterable
from uuid import uuid4

if TYPE_CHECKING:
    from ..control.action_chunks import ChunkDiscard

SCHEMA_VERSION = 1
MANIFEST = "run.json"
EVENTS = "events.jsonl"
STATUS = "status.json"


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


class TraceRecorder:
    """Record JSON-compatible event snapshots to one new run directory.

    Payloads are owned by the caller until record() returns. Pass fresh lists
    for arrays that the control loop will update later.
    """

    def __init__(self, directory: Path, metadata: dict, *, capacity: int = 2048):
        if capacity < 1:
            raise ValueError("trace queue capacity must be positive")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self._queue: Queue[dict] = Queue(maxsize=capacity)
        self._origin = monotonic_ns()
        self._lock = Lock()
        self._stopping = Event()
        self._seq = self._written = 0
        self._error: str | None = None
        self._status: dict | None = None
        write_json(self.directory / MANIFEST, {
            **metadata, "schema_version": SCHEMA_VERSION, "run_id": uuid4().hex, "clock": "local_monotonic_ns",
        })
        self._events = (self.directory / EVENTS).open("x", encoding="utf-8", newline="\n")
        self._worker = Thread(target=self._write_events, name="deployment-trace", daemon=True)
        self._worker.start()

    def now_ns(self) -> int:
        return monotonic_ns() - self._origin

    def record(self, event_type: str, *, t_ns: int | None = None, **payload) -> bool:
        stamp = self.now_ns() if t_ns is None else t_ns
        with self._lock:
            if self._stopping.is_set():
                return False
            self._seq += 1
            if self._error is None:
                try:
                    self._queue.put_nowait({
                        "seq": self._seq, "t_ns": stamp, "type": event_type, "data": payload,
                    })
                    return True
                except Full:
                    pass
            return False

    def record_discards(self, episode_id: str, discards: Iterable[ChunkDiscard]) -> None:
        for discarded in discards:
            self.record("chunk_discarded", episode_id=episode_id, **asdict(discarded))

    def _write_events(self) -> None:
        try:
            with self._events as stream:
                while not self._stopping.is_set() or not self._queue.empty():
                    try:
                        event = self._queue.get(timeout=0.1)
                    except Empty:
                        continue
                    stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
                    stream.flush()
                    self._written += 1
        except (OSError, TypeError, ValueError) as error:
            with self._lock:
                self._error = f"{type(error).__name__}: {error}"

    def close(self) -> dict:
        if self._status is not None:
            return self._status
        with self._lock:
            self._stopping.set()
        self._worker.join(timeout=5)
        with self._lock:
            error = "trace writer did not finish draining" if self._worker.is_alive() else self._error
            self._status = {
                "complete": error is None and self._seq == self._written,
                "events_attempted": self._seq, "events_written": self._written,
                "events_dropped": self._seq - self._written, "writer_error": error,
            }
        write_json(self.directory / STATUS, self._status)
        return self._status

    def __enter__(self) -> TraceRecorder:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
