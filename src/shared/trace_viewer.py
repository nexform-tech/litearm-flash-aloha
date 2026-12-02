"""Serve a single local deployment trace for live inspection and replay."""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Event, Thread
from typing import Iterator
from urllib.parse import parse_qs, urlsplit

from .deployment_trace import EVENTS, MANIFEST, SCHEMA_VERSION, STATUS

MAX_EVENT_BYTES = 4 * 1024 * 1024
PAGE_BYTES = 512 * 1024
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/viewer.css": ("viewer.css", "text/css; charset=utf-8"),
    "/viewer.mjs": ("viewer.mjs", "text/javascript; charset=utf-8"),
    "/timeline.mjs": ("timeline.mjs", "text/javascript; charset=utf-8"),
}


def reject_constant(value: str):
    raise ValueError(f"non-finite JSON value {value}")


class TraceSource:
    def __init__(self, run: Path):
        self.run = run.resolve()
        self.manifest = json.loads((self.run / MANIFEST).read_text(encoding="utf-8"), parse_constant=reject_constant)
        if self.manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"viewer requires trace schema version {SCHEMA_VERSION}")
        self.events = self.run / EVENTS
        if not self.events.is_file():
            raise FileNotFoundError(self.events)

    def status(self) -> dict | None:
        try:
            return json.loads((self.run / STATUS).read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def read(self, offset: int) -> dict:
        records = []
        malformed = 0
        start = offset
        status = self.status()
        with self.events.open("rb") as stream:
            size = stream.seek(0, 2)
            if not 0 <= offset <= size:
                raise ValueError("event offset is outside the file")
            if offset > 0:
                stream.seek(offset - 1)
                if stream.read(1) != b"\n":
                    raise ValueError("event offset must point to the start of a line")
            else:
                stream.seek(0)

            while offset < size and offset - start < PAGE_BYTES:
                line = stream.readline(min(MAX_EVENT_BYTES + 1, size - offset))
                if len(line) > MAX_EVENT_BYTES:
                    raise ValueError("a trace event exceeds 4 MiB")
                if not line.endswith(b"\n"):
                    break
                offset = stream.tell()
                try:
                    row = json.loads(line, parse_constant=reject_constant)
                    if (not isinstance(row, dict) or not isinstance(row.get("data"), dict)
                            or not isinstance(row.get("type"), str) or type(row.get("seq")) is not int
                            or type(row.get("t_ns")) is not int or row["seq"] < 1 or row["t_ns"] < 0):
                        raise ValueError("invalid event envelope")
                except (UnicodeDecodeError, ValueError):
                    malformed += 1
                else:
                    records.append(row)
            more = offset < size and offset - start >= PAGE_BYTES
        return {
            "events": records, "offset": offset, "more": more, "malformed": malformed, "status": status,
            "trailing_bytes": size - offset if status is not None and not more else 0,
        }


def handler_for(source: TraceSource):
    static_files = files(__package__).joinpath("trace_web")

    class Handler(BaseHTTPRequestHandler):
        def respond(self, body: bytes, content_type: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data: dict, code: int = 200) -> None:
            self.respond(json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", code)

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            try:
                if url.path == "/api/run":
                    self.send_json(source.manifest)
                elif url.path == "/api/events":
                    offset = int(parse_qs(url.query).get("offset", ["0"])[0])
                    self.send_json(source.read(offset))
                elif url.path in STATIC:
                    name, kind = STATIC[url.path]
                    self.respond(static_files.joinpath(name).read_bytes(), kind)
                else:
                    self.send_json({"error": "Unknown viewer path"}, 404)
            except ValueError as error:
                self.send_json({"error": str(error)}, 400)

        def log_message(self, format, *args) -> None:
            pass

    return Handler


@contextmanager
def serve_trace(run: Path, port: int = 0) -> Iterator[str]:
    """Serve a local recording until the caller leaves the context."""
    source = TraceSource(run)
    with ThreadingHTTPServer(("127.0.0.1", port), handler_for(source)) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .1}, name="trace-viewer", daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="trace directory containing run.json and events.jsonl")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be in 0..65535")
    try:
        with serve_trace(args.run, args.port) as url:
            print(f"Trace viewer: {url}", flush=True)
            Event().wait()
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
