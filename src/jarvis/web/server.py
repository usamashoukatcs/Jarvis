"""A small local web UI, built on the standard library only.

Endpoints
    GET  /                 chat page
    POST /api/chat         {"message": str, "allow_actions": bool} -> reply JSON
    GET  /api/notifications  reminders fired since the last poll
    GET  /api/stats        memory / usage counters
"""

from __future__ import annotations

import json
import logging
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from jarvis.assistant import Assistant, Mode
from jarvis.config import Config

STATIC = Path(__file__).parent / "static"
MAX_BODY = 64 * 1024


class WebApp:
    def __init__(self, config: Config, mode: Mode = "auto") -> None:
        self._lock = threading.Lock()
        self._allow = False
        self._notes: list[str] = []
        self.assistant = Assistant(
            config, mode=mode, confirm=lambda _p: self._allow, notify=self._notes.append
        )

    def chat(self, message: str, allow_actions: bool) -> dict:
        with self._lock:
            self._allow = allow_actions
            try:
                reply = self.assistant.ask(message)
            finally:
                self._allow = False
        return {
            "reply": reply.text,
            "brain": reply.brain,
            "tools": [
                {"name": t.name, "args": t.args, "result": t.result, "ok": t.ok}
                for t in reply.tools
            ],
        }

    def drain_notifications(self) -> list[str]:
        notes, self._notes[:] = list(self._notes), []
        return notes


LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def make_handler(app: WebApp):
    class Handler(BaseHTTPRequestHandler):
        def _local_request(self) -> bool:
            host = urlsplit("//" + (self.headers.get("Host") or "")).hostname
            if host not in LOCAL_HOSTS:
                return False
            origin = self.headers.get("Origin")
            if origin is None:
                return True
            parts = urlsplit(origin)
            return (
                parts.scheme == "http"
                and parts.hostname in LOCAL_HOSTS
                and (parts.port == self.server.server_address[1])
            )

        def log_message(self, *_args) -> None:
            pass

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: dict, status: int = 200) -> None:
            self._send(status, json.dumps(data).encode(), "application/json")

        def do_GET(self) -> None:
            if not self._local_request():
                return self._json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
            if self.path in ("/", "/index.html"):
                self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/notifications":
                self._json({"notifications": app.drain_notifications()})
            elif self.path == "/api/stats":
                stats = app.assistant.memory.stats()
                stats["brain"] = app.assistant.brain.name
                self._json(stats)
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._local_request():
                return self._json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
            if self.path != "/api/chat":
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                return self._json(
                    {"error": "expected application/json"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE
                )
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                return self._json({"error": "bad body size"}, HTTPStatus.BAD_REQUEST)
            try:
                data = json.loads(self.rfile.read(length))
                message = str(data["message"])[:4000]
            except (ValueError, KeyError, TypeError):
                return self._json({"error": "expected {message}"}, HTTPStatus.BAD_REQUEST)
            try:
                self._json(app.chat(message, bool(data.get("allow_actions"))))
            except Exception:
                logging.getLogger(__name__).exception("chat request failed")
                self._json({"error": "internal error"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def serve(config: Config, mode: Mode = "auto") -> None:
    app = WebApp(config, mode)
    app.assistant.start()
    server = ThreadingHTTPServer((config.web_host, config.web_port), make_handler(app))
    url = f"http://{config.web_host}:{config.web_port}"
    print(f"Jarvis web UI on {url}  (brain: {app.assistant.brain.name}) - Ctrl+C to stop")
    if app.assistant.status_note:
        print(app.assistant.status_note)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.assistant.close()
