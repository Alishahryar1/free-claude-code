"""Real loopback servers for proxy-bypass regression tests."""

import json
import socket
import threading
from collections.abc import Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import override

import pytest

from free_claude_code.core.json_types import JsonObject

_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
)
_NO_PROXY_ENV_KEYS = ("NO_PROXY", "no_proxy")


def set_environment_proxy(monkeypatch: pytest.MonkeyPatch, proxy_url: str) -> None:
    """Point every proxy environment variable at one test proxy."""

    for key in _PROXY_ENV_KEYS:
        monkeypatch.setenv(key, proxy_url)
    for key in _NO_PROXY_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def clear_environment_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove proxy environment variables for one test."""

    for key in (*_PROXY_ENV_KEYS, *_NO_PROXY_ENV_KEYS):
        monkeypatch.delenv(key, raising=False)


def unused_loopback_url() -> str:
    """Return a loopback URL with no listener."""

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address: tuple[str, int] = sock.getsockname()
    return f"http://127.0.0.1:{address[1]}"


@contextmanager
def loopback_http_server(
    *, status_code: int = 200, payload: JsonObject | None = None
) -> Generator[tuple[str, list[str]]]:
    """Serve one JSON response on 127.0.0.1 and record request paths."""

    hits: list[str] = []
    body = b"" if payload is None else json.dumps(payload).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            _ = self.wfile.write(body)

        @override
        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", hits
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
