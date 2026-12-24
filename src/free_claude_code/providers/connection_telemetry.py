"""Per-attempt HTTP connection reuse telemetry."""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass

import httpx2


@dataclass
class AttemptConnectionTelemetry:
    request_hook_seen: bool = False
    connection_started: bool = False
    connection_used: bool = False

    async def record_trace_event(self, event: str, _info: dict[str, object]) -> None:
        if event.endswith((".connect_tcp.started", ".connect_unix_socket.started")):
            self.connection_started = True
        elif event.endswith(".send_request_headers.started"):
            self.connection_used = True

    @property
    def state(self) -> str:
        if not self.request_hook_seen:
            return "unknown"
        if self.connection_started:
            return "new"
        if self.connection_used:
            return "reused"
        return "unknown"


_active_attempt: ContextVar[AttemptConnectionTelemetry | None] = ContextVar(
    "fcc_attempt_connection_telemetry",
    default=None,
)


@contextmanager
def bind_attempt_connection_telemetry(
    telemetry: AttemptConnectionTelemetry,
) -> Generator[None]:
    token: Token[AttemptConnectionTelemetry | None] = _active_attempt.set(telemetry)
    try:
        yield
    finally:
        _active_attempt.reset(token)


async def attach_httpcore_trace(request: httpx2.Request) -> None:
    telemetry = _active_attempt.get()
    if telemetry is None:
        return
    telemetry.request_hook_seen = True
    request.extensions["trace"] = telemetry.record_trace_event
