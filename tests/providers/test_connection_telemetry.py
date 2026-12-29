import asyncio
from typing import cast

import httpx2
import pytest

from free_claude_code.providers.connection_telemetry import (
    AttemptConnectionTelemetry,
    attach_httpcore_trace,
    bind_attempt_connection_telemetry,
)


@pytest.mark.asyncio
async def test_trace_marks_new_connections_and_no_connect_means_reused() -> None:
    telemetry = AttemptConnectionTelemetry()
    request = httpx2.Request("POST", "https://nim.example/v1/chat/completions")

    with bind_attempt_connection_telemetry(telemetry):
        await attach_httpcore_trace(request)

    assert telemetry.state == "unknown"
    assert request.extensions.get("trace") is not None

    await telemetry.record_trace_event("http11.send_request_headers.started", {})

    assert telemetry.state == "reused"

    await telemetry.record_trace_event("connection.connect_tcp.started", {})

    assert telemetry.state == "new"


@pytest.mark.asyncio
async def test_request_hook_without_attempt_context_does_not_add_trace() -> None:
    request = httpx2.Request("POST", "https://nim.example/v1/chat/completions")

    await attach_httpcore_trace(request)

    assert "trace" not in request.extensions


@pytest.mark.asyncio
async def test_httpcore_trace_distinguishes_new_and_reused_local_connections() -> None:
    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while len(line := await reader.readline()) > 0:
                headers: dict[bytes, bytes] = {}
                while len(line := await reader.readline()) > 0:
                    if line == b"\r\n":
                        break
                    name, _, value = line.partition(b":")
                    headers[name.lower()] = value.strip()
                body_size = int(headers.get(b"content-length", b"0"))
                if body_size > 0:
                    await reader.readexactly(body_size)
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Length: 2\r\n"
                    b"Connection: keep-alive\r\n\r\nok"
                )
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    assert server.sockets is not None
    address: object = server.sockets[0].getsockname()
    assert isinstance(address, tuple)
    port_value = cast(tuple[object, ...], address)[1]
    assert isinstance(port_value, int)
    async with (
        server,
        httpx2.AsyncClient(
            event_hooks={"request": [attach_httpcore_trace]},
            trust_env=False,
        ) as client,
    ):
        for expected_state in ("new", "reused"):
            telemetry = AttemptConnectionTelemetry()
            with bind_attempt_connection_telemetry(telemetry):
                response = await client.get(f"http://127.0.0.1:{port_value}/")
            assert response.text == "ok"
            assert telemetry.state == expected_state
