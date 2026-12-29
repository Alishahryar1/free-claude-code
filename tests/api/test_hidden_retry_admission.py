"""Stopped public generations release recovery ownership for later requests."""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import override

import httpx
import pytest
from starlette.responses import Response, StreamingResponse

from free_claude_code.api.response_streams import (
    anthropic_sse_streaming_response,
    openai_responses_sse_streaming_response,
)
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.stream_delivery import (
    StreamDeliveryState,
    bind_stream_delivery,
)
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.trace import TraceFields
from free_claude_code.providers.admission import ProviderAdmissionController
from free_claude_code.providers.recovery_errors import RetryableProviderProtocolError
from tests.api.asgi_support import json_error, serve_response
from tests.provider_calls import provider_call
from tests.providers.admission_support import (
    admission_controller,
    http_status_error,
    open_generation_attempt,
    trace_events,
)
from tests.providers.history_support import events_for, history_harness
from tests.providers.messages_support import (
    Endpoint,
    messages_events,
    messages_sse,
    messages_stream,
    messages_transport,
)
from tests.providers.test_request_recovery_transitions import Wire
from tests.wire_payload import decode_object


async def _response(source: AsyncIterator[StreamOutput], wire: str) -> Response:
    options = {"pre_start_error_response": json_error, "request_id": "stopped"}
    return await (
        anthropic_sse_streaming_response(
            source, pre_start_error_response=json_error, request_id="stopped"
        )
        if wire == "messages"
        else openai_responses_sse_streaming_response(source, headers={}, **options)
    )


@asynccontextmanager
async def _messages_path(
    route: str,
    respond: Callable[[int], tuple[int, Wire | JsonObject | list[JsonObject]]],
    *,
    max_attempts: int = 3,
) -> AsyncGenerator[
    tuple[
        Callable[[], AsyncIterator[StreamOutput]],
        list[JsonObject],
        list[Wire],
        ProviderAdmissionController,
    ]
]:
    bodies = []
    wires = []
    admission = admission_controller(max_attempts=max_attempts, max_concurrency=2)

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(decode_object(request.content))
        status, payload = respond(len(bodies))
        wire = (
            payload
            if isinstance(payload, Wire)
            else Wire(
                messages_sse(*payload)
                if isinstance(payload, list)
                else json.dumps(payload).encode()
            )
        )
        wires.append(wire)
        return httpx.Response(
            status,
            headers={"content-type": "text/event-stream"},
            stream=wire,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        transport = messages_transport(client, admission)

        def source() -> AsyncIterator[StreamOutput]:
            if route == "native":
                return transport.forward_messages(
                    {
                        "model": "native",
                        "stream": True,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                    provider_call("public", request_id="stopped"),
                    endpoint_context=Endpoint(),
                    headers={},
                )
            return messages_stream(
                transport, Endpoint(), responses=route == "responses"
            )

        yield source, bodies, wires, admission


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["native", "messages", "responses"])
@pytest.mark.parametrize("terminal", ["message_delta", "message_stop"])
@pytest.mark.parametrize(
    "max_attempts,probe", [(3, False), (1, False), (3, True), (2, True)]
)
async def test_stopped_first_messages_event_releases_admission(
    route: str, terminal: str, max_attempts: int, probe: bool, traces: list[TraceFields]
) -> None:
    stopped: JsonObject = {"type": terminal}
    if terminal == "message_delta":
        stopped["delta"] = {"stop_reason": "end_turn"}

    def respond(ordinal: int) -> tuple[int, JsonObject | list[JsonObject]]:
        if probe and ordinal == 1:
            return 503, {"error": {"type": "overloaded_error", "message": "busy"}}
        return 200, [stopped] if ordinal == 1 + probe else messages_events()

    wire = "responses" if route == "responses" else "messages"
    async with _messages_path(route, respond, max_attempts=max_attempts) as (
        source,
        bodies,
        wires,
        _,
    ):
        failed = await _response(source(), wire)
        assert failed.status_code == 502
        assert len(bodies) == 1 + probe
        assert all(item.close_calls == 1 for item in wires)
        recovered = await asyncio.wait_for(_response(source(), wire), timeout=1)
        assert isinstance(recovered, StreamingResponse)
        await serve_response(recovered)
        assert trace_events(traces, "provider.attempt.started")[-1]["probe"] is False
        assert len(bodies) == 2 + probe
        assert all(item.close_calls == 1 for item in wires)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["native", "messages", "responses"])
async def test_unstopped_first_messages_event_still_retries(
    route: str, traces: list[TraceFields]
) -> None:
    def respond(ordinal: int) -> tuple[int, JsonObject | list[JsonObject]]:
        return 200, (
            [{"type": "message_delta", "delta": {"stop_reason": None}}]
            if ordinal == 1
            else messages_events()
        )

    async with _messages_path(route, respond) as (source, bodies, wires, _):
        result = await _response(
            source(), "responses" if route == "responses" else "messages"
        )
        assert isinstance(result, StreamingResponse)
        await serve_response(result)
        assert len(bodies) == 2 and bodies[0] == bodies[1]
        assert all(item.close_calls == 1 for item in wires)
        assert len(trace_events(traces, "provider.recovery.early_retry")) == 1
        assert trace_events(traces, "provider.recovery.opened") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("terminal", ["response.completed", "response.incomplete"])
async def test_stopped_first_responses_event_releases_admission(
    wire: str, terminal: str
) -> None:
    event: JsonObject = {
        "type": terminal,
        "response": {"status": terminal.split(".")[1], "output": []},
    }
    async with history_harness(
        "responses",
        lambda bodies: (200, [event] if len(bodies) == 1 else events_for("responses")),
    ) as (send, bodies, transport):

        def adapter(kind: object, payload: JsonObject) -> JsonObject:
            if len(bodies) == 1:
                raise RetryableProviderProtocolError(
                    "terminal adapter rejected snapshot"
                )
            return payload

        transport._event_adapter_factory = lambda: adapter
        history = [{"role": "user", "content": "hi"}]
        failed = await _response(send(wire, history), wire)
        if wire == "messages":
            assert failed.status_code == 200
            sent = await serve_response(failed)
            output = parse_sse_text(
                b"".join(item.get("body", b"") for item in sent).decode()
            )
            assert output[-1].event == "error"
        else:
            assert failed.status_code == 502
        assert len(bodies) == 1
        recovered = await asyncio.wait_for(
            _response(send(wire, history), wire), timeout=1
        )
        assert isinstance(recovered, StreamingResponse)
        await serve_response(recovered)
        assert len(bodies) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["native", "messages", "responses"])
async def test_stopped_messages_cannot_close_another_executions_recovery(
    route: str,
    traces: list[TraceFields],
) -> None:
    leader = None

    class ConcurrentWire(Wire):
        @override
        async def __aiter__(self) -> AsyncIterator[bytes]:
            assert leader is not None
            await leader.fail(http_status_error(503))
            await leader.aclose()
            async for chunk in super().__aiter__():
                yield chunk

    def callback(_: object) -> tuple[int, ConcurrentWire]:
        return (200, ConcurrentWire(messages_sse({"type": "message_stop"})))

    async with _messages_path(route, callback) as (source, _bodies, _wires, admission):
        with bind_stream_delivery(StreamDeliveryState()):
            other = admission.start_execution(model="native")
        leader = await open_generation_attempt(other)
        result = await _response(
            source(), "responses" if route == "responses" else "messages"
        )
        assert result.status_code == 502
        probe = await asyncio.wait_for(open_generation_attempt(other), timeout=1)
        started = trace_events(traces, "provider.attempt.started")[-1]
        assert started["execution_id"] == other.execution_id
        assert started["probe"] is True
        await probe.accept()
        await probe.aclose()
        other.succeed()
