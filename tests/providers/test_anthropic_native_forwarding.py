"""Native Messages forwarding keeps the client's protocol on the Messages transport.

Forwarding differs from the translated Messages paths only where the client
speaks the upstream protocol itself: its own headers, model stops and failure
evidence reach the upstream or the client unchanged.
"""

import json
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from loguru import logger

from tests.provider_calls import provider_call

if TYPE_CHECKING:
    from loguru import Message

from free_claude_code.core.anthropic.passthrough import NativeMessagesRequest
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.stream_delivery import (
    StreamDeliveryState,
    bind_stream_delivery,
)
from free_claude_code.core.trace import TRACE_PAYLOAD_BINDING
from free_claude_code.providers.anthropic.provider import AnthropicProvider
from tests.providers.messages_support import Wire, messages_events, messages_sse
from tests.providers.test_anthropic_provider import native_body, provider
from tests.wire_payload import object_payload


@pytest.fixture
def traces() -> Iterator[list[dict[str, Any]]]:
    payloads: list[dict[str, Any]] = []

    def sink(message: Message) -> None:
        payload: object = message.record["extra"].get(TRACE_PAYLOAD_BINDING)
        if isinstance(payload, dict):
            payloads.append(payload)

    handle = logger.add(sink, level="DEBUG")
    try:
        yield payloads
    finally:
        logger.remove(handle)


async def _forward(
    p: AnthropicProvider,
    body: JsonObject,
    *,
    request_id: str = "test-request",
    response_model: str | None = None,
    request_headers: Mapping[str, str] | None = None,
) -> list[str]:
    request = NativeMessagesRequest(body)
    with bind_stream_delivery(StreamDeliveryState()):
        return [
            frame
            async for chunk in p.stream_native_messages(
                request,
                provider_call(
                    response_model or request.model,
                    request_id=request_id,
                    request_headers=request_headers,
                ),
                reasoning_override=None,
            )
            for frame in chunk.frames
        ]


def _stream(*chunks: bytes) -> httpx.Response:
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=Wire([*chunks])
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_client_protocol_headers_reach_upstream(streaming: bool) -> None:
    received: list[httpx.Request] = []

    def handle(request: httpx.Request):
        received.append(request)
        if streaming:
            return _stream(messages_sse(*messages_events()))
        return httpx.Response(
            200, json={"type": "message", "content": [], "stop_reason": "end_turn"}
        )

    p = provider(handle)
    try:
        await _forward(
            p,
            native_body(streaming),
            request_headers={"anthropic-version": "2024-01-01"},
        )
    finally:
        await p.cleanup()

    (request,) = received
    assert request.headers["anthropic-version"] == "2024-01-01"
    assert request.headers["authorization"] == "Bearer upstream-secret"
    assert request.headers["anthropic-workspace-id"] == "wrkspc_test"
    assert "text/event-stream" not in request.headers.get("accept", "")


@pytest.mark.asyncio
async def test_context_window_stop_reaches_the_client_as_a_stop() -> None:
    def callback(request: object) -> httpx.Response:
        return _stream(
            messages_sse(*messages_events(stop="model_context_window_exceeded"))
        )

    p = provider(callback)
    try:
        frames = await _forward(p, native_body(True))
    finally:
        await p.cleanup()

    stops = [
        object_payload(event.data["delta"])["stop_reason"]
        for event in parse_sse_text("".join(frames))
        if event.data["type"] == "message_delta"
    ]
    assert stops == ["model_context_window_exceeded"]


@pytest.mark.asyncio
async def test_error_event_failure_carries_upstream_evidence(
    traces: list[JsonObject],
) -> None:
    error: JsonObject = {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "native evidence"},
    }

    def callback(request: object) -> httpx.Response:
        return _stream(messages_sse(messages_events()[0], error))

    p = provider(callback)
    try:
        with pytest.raises(ExecutionFailure) as caught:
            await _forward(p, native_body(True), request_id="local-request")
    finally:
        await p.cleanup()

    message = caught.value.message
    assert caught.value.status_code == 400
    assert message.startswith("Upstream provider anthropic returned HTTP 400.")
    assert json.dumps(error, separators=(",", ":")) in message
    assert "local-request" in message
    (trace,) = [p for p in traces if p["event"] == "provider.response.error"]
    assert trace["transport"] == "messages"
    assert trace["status_code"] == 400
