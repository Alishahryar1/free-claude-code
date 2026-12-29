"""Upstream heartbeat traffic cannot extend the configured response read wait."""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import override

import httpx
import httpx2
import pytest
from openai import AsyncOpenAI
from starlette.responses import JSONResponse

from free_claude_code.api.response_streams import (
    ManagedStreamingResponse,
    anthropic_sse_streaming_response,
    gemini_sse_streaming_response,
)
from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.admission import (
    ProviderAdmissionController,
    ProviderOperationKind,
)
from free_claude_code.providers.anthropic_messages.transport import (
    AnthropicMessagesTransport,
)
from free_claude_code.providers.gemini.transport import GeminiTransport
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.openai_chat import (
    NO_REASONING,
    OpenAIChatBehavior,
    OpenAIChatProfile,
    OpenAIChatRequestPolicy,
    OpenAIChatTransport,
)
from free_claude_code.providers.openai_responses import OpenAIResponsesTransport
from tests.assertions import cancel_and_assert_cancelled
from tests.provider_calls import provider_call
from tests.providers.chat_support import chat_chunk_bytes
from tests.providers.messages_support import Endpoint, messages_events, messages_sse
from tests.providers.request_factory import make_messages_request
from tests.providers.responses_support import completed_event, text_delta

EGRESSES = ("chat", "responses", "messages", "native_messages", "gemini")
READ_TIMEOUT = 0.2


class Heartbeats(httpx.AsyncByteStream, httpx2.AsyncByteStream):
    def __init__(self, frame: bytes, *, prefix: bytes = b""):
        self.frame = frame
        self.prefix = prefix
        self.started = asyncio.Event()
        self.closed = False
        self.reads = 0

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self.prefix != b"":
            yield self.prefix
        while True:
            await asyncio.sleep(0.005)
            self.started.set()
            self.reads += 1
            yield self.frame

    @override
    async def aclose(self) -> None:
        self.closed = True


@asynccontextmanager
async def upstream(
    egress: str,
    body_factory: Callable[[], httpx.AsyncByteStream | httpx2.AsyncByteStream],
    *,
    timeout: float | int = READ_TIMEOUT,
    attempts: int = 1,
) -> AsyncGenerator[
    tuple[Callable[[], AsyncIterator[StreamOutput]], ProviderAdmissionController]
]:
    admission = ProviderAdmissionController(
        provider_name="TEST",
        rate_limit=10000,
        rate_window=1,
        max_concurrency=1,
        max_attempts=attempts,
        base_delay=0,
        max_delay=0,
        jitter=0,
    )

    def reply(request: object) -> httpx.Response:
        body = body_factory()
        assert isinstance(body, httpx.AsyncByteStream)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=body,
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    sdk = None
    transport = None
    if egress in {"chat", "responses"}:

        def sdk_reply(request: object) -> httpx2.Response:
            body = body_factory()
            assert isinstance(body, httpx2.AsyncByteStream)
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=body,
            )

        sdk = AsyncOpenAI(
            api_key="test",
            base_url="https://provider.invalid/v1",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(sdk_reply)),
        )
        if egress == "chat":
            transport = OpenAIChatTransport(
                client=sdk,
                admission=admission,
                read_timeout_s=timeout,
                behavior=OpenAIChatBehavior(
                    OpenAIChatProfile(
                        OpenAIChatRequestPolicy(
                            "TEST", ReasoningReplayMode.REASONING_CONTENT
                        ),
                        NO_REASONING,
                    )
                ),
                log_raw_sse_events=False,
                log_api_error_tracebacks=False,
            )
        else:
            transport = OpenAIResponsesTransport(
                client=sdk,
                admission=admission,
                read_timeout_s=timeout,
                provider_name="TEST",
                log_raw_sse_events=False,
            )
    elif egress in {"messages", "native_messages"}:
        transport = AnthropicMessagesTransport(
            client=http,
            admission=admission,
            provider_name="TEST",
            replay_scope="test",
            read_timeout_s=timeout,
        )
    elif egress == "gemini":
        transport = GeminiTransport(
            http, admission, HistoryModeCache(), read_timeout=timeout
        )

    def stream() -> AsyncIterator[StreamOutput]:
        if egress == "native_messages":
            assert isinstance(transport, AnthropicMessagesTransport)
            return transport.forward_messages(
                {
                    "model": "model",
                    "stream": True,
                    "max_tokens": 100,
                    "messages": [{"role": "user", "content": "hello"}],
                },
                provider_call("public", request_id="keepalive"),
                endpoint_context=Endpoint(),
                headers={},
            )
        if isinstance(transport, GeminiTransport):
            return transport.stream(
                {"model": "model", "contents": [{"parts": [{"text": "hello"}]}]},
                provider_call("public", request_id="keepalive"),
                endpoint_context=Endpoint(),
                output_factory=lambda: None,
            )
        if isinstance(transport, AnthropicMessagesTransport):
            return transport.stream_messages(
                make_messages_request("model"),
                provider_call(
                    "public",
                    request_id="keepalive",
                    reasoning=ReasoningPolicy.provider_default(),
                ),
                endpoint_context=Endpoint(),
            )
        assert isinstance(transport, (OpenAIChatTransport, OpenAIResponsesTransport))
        return transport.stream_messages(
            make_messages_request("model"),
            provider_call(
                "public",
                request_id="keepalive",
                reasoning=ReasoningPolicy.provider_default(),
                input_tokens=0,
            ),
        )

    try:
        yield stream, admission
    finally:
        if sdk is not None:
            await sdk.close()
        await http.aclose()
        admission.close()


async def collect[T](stream: AsyncIterable[T]) -> list[T]:
    return [event async for event in stream]


@pytest.mark.asyncio
@pytest.mark.parametrize("egress", EGRESSES)
@pytest.mark.parametrize(
    "frame",
    [
        b": keep-alive\n\n",
        b'event: ping\ndata: {"type":"ping"}\n\n',
        b"event: ping\ndata: {}\n\n",
    ],
)
async def test_keepalive_only_upstream_times_out_and_releases_capacity(
    egress: str, frame: bytes
) -> None:
    if egress in {"chat", "responses"} and b"data: {}" in frame:
        pytest.skip("SDK does not retain arbitrary SSE names")
    wire = Heartbeats(frame)
    async with upstream(egress, lambda: wire) as (stream, admission):
        with pytest.raises(ExecutionFailure) as caught:
            async with asyncio.timeout(1):
                await collect(stream())
        assert caught.value.kind is FailureKind.TIMEOUT
        assert wire.reads >= 1
        assert wire.closed
        async with asyncio.timeout(1):
            attempt = await admission.start_execution().open_attempt(
                ProviderOperationKind.GENERATION
            )
        await attempt.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("egress", EGRESSES)
async def test_keepalive_timeout_uses_existing_attempt_budget(egress: str) -> None:
    wires = []

    def body() -> Heartbeats:
        assert all(wire.closed for wire in wires)
        wire = Heartbeats(b": keep-alive\n\n")
        wires.append(wire)
        return wire

    async with upstream(egress, body, attempts=2) as (stream, _):
        with pytest.raises(ExecutionFailure) as caught:
            async with asyncio.timeout(1):
                await collect(stream())
        assert caught.value.kind is FailureKind.TIMEOUT
        assert len(wires) == 2 and all(wire.closed for wire in wires)


@pytest.mark.asyncio
@pytest.mark.parametrize("egress", EGRESSES)
async def test_cancellation_during_heartbeats_closes_and_releases(egress: str) -> None:
    wire = Heartbeats(b": keep-alive\n\n")
    async with upstream(egress, lambda: wire, timeout=10) as (stream, admission):
        task = asyncio.create_task(collect(stream()))
        try:
            async with asyncio.timeout(1):
                await wire.started.wait()
            await cancel_and_assert_cancelled(task)
            assert wire.closed
            async with asyncio.timeout(1):
                attempt = await admission.start_execution().open_attempt(
                    ProviderOperationKind.GENERATION
                )
            await attempt.aclose()
        finally:
            _ = task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def successful_frames(egress: str) -> list[bytes]:
    if egress == "chat":
        return [
            chat_chunk_bytes("hello"),
            chat_chunk_bytes("", finish_reason="stop"),
            b"data: [DONE]\n\n",
        ]
    if egress == "responses":
        return [
            b"data: " + json.dumps(event).encode() + b"\n\n"
            for event in (text_delta("hello"), completed_event())
        ]
    if egress in {"messages", "native_messages"}:
        return [messages_sse(event) for event in messages_events()]
    return [
        b"data: " + json.dumps(payload).encode() + b"\n\n"
        for payload in (
            {
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": "hello"}]}}
                ]
            },
            {"candidates": [{"finishReason": "STOP"}]},
        )
    ]


class Frames(httpx.AsyncByteStream, httpx2.AsyncByteStream):
    def __init__(self, chunks: list[bytes]):
        self.chunks = chunks
        self.closed = False

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk

    @override
    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("egress", EGRESSES)
async def test_pings_are_discarded_before_and_during_valid_responses(
    egress: str,
) -> None:
    ping = b'event: ping\ndata: {"type":"ping"}\n\n'
    raw = b"".join(ping + frame for frame in successful_frames(egress))
    # Exercise framing across arbitrary network chunk boundaries as well.
    wire = Frames([raw[index : index + 7] for index in range(0, len(raw), 7)])
    async with upstream(egress, lambda: wire, timeout=1) as (stream, _):
        async with asyncio.timeout(2):
            result = "".join(
                frame for packet in await collect(stream()) for frame in packet.frames
            )
        assert "hello" in result
        assert '"ping"' not in result
        assert wire.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("egress", EGRESSES)
async def test_timeout_after_public_output_preserves_prefix_and_reports_failure(
    egress: str,
) -> None:
    frames = successful_frames(egress)
    prefix = b"".join(frames[:3] if "messages" in egress else frames[:1])
    wire = Heartbeats(b": keep-alive\n\n", prefix=prefix)
    async with upstream(egress, lambda: wire) as (stream, _):
        respond = (
            gemini_sse_streaming_response
            if egress == "gemini"
            else anthropic_sse_streaming_response
        )
        async with asyncio.timeout(2):
            response = await respond(
                stream(),
                request_id="keepalive",
                pre_start_error_response=lambda error: JSONResponse(
                    {"error": str(error)}, status_code=502
                ),
            )
            assert isinstance(response, ManagedStreamingResponse)
            try:
                result = "".join(
                    [
                        bytes(chunk).decode()
                        if isinstance(chunk, (bytes, memoryview))
                        else chunk
                        for chunk in await collect(response.body_iterator)
                    ]
                )
            finally:
                await response.aclose()
        assert result.count("hello") == 1
        assert '"error"' in result
        assert wire.closed


@pytest.mark.asyncio
async def test_chat_buffered_recovery_read_also_times_out() -> None:
    prefix = "x" * 70000  # Exceed the private workflow's early holdback.
    first = Frames([chat_chunk_bytes(prefix)])
    recovery = Heartbeats(b": keep-alive\n\n")
    bodies = iter([first, recovery])
    async with upstream("chat", lambda: next(bodies), attempts=2) as (stream, _):
        # A failed buffered repair preserves the original truncation failure.
        with pytest.raises(ExecutionFailure, match="timed out"):
            async with asyncio.timeout(2):
                await collect(stream())
        assert first.closed and recovery.closed
        assert recovery.reads >= 1


@pytest.mark.asyncio
@pytest.mark.parametrize("egress", ["chat", "gemini"])
@pytest.mark.parametrize("done", [False, True])
async def test_stopped_generation_is_not_retried_when_tail_keeps_sending_pings(
    egress: str, done: bool
) -> None:
    if egress == "gemini" and done:
        pytest.skip("Gemini has no DONE sentinel")
    frames = successful_frames(egress)
    prefix = b"".join(frames[:-1] if egress == "chat" and not done else frames)
    wire = Heartbeats(b": keep-alive\n\n", prefix=prefix)
    requests = 0

    def body() -> Heartbeats:
        nonlocal requests
        requests += 1
        return wire

    # Deliberately shorter than the SDK's bounded HTTP/1.1 post-DONE drain.
    async with upstream(egress, body, timeout=0.02, attempts=2) as (stream, _):
        respond = (
            gemini_sse_streaming_response
            if egress == "gemini"
            else anthropic_sse_streaming_response
        )
        async with asyncio.timeout(2):
            response = await respond(
                stream(),
                request_id="keepalive",
                pre_start_error_response=lambda error: JSONResponse(
                    {"error": str(error)}, status_code=502
                ),
            )
            assert isinstance(response, ManagedStreamingResponse)
            try:
                result = "".join(
                    [
                        bytes(chunk).decode()
                        if isinstance(chunk, (bytes, memoryview))
                        else chunk
                        for chunk in await collect(response.body_iterator)
                    ]
                )
            finally:
                await response.aclose()
        assert '"error"' in result
        assert requests == 1 and wire.closed
