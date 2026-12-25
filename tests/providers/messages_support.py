"""Native Messages fixtures shared across protocol and provider tests."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import override

import httpx

from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.admission import (
    ProviderAdmission,
)
from free_claude_code.providers.anthropic_messages.request_policy import (
    MessagesModelCapabilities,
)
from free_claude_code.providers.anthropic_messages.transport import (
    AnthropicMessagesTransport,
)
from free_claude_code.providers.endpoint_types import HttpEndpoint
from free_claude_code.providers.history_negotiation import HistoryModeCache
from tests.provider_calls import provider_call
from tests.providers.support import immediate_admission


class Endpoint:
    def __init__(self) -> None:
        self.refreshes: list[bool] = []
        self.token = "original"
        self.base_url = "https://native.invalid/v1/"

    async def endpoint(self, *, force_refresh: bool = False) -> HttpEndpoint:
        self.refreshes.append(force_refresh)
        return HttpEndpoint(
            self.base_url,
            {
                "Authorization": "Bearer fresh"
                if force_refresh
                else f"Bearer {self.token}",
                "Anthropic-Version": "2023-06-01",
            },
        )


class Wire(httpx.AsyncByteStream):
    def __init__(
        self,
        chunks: list[bytes | Exception],
        *,
        closed: Callable[[], None] | None = None,
        close_gate: asyncio.Event | None = None,
    ) -> None:
        self.chunks = chunks
        self.closed = False
        self._on_close = closed
        self._close_gate = close_gate

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    @override
    async def aclose(self) -> None:
        if self._close_gate is not None:
            await self._close_gate.wait()
        self.closed = True
        if self._on_close is not None:
            self._on_close()


def messages_sse(*events: JsonObject) -> bytes:
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
        for event in events
    ).encode()


def messages_events(text: str = "hello", stop: str = "end_turn") -> list[JsonObject]:
    return [
        {
            "type": "message_start",
            "message": {
                "id": "upstream-id",
                "type": "message",
                "model": "native",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 3, "output_tokens": 0},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": text},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop},
            "usage": {"output_tokens": 2},
        },
        {"type": "message_stop"},
    ]


def messages_transport(
    client: httpx.AsyncClient,
    admission: ProviderAdmission | None = None,
    capabilities: MessagesModelCapabilities = MessagesModelCapabilities(),
    *,
    history_cache: HistoryModeCache | None = None,
) -> AnthropicMessagesTransport:
    return AnthropicMessagesTransport(
        client=client,
        history_cache=history_cache,
        admission=admission
        if admission is not None
        else immediate_admission(max_attempts=2),
        provider_name="TEST",
        replay_scope="test/messages",
        read_timeout_s=3,
        capabilities=capabilities,
    )


def messages_stream(
    transport: AnthropicMessagesTransport, endpoint: Endpoint, *, responses: bool
) -> AsyncIterator[StreamOutput]:
    if responses:
        return transport.stream_responses(
            OpenAIResponsesRequest(model="native", input="hi"),
            provider_call("public"),
            endpoint_context=endpoint,
        )
    return transport.stream_messages(
        MessagesRequest(
            model="native",
            messages=[{"role": "user", "content": "hi"}],
            betas=["test-beta"],
        ),
        provider_call("public"),
        endpoint_context=endpoint,
    )
