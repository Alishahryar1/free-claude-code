"""OpenAI Chat transport and stream fixtures."""

import json
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import httpx2
from openai import AsyncOpenAI

from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.openai_responses.chat_request import (
    build_responses_chat_request,
)
from free_claude_code.core.openai_responses.native import build_native_responses_request
from free_claude_code.core.openai_responses.provider_input import (
    build_responses_provider_request,
)
from free_claude_code.providers.admission import (
    ProviderAdmission,
    ProviderAdmissionController,
)
from free_claude_code.providers.openai_chat import (
    NO_REASONING,
    OpenAIChatBehavior,
    OpenAIChatProfile,
    OpenAIChatRequestPolicy,
    OpenAIChatTransport,
)
from free_claude_code.providers.openai_chat.request_policy import (
    build_openai_chat_request_body,
)
from free_claude_code.providers.openai_chat.transport import PreparedBodyValidator
from tests.provider_calls import provider_call
from tests.providers.request_factory import make_messages_request
from tests.providers.responses_support import responses_sse


def make_chat_transport(
    client: AsyncOpenAI,
    *,
    validate: PreparedBodyValidator | None = None,
    admission: ProviderAdmission | None = None,
    endpoint_transport: httpx2.AsyncBaseTransport | None = None,
    profile: OpenAIChatProfile | None = None,
) -> OpenAIChatTransport:
    if admission is None:
        admission = ProviderAdmissionController(
            provider_name="TEST",
            rate_limit=100,
            rate_window=1,
            max_concurrency=1,
            max_attempts=1,
        )
    if profile is None:
        profile = OpenAIChatProfile(
            OpenAIChatRequestPolicy("TEST", ReasoningReplayMode.REASONING_CONTENT),
            NO_REASONING,
        )
    return OpenAIChatTransport(
        client=client,
        validate_prepared_body=validate,
        admission=admission,
        endpoint_transport=endpoint_transport,
        behavior=OpenAIChatBehavior(profile),
        read_timeout_s=2,
        log_raw_sse_events=False,
        log_api_error_tracebacks=False,
    )


def chat_success(
    content: str = "hello", *, usage_trailer: JsonObject | None = None
) -> httpx2.Response:
    envelope: JsonObject = {
        "id": "chat_test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "model",
    }
    chunks: list[JsonObject] = [
        {
            **envelope,
            "choices": [
                {"index": 0, "delta": {"content": content}, "finish_reason": "stop"}
            ],
        }
    ]
    if usage_trailer is not None:
        chunks.append(envelope | usage_trailer)
    frames = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text=frames + "data: [DONE]\n\n",
    )


async def consume_chat(transport: OpenAIChatTransport, wire: str) -> str:
    stream = (
        transport.stream_messages(
            make_messages_request("model"), provider_call("model")
        )
        if wire == "messages"
        else transport.stream_responses(
            OpenAIResponsesRequest(model="model", input="hello"), provider_call("model")
        )
    )
    return "".join([frame async for event in stream for frame in event.frames])


def reasoning_chunks(
    deltas: Sequence[tuple[Mapping[str, JsonValue], str | None]],
) -> list[JsonObject]:
    return [
        {
            "id": "chat_native_reasoning",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "actual-returned",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        for delta, finish in deltas
    ]


def chat_chunk_bytes(
    text: bool | int | str, *, finish_reason: str | None = None
) -> bytes:
    return responses_sse(
        {
            "id": "chat_test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "model",
            "choices": [
                {"index": 0, "delta": {"content": text}, "finish_reason": finish_reason}
            ],
        }
    ).encode()


@contextmanager
def track_conversion(egress: str, wire: str) -> Generator[MagicMock]:
    # Count actual translations, regardless of which provider owns the transport.
    module, converter = {
        ("chat", "messages"): ("openai_chat.behavior", build_openai_chat_request_body),
        ("chat", "responses"): ("openai_chat.behavior", build_responses_chat_request),
        ("responses", "messages"): (
            "openai_responses.transport",
            build_responses_provider_request,
        ),
        ("responses", "responses"): (
            "openai_responses.transport",
            build_native_responses_request,
        ),
    }[egress, wire]
    with patch(
        f"free_claude_code.providers.{module}.{converter.__name__}", wraps=converter
    ) as build:
        yield build
