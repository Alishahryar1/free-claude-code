"""Shared Gemini request, response and streaming fixtures."""

import json
from collections.abc import AsyncIterable, AsyncIterator, Callable, Mapping, Sequence

import httpx
import httpx2
from openai import AsyncOpenAI

from free_claude_code.application.response_collection import collected_frames
from free_claude_code.config.constants import PROVIDER_MAX_ATTEMPTS_DEFAULT
from free_claude_code.config.provider_catalog import GEMINI_DEFAULT_BASE
from free_claude_code.core.anthropic import aggregate_anthropic_sse_to_message
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.chat_completions.response import ChatResponseAccumulator
from free_claude_code.core.gemini import GeminiRequest
from free_claude_code.core.gemini.response import GeminiResponseAccumulator
from free_claude_code.core.json_types import DecimalJsonValue, JsonObject, JsonValue
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.gemini import GeminiProvider
from free_claude_code.providers.google_openai import GoogleOpenAIProvider
from free_claude_code.providers.google_openai.provider import GoogleChatBehavior
from free_claude_code.providers.openai_chat import (
    OpenAIChatBehavior,
    OpenAIChatTransport,
)
from free_claude_code.providers.openai_chat.client import OpenAIAsyncCredentialProvider
from free_claude_code.providers.vertex.client import _PROFILE as VERTEX_PROFILE
from tests.provider_calls import provider_call
from tests.providers.support import immediate_admission, make_provider_config
from tests.wire_payload import object_array, object_payload, string_payload


def vertex_behavior() -> GoogleChatBehavior:
    return GoogleChatBehavior(VERTEX_PROFILE)


def google_compat_provider(
    *, max_attempts: int = PROVIDER_MAX_ATTEMPTS_DEFAULT
) -> GoogleOpenAIProvider:
    return GoogleOpenAIProvider(
        make_provider_config(
            api_key="test-key", base_url="https://provider.invalid/v1"
        ),
        profile=VERTEX_PROFILE,
        admission=immediate_admission(max_attempts=max_attempts),
    )


def transport(
    client: AsyncOpenAI,
    behavior: OpenAIChatBehavior,
    *,
    api_key_provider: OpenAIAsyncCredentialProvider | None = None,
    endpoint_transport: httpx2.AsyncBaseTransport | None = None,
) -> OpenAIChatTransport:
    return OpenAIChatTransport(
        client=client,
        behavior=behavior,
        admission=immediate_admission(),
        read_timeout_s=2,
        log_raw_sse_events=False,
        log_api_error_tracebacks=False,
        api_key_provider=api_key_provider,
        endpoint_transport=endpoint_transport,
    )


TOOLS = [{"functionDeclarations": [{"name": "read"}]}]
CALL = {
    "index": 0,
    "id": "call_a",
    "type": "function",
    "function": {"name": "read", "arguments": "{}"},
}


def gemini_request(**values: object) -> GeminiRequest:
    return GeminiRequest.model_validate(
        {"model": "model", "contents": [{"parts": [{"text": "hello"}]}], **values}
    )


def chat_response(
    deltas: list[JsonObject],
    *,
    finish: str | None = "stop",
    usage: JsonObject | None = None,
) -> httpx2.Response:
    chunks: list[JsonObject] = [
        {
            "id": "upstream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "model",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        for delta in deltas
    ]
    chunks.append(
        {
            "id": "upstream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            **({"usage": usage} if usage is not None else {}),
        }
    )
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        + "data: [DONE]\n\n",
    )


async def collect_frames(
    stream: AsyncIterable[str | bytes | memoryview],
) -> tuple[JsonObject, list[str]]:
    aggregate = GeminiResponseAccumulator()
    chunks: list[str] = []
    async for frame in stream:
        assert isinstance(frame, str)
        chunks.append(frame)
    for event in parse_sse_text("".join(chunks)):
        aggregate.feed(event.data)
    return aggregate.result(), chunks


async def collect(stream: AsyncIterator[StreamOutput]) -> tuple[JsonObject, list[str]]:
    return await collect_frames(collected_frames(stream, protocol="gemini"))


def gemini_sse(
    parts: Sequence[Mapping[str, JsonValue]], *, usage: JsonObject | None = None
) -> httpx.Response:
    events: list[JsonObject] = [
        {"candidates": [{"index": 0, "content": {"role": "model", "parts": [part]}}]}
        for part in parts
    ]
    events.append(
        {
            "modelVersion": "actual",
            "candidates": [{"index": 0, "finishReason": "STOP"}],
            "usageMetadata": usage
            if usage is not None
            else {
                "promptTokenCount": 12,
                "candidatesTokenCount": 3,
                "thoughtsTokenCount": 4,
                "totalTokenCount": 19,
            },
        }
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
    )


_MODEL = "models/test-model"
type _History = Sequence[Mapping[str, DecimalJsonValue]]


def _messages(history: _History | None) -> _History:
    if history is None or len(history) == 0:
        return [{"role": "user", "content": "hello"}]
    return history


def messages_ingress(
    history: _History | None = None,
) -> MessagesRequest:
    return MessagesRequest(
        model=_MODEL,
        messages=_messages(history),
        max_tokens=100,
    )


def chat_ingress(
    history: _History | None = None,
) -> ChatRequest:
    return ChatRequest.model_validate(
        {
            "model": _MODEL,
            "messages": _messages(history),
            "stream_options": {"include_usage": True},
        }
    )


def gemini_ingress(
    history: _History | None = None,
) -> GeminiRequest:
    return gemini_request(
        model=_MODEL,
        contents=[{"role": "user", "parts": [{"text": "hello"}]}]
        if history is None or len(history) == 0
        else history,
        generationConfig={"thinkingConfig": {"includeThoughts": True}},
    )


def ingress_request(
    wire: str, history: _History | None = None
) -> MessagesRequest | GeminiRequest | ChatRequest | OpenAIResponsesRequest:
    if wire == "messages":
        return messages_ingress(history)
    if wire == "responses":
        return OpenAIResponsesRequest(model=_MODEL, input=_messages(history))
    if wire == "chat":
        return chat_ingress(history)
    return gemini_ingress(history)


async def collect_ingress(
    wire: str, stream: AsyncIterator[StreamOutput]
) -> Mapping[str, DecimalJsonValue]:
    if wire == "messages":
        message, error, stopped = await aggregate_anthropic_sse_to_message(
            collected_frames(stream, protocol="messages")
        )
        assert error is None and stopped
        return message
    chunks = [frame async for chunk in stream for frame in chunk.frames]
    events = parse_sse_text("".join(chunks))
    if wire == "responses":
        return object_payload(events[-1].data["response"])
    if wire == "gemini":
        accumulator = GeminiResponseAccumulator()
        for event in events:
            accumulator.feed(event.data)
        return accumulator.result()
    accumulator = ChatResponseAccumulator()
    for event in events:
        accumulator.feed(event.data)
    assert chunks[-1] == "data: [DONE]\n\n"
    accumulator.finish()
    return accumulator.result()


def gemini_content(response: JsonObject) -> JsonObject:
    return object_payload(object_array(response["candidates"])[0]["content"])


def gemini_parts(response: JsonObject) -> list[JsonObject]:
    return object_array(gemini_content(response)["parts"])


def gemini_thought_text(parts: Sequence[JsonObject]) -> str:
    return "".join(
        string_payload(part.get("text", ""))
        for part in parts
        if part.get("thought") is True
    )


def gemini_provider(
    reply: Callable[[httpx.Request], httpx.Response], *, max_attempts: int
) -> GeminiProvider:
    return GeminiProvider(
        make_provider_config(api_key="key", base_url=GEMINI_DEFAULT_BASE),
        admission=immediate_admission(max_attempts=max_attempts),
        transport=httpx.MockTransport(reply),
    )


async def drain_gemini(provider: GeminiProvider) -> None:
    try:
        async for _ in provider.stream_messages(
            messages_ingress(),
            provider_call("public", request_id="matrix"),
        ):
            pass
    finally:
        await provider.cleanup()
