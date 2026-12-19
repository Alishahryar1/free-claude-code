"""Replay fixtures for exercising real provider transports with local responses."""

import json
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager
from typing import Literal, Protocol, overload
from unittest.mock import patch

import httpx
import httpx2

from free_claude_code.application.response_collection import (
    collected_frames,
)
from free_claude_code.core.anthropic import aggregate_anthropic_sse_to_message
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.history_replay import (
    HistoryProtocol,
    ReplayOrigin,
    resolve_messages_replay,
)
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.openai_responses import (
    OpenAIResponsesRequest,
    ResponsesToolPolicy,
)
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.stream_recovery import ContinuationSeed
from free_claude_code.providers.admission import ProviderAdmission
from free_claude_code.providers.anthropic_messages.transport import (
    AnthropicMessagesTransport,
)
from free_claude_code.providers.endpoint_types import EndpointContext, HttpEndpoint
from free_claude_code.providers.history_replay import replay_origin
from free_claude_code.providers.open_router import OpenRouterProvider
from free_claude_code.providers.openai_chat.provider import OpenAIChatProvider
from free_claude_code.providers.openai_responses.transport import (
    OpenAIResponsesTransport,
)
from tests.provider_calls import provider_call
from tests.providers.messages_support import (
    Endpoint,
    messages_events,
    messages_transport,
)
from tests.providers.responses_support import (
    TEST_OPENAI_BASE_URL,
    completed_response,
    responses_client,
    responses_transport,
)
from tests.providers.support import (
    immediate_admission,
    make_provider_config,
)
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_array,
    object_payload,
    string_payload,
)

_DEFAULT_KEY = "a"


def legacy_openai_origin(protocol: Literal["chat", "responses"]) -> ReplayOrigin:
    """Match legacy records to the default SDK connection in history_harness."""
    return replay_origin(
        "TEST_RESPONSES" if protocol == "responses" else "OPENROUTER",
        protocol,
        "actual-returned",
        endpoint=HttpEndpoint(TEST_OPENAI_BASE_URL, {}, api_key=_DEFAULT_KEY),
    )


def native_reasoning(protocol: str) -> JsonObject:
    if protocol == "responses":
        return {
            "type": "reasoning",
            "id": "rs_a:rs_b",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": "Find 17."}],
            "encrypted_content": "opaque-original",
            "extension": {"keep": 17},
        }
    if protocol == "messages":
        return {
            "type": "thinking",
            "thinking": "Find 17.",
            "signature": "opaque-original",
            "extension": {"keep": 17},
        }
    return {
        "reasoning_details": [
            {"type": "reasoning.text", "text": "Find 17.", "index": 0},
            {
                "type": "reasoning.encrypted",
                "data": "opaque-original",
                "format": "native-test",
                "index": 1,
                "extension": {"keep": 17},
            },
        ]
    }


def events_for(protocol: str) -> list[JsonObject]:
    native = native_reasoning(protocol)
    if protocol == "messages":
        events = messages_events()
        return [
            events[0],
            {"type": "content_block_start", "index": 0, "content_block": native},
            {"type": "content_block_stop", "index": 0},
            *events[-2:],
        ]
    if protocol == "responses":
        completed = completed_response(model="actual-returned")
        completed["output"] = [native]
        return [
            {
                "type": "response.created",
                "sequence_number": 0,
                "response": {**completed, "status": "in_progress", "output": []},
            },
            {
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    **native,
                    "status": "in_progress",
                    "encrypted_content": None,
                    "summary": [],
                },
            },
            {
                "type": "response.reasoning_summary_text.delta",
                "sequence_number": 2,
                "item_id": native["id"],
                "output_index": 0,
                "summary_index": 0,
                "delta": "Find 17.",
            },
            {
                "type": "response.output_item.done",
                "sequence_number": 3,
                "output_index": 0,
                "item": native,
            },
            {"type": "response.completed", "sequence_number": 4, "response": completed},
        ]
    return [
        {
            "id": "chat_test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "actual-returned",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        for delta, finish in [
            (
                {"role": "assistant", "reasoning_details": native["reasoning_details"]},
                None,
            ),
            ({"content": "17"}, "stop"),
        ]
    ]


class HistorySend(Protocol):
    def __call__(
        self,
        wire: str,
        history: object,
        *,
        tools: object = None,
        model: str = "requested",
        continuation: ContinuationSeed | None = None,
        reasoning: ReasoningPolicy | None = None,
        endpoint_context: EndpointContext | None = None,
    ) -> AsyncIterator[StreamOutput]: ...


type _CapturedRequests = list[JsonObject]


type _ResponseBody = JsonValue | httpx.AsyncByteStream | httpx2.AsyncByteStream
type _Responder = Callable[[_CapturedRequests], tuple[int, _ResponseBody]]


type _Harness[T] = tuple[HistorySend, _CapturedRequests, T]


@overload
@asynccontextmanager
def history_harness(
    protocol: Literal["messages"],
    responder: _Responder | None = None,
    *,
    key: str = _DEFAULT_KEY,
    chat_provider_factory: Callable[[], OpenAIChatProvider] | None = None,
    max_attempts: int = 5,
    admission: ProviderAdmission | None = None,
) -> AsyncGenerator[_Harness[AnthropicMessagesTransport]]: ...


@overload
@asynccontextmanager
def history_harness(
    protocol: Literal["responses"],
    responder: _Responder | None = None,
    *,
    key: str = _DEFAULT_KEY,
    chat_provider_factory: Callable[[], OpenAIChatProvider] | None = None,
    max_attempts: int = 5,
    tool_policy: ResponsesToolPolicy = ResponsesToolPolicy(),
    admission: ProviderAdmission | None = None,
) -> AsyncGenerator[_Harness[OpenAIResponsesTransport]]: ...


@overload
@asynccontextmanager
def history_harness[T: OpenAIChatProvider](
    protocol: Literal["chat"],
    responder: _Responder | None = None,
    *,
    key: str = _DEFAULT_KEY,
    chat_provider_factory: Callable[[], T],
    max_attempts: int = 5,
    admission: ProviderAdmission | None = None,
) -> AsyncGenerator[_Harness[T]]: ...


@overload
@asynccontextmanager
def history_harness(
    protocol: Literal["chat"],
    responder: _Responder | None = None,
    *,
    key: str = _DEFAULT_KEY,
    chat_provider_factory: None = None,
    max_attempts: int = 5,
    admission: ProviderAdmission | None = None,
) -> AsyncGenerator[_Harness[OpenRouterProvider]]: ...


@overload
@asynccontextmanager
def history_harness(
    protocol: str,
    responder: _Responder | None = None,
    *,
    key: str = _DEFAULT_KEY,
    chat_provider_factory: Callable[[], OpenAIChatProvider] | None = None,
    max_attempts: int = 5,
    admission: ProviderAdmission | None = None,
) -> AsyncGenerator[
    _Harness[AnthropicMessagesTransport | OpenAIResponsesTransport | OpenAIChatProvider]
]: ...


@asynccontextmanager
async def history_harness(
    protocol: str,
    responder: _Responder | None = None,
    *,
    key: str = _DEFAULT_KEY,
    chat_provider_factory: Callable[[], OpenAIChatProvider] | None = None,
    max_attempts: int = 5,
    tool_policy: ResponsesToolPolicy = ResponsesToolPolicy(),
    admission: ProviderAdmission | None = None,
) -> AsyncGenerator[
    _Harness[AnthropicMessagesTransport | OpenAIResponsesTransport | OpenAIChatProvider]
]:
    bodies: _CapturedRequests = []

    def response_parts(
        request: httpx.Request | httpx2.Request,
    ) -> tuple[int, _ResponseBody]:
        bodies.append(object_payload(decode_object(request.content)))
        return (
            responder(bodies) if responder is not None else (200, events_for(protocol))
        )

    def sse_text(payload: _ResponseBody) -> str:
        assert isinstance(payload, Iterable)
        frames: list[str] = []
        for event in payload:
            assert isinstance(event, dict)
            name = f"event: {event['type']}\n" if protocol == "messages" else ""
            frames.append(f"{name}data: {json.dumps(event)}\n\n")
        return "".join(frames)

    def reply_messages(request: httpx.Request) -> httpx.Response:
        status, payload = response_parts(request)
        if status != 200:
            return httpx.Response(status, json={"error": payload})
        if isinstance(payload, httpx.AsyncByteStream):
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=payload
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_text(payload),
        )

    def reply_openai(request: httpx2.Request) -> httpx2.Response:
        status, payload = response_parts(request)
        if status != 200:
            return httpx2.Response(status, json={"error": payload})
        if isinstance(payload, httpx2.AsyncByteStream):
            return httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, stream=payload
            )
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_text(payload),
        )

    messages_endpoint = None
    if protocol == "messages":
        client = httpx.AsyncClient(transport=httpx.MockTransport(reply_messages))
        provider = messages_transport(
            client,
            admission
            if admission is not None
            else immediate_admission(max_attempts=max_attempts),
        )
        messages_endpoint = Endpoint()
        messages_endpoint.token = key
    else:
        client = responses_client(reply_openai, api_key=key)
        if protocol == "responses":
            provider = responses_transport(
                client,
                max_attempts=max_attempts,
                admission=admission,
                tool_policy=tool_policy,
            )
        else:
            with patch(
                "free_claude_code.providers.openai_chat.client.AsyncOpenAI",
                return_value=client,
            ):
                provider = (
                    chat_provider_factory()
                    if chat_provider_factory is not None
                    else OpenRouterProvider(
                        make_provider_config(
                            api_key=key, base_url=TEST_OPENAI_BASE_URL
                        ),
                        admission=admission
                        if admission is not None
                        else immediate_admission(max_attempts=max_attempts),
                    )
                )

    def stream(
        wire: str,
        history: object,
        *,
        tools: object = None,
        model: str = "requested",
        continuation: ContinuationSeed | None = None,
        reasoning: ReasoningPolicy | None = None,
        endpoint_context: EndpointContext | None = None,
    ) -> AsyncIterator[StreamOutput]:
        if reasoning is None:
            reasoning = (
                ReasoningPolicy.provider_default()
                if protocol == "messages"
                else ReasoningPolicy.on()
            )
        call = provider_call(
            "public-alias",
            request_id="history-test",
            reasoning=reasoning,
            continuation=continuation,
        )
        endpoint = (
            endpoint_context if endpoint_context is not None else messages_endpoint
        )
        if wire == "responses":
            responses_request = OpenAIResponsesRequest.model_validate(
                {"model": model, "input": history, "tools": tools}
            )
            if isinstance(provider, AnthropicMessagesTransport):
                assert endpoint is not None
                return provider.stream_responses(
                    responses_request, call, endpoint_context=endpoint
                )
            if isinstance(provider, OpenAIResponsesTransport):
                return provider.stream_responses(
                    responses_request, call, endpoint_context=endpoint
                )
            if endpoint is None:
                return provider.stream_responses(responses_request, call)
            # Chat providers own their endpoint; a test context goes to the transport.
            return provider._chat.stream_responses(
                responses_request, call, endpoint_context=endpoint
            )

        messages_request = MessagesRequest.model_validate(
            {"model": model, "messages": history, "tools": tools}
        )
        if isinstance(provider, AnthropicMessagesTransport):
            assert endpoint is not None
            return provider.stream_messages(
                messages_request, call, endpoint_context=endpoint
            )
        if isinstance(provider, OpenAIResponsesTransport):
            return provider.stream_messages(
                messages_request, call, endpoint_context=endpoint
            )
        if endpoint is None:
            return provider.stream_messages(messages_request, call)
        return provider._chat.stream_messages(
            messages_request, call, endpoint_context=endpoint
        )

    try:
        yield stream, bodies, provider
    finally:
        if isinstance(client, httpx.AsyncClient):
            await client.aclose()
        else:
            await client.close()


async def saved_reply(
    stream: AsyncIterator[StreamOutput], wire: HistoryProtocol
) -> list[JsonObject]:
    frames = collected_frames(stream, protocol=wire)
    if wire == "messages":
        message, error, saw_stop = await aggregate_anthropic_sse_to_message(frames)
        assert error is None and saw_stop
        return [{"role": "assistant", "content": message["content"]}]
    events = parse_sse_text("".join([event async for event in frames]))
    return object_array(object_payload(events[-1].data["response"])["output"])


def reasoning_carrier(history: list[JsonObject], wire: str) -> str:
    if wire == "responses":
        return next(
            string_payload(item["encrypted_content"])
            for item in history
            if item.get("type") == "reasoning" and bool(item.get("encrypted_content"))
        )
    return next(
        string_payload(block.get("signature", block.get("data")))
        for block in resolve_messages_replay(array_payload(history[0]["content"]))
        if isinstance(block, dict)
        and block["type"] in {"thinking", "redacted_thinking"}
        and bool(block.get("signature", block.get("data")))
    )


def chat_reasoning_events(
    deltas: Sequence[Mapping[str, JsonValue]],
) -> list[JsonObject]:
    template = events_for("chat")[0]
    return [
        {**template, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        for delta in deltas
    ] + [events_for("chat")[-1]]
