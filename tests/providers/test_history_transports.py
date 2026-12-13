"""History crosses the real SDK/HTTP and both public presentation boundaries."""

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
from copy import deepcopy
from typing import Literal, Protocol, overload, override
from unittest.mock import AsyncMock, patch

import httpx
import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.application.execution import ProviderExecutor
from free_claude_code.application.ports import ProviderCall
from free_claude_code.application.response_collection import (
    WireProtocol,
    collected_frames,
)
from free_claude_code.core.anthropic import aggregate_anthropic_sse_to_message
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.history_replay import (
    HistoryProtocol,
    ReplayOrigin,
    ReplayRecord,
    decode_replay,
    encode_replay,
    readable_reasoning,
    resolve_messages_replay,
)
from free_claude_code.core.json_types import JsonObject, JsonValue, load_json_value
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.stream_recovery import ContinuationSeed
from free_claude_code.providers.anthropic_messages.transport import (
    AnthropicMessagesTransport,
)
from free_claude_code.providers.endpoint_types import EndpointContext
from free_claude_code.providers.history_replay import replay_origin
from free_claude_code.providers.open_router import OpenRouterProvider
from free_claude_code.providers.openai_chat.provider import OpenAIChatProvider
from free_claude_code.providers.openai_responses.transport import (
    OpenAIResponsesTransport,
)
from tests.application.test_execution import (
    ControlledProvider,
    _routed_request,
    _target,
)
from tests.provider_calls import provider_call
from tests.providers.support import (
    immediate_admission,
    make_provider_config,
    without_empty_reasoning,
)
from tests.providers.test_anthropic_messages_transport import Endpoint, _events
from tests.providers.test_anthropic_messages_transport import (
    _transport as messages_transport,
)
from tests.providers.test_openai_responses_transport import _client, _completed_response
from tests.providers.test_openai_responses_transport import (
    _transport as responses_transport,
)
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_array,
    object_payload,
    string_payload,
)


def _native(protocol: str) -> JsonObject:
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


def protected_block(protocol: str, provider: str) -> JsonObject:
    if protocol == "messages":
        return _native("messages")
    if protocol == "responses":
        record = ReplayRecord(
            ReplayOrigin(provider, "responses", "", "", "requested"),
            _native("responses"),
        )
    else:
        record = ReplayRecord(
            ReplayOrigin(provider, "chat", "", "", "requested"),
            {
                "reasoning_details": [
                    {"type": "reasoning.encrypted", "data": "opaque-original"}
                ]
            },
        )
    return {"type": "redacted_thinking", "data": encode_replay(record)}


def chat_details(carrier: object) -> list[JsonObject]:
    record = decode_replay(string_payload(carrier))
    assert record.origin.protocol == "chat"
    return object_array(record.native["reasoning_details"])


def _events_for(protocol: str) -> list[JsonObject]:
    native = _native(protocol)
    if protocol == "messages":
        events = _events()
        return [
            events[0],
            {"type": "content_block_start", "index": 0, "content_block": native},
            {"type": "content_block_stop", "index": 0},
            *events[-2:],
        ]
    if protocol == "responses":
        completed = _completed_response(model="actual-returned")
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


class _Send(Protocol):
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
type _Responder = Callable[[_CapturedRequests], tuple[int, object]]
type _Harness[T] = tuple[_Send, _CapturedRequests, T]


@overload
@asynccontextmanager
def _harness(
    protocol: Literal["messages"],
    responder: _Responder | None = None,
    *,
    key: str = "a",
    chat_provider_factory: Callable[[], OpenAIChatProvider] | None = None,
    max_attempts: int = 5,
) -> AsyncGenerator[_Harness[AnthropicMessagesTransport]]: ...


@overload
@asynccontextmanager
def _harness(
    protocol: Literal["responses"],
    responder: _Responder | None = None,
    *,
    key: str = "a",
    chat_provider_factory: Callable[[], OpenAIChatProvider] | None = None,
    max_attempts: int = 5,
) -> AsyncGenerator[_Harness[OpenAIResponsesTransport]]: ...


@overload
@asynccontextmanager
def _harness[T: OpenAIChatProvider](
    protocol: Literal["chat"],
    responder: _Responder | None = None,
    *,
    key: str = "a",
    chat_provider_factory: Callable[[], T],
    max_attempts: int = 5,
) -> AsyncGenerator[_Harness[T]]: ...


@overload
@asynccontextmanager
def _harness(
    protocol: Literal["chat"],
    responder: _Responder | None = None,
    *,
    key: str = "a",
    chat_provider_factory: None = None,
    max_attempts: int = 5,
) -> AsyncGenerator[_Harness[OpenRouterProvider]]: ...


@overload
@asynccontextmanager
def _harness(
    protocol: str,
    responder: _Responder | None = None,
    *,
    key: str = "a",
    chat_provider_factory: Callable[[], OpenAIChatProvider] | None = None,
    max_attempts: int = 5,
) -> AsyncGenerator[
    _Harness[AnthropicMessagesTransport | OpenAIResponsesTransport | OpenAIChatProvider]
]: ...


@asynccontextmanager
async def _harness(
    protocol: str,
    responder: _Responder | None = None,
    *,
    key: str = "a",
    chat_provider_factory: Callable[[], OpenAIChatProvider] | None = None,
    max_attempts: int = 5,
) -> AsyncGenerator[
    _Harness[AnthropicMessagesTransport | OpenAIResponsesTransport | OpenAIChatProvider]
]:
    bodies: _CapturedRequests = []

    def response_parts(request: httpx.Request | httpx2.Request) -> tuple[int, object]:
        bodies.append(object_payload(decode_object(request.content)))
        return responder(bodies) if responder else (200, _events_for(protocol))

    def sse_text(payload: object) -> str:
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
            client, immediate_admission(max_attempts=max_attempts)
        )
        messages_endpoint = Endpoint()
        messages_endpoint.token = key
    else:
        client = _client(reply_openai, api_key=key)
        if protocol == "responses":
            provider = responses_transport(client, max_attempts=max_attempts)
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
                            api_key=key, base_url="https://provider.invalid/v1"
                        ),
                        admission=immediate_admission(max_attempts=max_attempts),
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


async def _saved_reply(
    stream: AsyncIterator[StreamOutput], wire: HistoryProtocol
) -> list[JsonObject]:
    frames = collected_frames(stream, protocol=wire)
    if wire == "messages":
        message, error, saw_stop = await aggregate_anthropic_sse_to_message(frames)
        assert error is None and saw_stop
        return [{"role": "assistant", "content": message["content"]}]
    events = parse_sse_text("".join([event async for event in frames]))
    return object_array(object_payload(events[-1].data["response"])["output"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("finish_reason", "stop_reason"), [("stop", "refusal"), ("length", "max_tokens")]
)
@pytest.mark.parametrize("unfinished_tool", [False, True])
async def test_chat_to_messages_preserves_explicit_refusal(
    finish_reason: str, stop_reason: str, unfinished_tool: bool
) -> None:
    refusal = "I can't answer that."
    payload = _events_for("chat")[-1]
    object_array(payload["choices"])[0]["delta"] = {"refusal": refusal}
    object_array(payload["choices"])[0]["finish_reason"] = finish_reason
    events = [payload]
    if unfinished_tool:
        events.insert(
            0,
            {
                **payload,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_partial",
                                    "type": "function",
                                    "function": {"arguments": "{"},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
        )
    async with _harness("chat", lambda _: (200, events)) as (send, _, _):
        reply, error, complete = await aggregate_anthropic_sse_to_message(
            collected_frames(
                send("messages", [{"role": "user", "content": "Request"}]),
                protocol="messages",
            )
        )
    assert complete and error is None
    assert reply["stop_reason"] == stop_reason
    assert reply["content"] == [{"type": "text", "text": refusal}]


@pytest.mark.asyncio
async def test_chat_refusal_is_not_sent_as_ordinary_responses_text() -> None:
    payload = _events_for("chat")[-1]
    object_array(payload["choices"])[0]["delta"] = {"refusal": "I can't answer that."}
    async with _harness("chat", lambda _: (200, [payload])) as (send, _, _):
        events = [
            frame
            async for frame in collected_frames(
                send("responses", [{"role": "user", "content": "Request"}]),
                protocol="responses",
            )
        ]
    parsed = parse_sse_text("".join(events))
    assert parsed[-1].event == "response.completed"
    assert all(
        not string_payload(event.data["delta"]).strip()
        for event in parsed
        if event.event == "response.output_text.delta"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("opaque_only", [False, True])
async def test_responses_messages_roundtrip_preserves_bound_reasoning(
    opaque_only: bool,
) -> None:
    native = [
        {
            "type": "reasoning",
            "id": f"rs_original_{i}",
            "summary": []
            if opaque_only
            else [{"type": "summary_text", "text": f"Plan {i}."}],
            "content": [],
            "encrypted_content": f"cipher-bound-to-original-{i}",
        }
        for i in range(2)
    ]
    completed = _completed_response(model="requested")
    completed["output"] = native
    events: list[JsonObject] = [
        {"type": "response.created", "response": {**completed, "output": []}},
        *[
            {"type": "response.output_item.done", "output_index": i, "item": item}
            for i, item in enumerate(native)
        ],
        {"type": "response.completed", "response": completed},
    ]

    def responder(bodies: list[JsonObject]):
        if len(bodies) > 1:
            replayed = [
                x
                for x in object_array(bodies[-1]["input"])
                if x.get("type") == "reasoning"
            ]
            assert replayed == native
        return 200, events

    async with _harness("responses", responder) as (send, bodies, _):
        saved = await _saved_reply(
            send("messages", [{"role": "user", "content": "hello"}]), "messages"
        )
        history = load_json_value(
            json.dumps([*saved, {"role": "user", "content": "continue"}])
        )
        original = deepcopy(history)
        await _saved_reply(send("messages", history), "messages")
        assert history == original
        assert len(bodies) == 2


def _carrier(history: list[JsonObject], wire: str) -> str:
    if wire == "responses":
        return next(
            string_payload(item["encrypted_content"])
            for item in history
            if item.get("type") == "reasoning" and item.get("encrypted_content")
        )
    return next(
        string_payload(block.get("signature", block.get("data")))
        for block in resolve_messages_replay(array_payload(history[0]["content"]))
        if isinstance(block, dict)
        and block["type"] in {"thinking", "redacted_thinking"}
        and block.get("signature", block.get("data"))
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("max_attempts", [2, 5])
async def test_native_history_recovers_named_rejections_within_budget(
    max_attempts: int,
) -> None:
    history: list[JsonObject] = [
        {
            "type": "reasoning",
            "id": "rs_first",
            "encrypted_content": "old-first",
            "summary": [],
        },
        {"role": "assistant", "content": "Keep first context"},
        {
            "type": "reasoning",
            "id": "rs_second",
            "encrypted_content": "old-second",
            "summary": [],
        },
        {"role": "assistant", "content": "Keep second context"},
        {"role": "assistant", "content": "Keep answer"},
        {"role": "user", "content": "continue"},
    ]
    original = deepcopy(history)

    def responder(bodies: list[JsonObject]):
        body = bodies[-1]
        items = [
            x
            for x in object_array(without_empty_reasoning(body["input"]))
            if x.get("type") == "reasoning"
        ]
        for item in items:
            assert "content" not in item
        for text in ("Keep first context", "Keep second context", "Keep answer"):
            assert json.dumps(body).count(text) == 1
        if items:
            return 400, {
                "code": "invalid_encrypted_content",
                "param": None,
                "message": f"The encrypted content for item {items[0]['id']} could not be verified. Reason: Encrypted content item_id did not match the target item id.",
            }
        return 200, _events_for("responses")

    async with _harness("responses", responder, max_attempts=max_attempts) as (
        send,
        bodies,
        _,
    ):
        if max_attempts == 2:
            with pytest.raises(ExecutionFailure):
                await _saved_reply(send("responses", history), "responses")
        else:
            await _saved_reply(send("responses", history), "responses")
        assert len(bodies) == min(max_attempts, 3)
        assert [
            object_payload(x)["encrypted_content"]
            for x in object_array(bodies[1]["input"])
            if x.get("type") == "reasoning"
        ] == ["old-second"]
        assert history == original


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["responses", "messages", "chat"])
@pytest.mark.parametrize("wire", ["responses", "messages"])
async def test_legacy_provider_a_b_a_preserves_exact_native_history(
    protocol: WireProtocol, wire: WireProtocol
) -> None:
    async with _harness(protocol) as (send, bodies, provider):
        if protocol == "messages":
            endpoint = Endpoint()
            endpoint.token = "a"
            origin = replay_origin(
                "test/messages",
                "messages",
                "native",
                endpoint=await endpoint.endpoint(),
            )
        else:
            origin = replay_origin(
                "TEST_RESPONSES" if protocol == "responses" else "OPENROUTER",
                protocol,
                "actual-returned",
                client=provider._client
                if isinstance(provider._client, AsyncOpenAI)
                else None,
            )
        carrier = encode_replay(ReplayRecord(origin, _native(protocol)))
        saved = (
            [{**_native(protocol), "encrypted_content": carrier}]
            if wire == "responses" and protocol == "responses"
            else [{"type": "reasoning", "summary": [], "encrypted_content": carrier}]
            if wire == "responses"
            else [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "Find 17.",
                            "signature": carrier,
                        }
                    ],
                }
            ]
        )
        record = decode_replay(_carrier(saved, wire))
        assert record.native == _native(protocol)
        assert record.origin.model == (
            "native" if protocol == "messages" else "actual-returned"
        )
        assert record.origin.model != "public-alias"
        history = load_json_value(
            json.dumps([*saved, {"role": "user", "content": "continue"}])
        )
        original = deepcopy(history)
        async with _harness(protocol, key="b") as (foreign, foreign_bodies, _):
            await _saved_reply(foreign(wire, history), wire)
            foreign_wire = json.dumps(foreign_bodies[-1])
            assert (
                "opaque-original" not in foreign_wire
                and "fcc:history" not in foreign_wire
            )
            assert ("Find 17." in foreign_wire) == (
                wire == "messages" or protocol == "responses"
            )
        await _saved_reply(send(wire, history), wire)
        if protocol == "responses":
            assert array_payload(bodies[-1]["input"])[0] == _native(protocol)
        elif protocol == "messages":
            assert array_payload(
                object_payload(array_payload(bodies[-1]["messages"])[0])["content"]
            )[0] == _native(protocol)
        else:
            assert (
                object_payload(array_payload(bodies[-1]["messages"])[0])[
                    "reasoning_details"
                ]
                == _native(protocol)["reasoning_details"]
            )
        assert history == original


@pytest.mark.asyncio
async def test_legacy_responses_id_then_cipher_rejection_recovers_without_changing_effort() -> (
    None
):
    wire = "responses"

    def responder(bodies: list[JsonObject]):
        if len(bodies) == 1:
            return 400, {
                "code": "invalid_value",
                "param": "input[0].id",
                "message": "Invalid 'input[0].id': 'rs_a:rs_b'. Expected an ID that contains letters, numbers, underscores, or dashes.",
            }
        if len(bodies) == 2:
            return 400, {
                "code": "invalid_encrypted_content",
                "param": "input[0].encrypted_content",
                "message": "The encrypted content could not be verified.",
            }
        return 200, _events_for("responses")

    history = [
        _native("responses"),
        {"role": "assistant", "content": "17"},
        {"role": "user", "content": "continue"},
    ]
    original = deepcopy(history)
    async with _harness("responses", responder) as (send, bodies, _):
        await _saved_reply(send(wire, history), wire)
        assert len(bodies) == 3
        assert ":" not in string_payload(object_array(bodies[1]["input"])[0]["id"])
        assert (
            object_array(bodies[1]["input"])[0]["encrypted_content"]
            == "opaque-original"
        )
        assert object_array(without_empty_reasoning(bodies[2]["input"]))[0] == {
            "role": "assistant",
            "content": "Find 17.",
        }
        assert all(body["reasoning"] == bodies[0]["reasoning"] for body in bodies)
        assert history == original


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["responses", "messages", "chat"])
async def test_explicit_legacy_rejection_corrects_only_history_before_commit(
    protocol: str,
) -> None:
    def responder(bodies: list[JsonObject]):
        if len(bodies) == 1:
            return 400, {
                "code": "invalid_encrypted_content"
                if protocol != "messages"
                else "invalid_signature",
                "message": "The encrypted content or signature could not be verified.",
            }
        return 200, _events_for(protocol)

    block = protected_block(
        protocol, "TEST_RESPONSES" if protocol == "responses" else "OPENROUTER"
    )
    history = [
        {"role": "assistant", "content": [block, {"type": "text", "text": "17"}]},
        {"role": "user", "content": "continue"},
    ]
    original = deepcopy(history)
    async with _harness(protocol, responder) as (send, bodies, _):
        await _saved_reply(send("messages", history), "messages")
        assert len(bodies) == 2
        assert "opaque-original" in json.dumps(bodies[0])
        assert "opaque-original" not in json.dumps(bodies[1])
        assert "17" in json.dumps(bodies[1])
        assert history == original


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["responses", "messages", "chat"])
@pytest.mark.parametrize("committed", [False, True])
async def test_stream_history_rejection_respects_the_public_commit_boundary(
    protocol: str, committed: bool
) -> None:
    visible = "already visible"
    error = {
        "code": "invalid_signature"
        if protocol == "messages"
        else "invalid_encrypted_content",
        "type": "invalid_request_error",
        "message": "The encrypted content or signature could not be verified.",
    }

    def responder(bodies: list[JsonObject]):
        if len(bodies) > 1:
            return 200, _events_for(protocol)
        if protocol == "messages":
            events = _events(visible)[:3] if committed else _events()[:1]
            return 200, [*events, {"type": "error", "error": error}]
        if protocol == "responses":
            events = _events_for(protocol)[:1]
            if committed:
                events.append(
                    {
                        "type": "response.output_text.delta",
                        "sequence_number": 1,
                        "item_id": "text",
                        "content_index": 0,
                        "output_index": 0,
                        "delta": visible,
                        "logprobs": [],
                    }
                )
            return 200, [*events, {**error, "type": "error", "sequence_number": 2}]
        events = []
        if committed:
            chunk = deepcopy(_events_for(protocol)[-1])
            array_payload(chunk["choices"])[0] = {
                "index": 0,
                "delta": {"content": visible},
                "finish_reason": None,
            }
            events.append(chunk)
        return 200, [*events, {"error": error}]

    block = protected_block(
        protocol, "TEST_RESPONSES" if protocol == "responses" else "OPENROUTER"
    )
    history = [
        {"role": "assistant", "content": [block, {"type": "text", "text": "17"}]},
        {"role": "user", "content": "continue"},
    ]
    async with _harness(protocol, responder) as (send, bodies, _):
        if committed:
            from tests.api.test_tool_call_buffer import _response

            response = await _response("messages", send("messages", history))
            try:
                output = "".join([str(chunk) async for chunk in response.body_iterator])
            finally:
                await response.aclose()
            assert visible in output
            assert any(event.event == "error" for event in parse_sse_text(output))
            assert len(bodies) == 1
        else:
            await _saved_reply(send("messages", history), "messages")
            assert len(bodies) == 2
            assert "opaque-original" not in json.dumps(bodies[1])


@pytest.mark.asyncio
async def test_successful_fallback_labels_private_state_and_gets_unmodified_input() -> (
    None
):
    class MutatingPrimary(ControlledProvider):
        @override
        async def stream_messages(
            self, request: MessagesRequest | OpenAIResponsesRequest, call: ProviderCall
        ):
            assert isinstance(request, MessagesRequest)
            request.messages[0].content = "primary mutation"
            async for event in super().stream_messages(request, call):
                yield event

    primary = MutatingPrimary(
        [ExecutionFailure(FailureKind.UNAVAILABLE, 503, "unavailable", True)]
    )
    bodies = []

    def reply(request: httpx2.Request):
        bodies.append(object_payload(decode_object(request.content)))
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="".join(
                f"data: {json.dumps(event)}\n\n" for event in _events_for("chat")
            ),
        )

    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI",
        return_value=_client(reply),
    ):
        provider = OpenRouterProvider(
            make_provider_config(
                api_key="fallback-key", base_url="https://provider.invalid/v1"
            ),
            admission=immediate_admission(),
        )
    routed = _routed_request(_target("open_router", "fallback-model"))
    original = routed.request.model_dump()

    def resolve_provider(name: str, _api_key_number: int):
        return primary if name == "provider" else provider

    executor = ProviderExecutor(
        AsyncMock(side_effect=resolve_provider),
    )
    try:
        saved = await _saved_reply(
            executor.stream_messages(
                routed, raw_log_payload=dict, request_id="actual-fallback"
            ),
            "messages",
        )
        assert chat_details(_carrier(saved, "messages")) == object_array(
            _native("chat")["reasoning_details"]
        )
        assert object_array(bodies[0]["messages"])[0]["content"] == "hello"
        assert routed.request.model_dump() == original
    finally:
        await provider._client.close()


@pytest.mark.asyncio
async def test_history_corrections_exhaust_the_shared_attempt_budget() -> None:
    history: list[JsonObject] = [
        {
            "type": "reasoning",
            "id": f"rs_{index}",
            "summary": [],
            "encrypted_content": f"opaque{index}",
        }
        for index in range(7)
    ]
    history += [{"role": "user", "content": "continue"}]
    original = deepcopy(history)

    def responder(bodies: object):
        return 400, {
            "code": "invalid_encrypted_content",
            "param": "input[0].encrypted_content",
            "message": "The encrypted content could not be verified.",
        }

    async with _harness("responses", responder) as (send, bodies, _):
        with pytest.raises(ExecutionFailure):
            await _saved_reply(send("responses", history), "responses")
        assert len(bodies) == 5
        assert [len(object_array(body["input"])) for body in bodies] == [8, 7, 6, 5, 4]
        assert history == original


def _chat_reasoning_events(deltas: Sequence[Mapping[str, JsonValue]]):
    template = _events_for("chat")[0]
    return [
        {**template, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        for delta in deltas
    ] + [_events_for("chat")[-1]]


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("fragmented", [False, True])
@pytest.mark.parametrize(
    ("prefix", "suffix", "finish", "has_tool"),
    [
        ("<", "17", "stop", False),
        ("<th", "ink>inline</think>17", "stop", False),
        (
            "<tool_call>",
            "<function=lookup><parameter=query>x</parameter></function></tool_call>",
            "stop",
            False,
        ),
        (
            "● <function=lookup>",
            "<parameter=query>x</parameter></function>",
            "stop",
            False,
        ),
        ("<", None, "tool_calls", True),
        ("<", "", "length", False),
        ("<think>", "", "stop", False),
    ],
    ids=[
        "text",
        "thinking",
        "function-tag",
        "heuristic-tool",
        "native-tool",
        "length",
        "thinking-end",
    ],
)
async def test_chat_buffered_content_preserves_reasoning_through_next_request(
    wire: WireProtocol,
    fragmented: bool,
    prefix: str,
    suffix: str | None,
    finish: str,
    has_tool: bool,
) -> None:
    first = {"type": "reasoning.encrypted", "data": "first", "index": 0}
    second = {
        "type": "reasoning.encrypted",
        "data": "second",
        "index": 0 if fragmented else 1,
    }
    expected = [{**first, "data": "firstsecond"}] if fragmented else [first, second]
    deltas = [
        {"reasoning_content": "Plan.", "reasoning_details": [first]},
        {"content": prefix},
        {"reasoning_details": [second]},
        {"content": suffix}
        if suffix is not None
        else {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_lookup",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"query":"x"}'},
                }
            ]
        },
    ]
    events = _chat_reasoning_events(deltas)
    events[-1]["choices"][0].update(delta={}, finish_reason=finish)
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }

    def send(history: list[JsonObject]):
        if wire == "messages":
            return provider.stream_messages(
                MessagesRequest.model_validate(
                    {
                        "model": "requested",
                        "messages": history,
                        "tools": [{"name": "lookup", "input_schema": schema}],
                    }
                ),
                provider_call("requested", reasoning=ReasoningPolicy.on()),
            )
        return provider.stream_responses(
            OpenAIResponsesRequest.model_validate(
                {
                    "model": "requested",
                    "input": history,
                    "tools": [
                        {"type": "function", "name": "lookup", "parameters": schema}
                    ],
                }
            ),
            provider_call("requested", reasoning=ReasoningPolicy.on()),
        )

    async with _harness("chat", lambda bodies: (200, events)) as (_, bodies, provider):
        saved = await _saved_reply(send([{"role": "user", "content": "hello"}]), wire)
        assert "Plan." in json.dumps(saved)
        assert chat_details(_carrier(saved, wire)) == expected
        history = deepcopy(saved)
        blocks = object_array(saved[0]["content"]) if wire == "messages" else saved
        calls = [
            block
            for block in blocks
            if object_payload(block)["type"] in {"tool_use", "function_call"}
        ]
        assert len(calls) == int(has_tool)
        for call in calls:
            assert object_payload(call)["name"] == "lookup"
            if wire == "messages":
                assert object_payload(call)["input"] == {"query": "x"}
                history.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": object_payload(call)["id"],
                                "content": "result",
                            }
                        ],
                    }
                )
            else:
                assert json.loads(
                    string_payload(object_payload(call)["arguments"])
                ) == {"query": "x"}
                history.append(
                    {
                        "type": "function_call_output",
                        "call_id": object_payload(call)["call_id"],
                        "output": "result",
                    }
                )
        history.append({"role": "user", "content": "next"})
        original = deepcopy(history)
        await _saved_reply(send(history), wire)
        assert len(bodies) == 2
        assert [
            detail.get("data", detail.get("signature"))
            for message in object_array(bodies[-1]["messages"])
            for detail in object_array(message.get("reasoning_details", []))
        ] == [detail["data"] for detail in expected]
        assert json.dumps(bodies[-1]).count("Plan.") == 1
        assert history == original


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_chat_encrypted_only_completion_does_not_add_blank_text(
    wire: WireProtocol,
) -> None:
    details = [{"type": "reasoning.encrypted", "data": "opaque-only", "index": 0}]
    events = _chat_reasoning_events([{"reasoning_details": details}])
    events[-1]["choices"][0]["delta"] = {}
    async with _harness("chat", lambda bodies: (200, events)) as (send, _, _):
        saved = await _saved_reply(
            send(wire, [{"role": "user", "content": "hello"}]), wire
        )
    assert chat_details(_carrier(saved, wire)) == details
    blocks = object_array(saved[0]["content"]) if wire == "messages" else saved
    assert [object_payload(block)["type"] for block in blocks] == [
        "redacted_thinking" if wire == "messages" else "reasoning"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("committed", [False, True])
async def test_chat_pending_reasoning_is_discarded_on_failure_or_retry(
    wire: WireProtocol, committed: bool
) -> None:
    text = "Plan."
    first = {"type": "reasoning.encrypted", "data": "first", "index": 0}
    second = {"type": "reasoning.encrypted", "data": "second", "index": 1}
    readable = (
        [{"type": "reasoning.text", "text": text, "index": 2}] if committed else []
    )
    events = _chat_reasoning_events(
        [
            {"reasoning_content": text, "reasoning_details": [first, *readable]},
            {"content": "<"},
            {"reasoning_details": [second]},
        ]
    )[:-1]
    # A cutoff retries before commitment; a terminal API error closes visible output.
    if committed:
        events.append(
            {"error": {"type": "invalid_request_error", "message": "stream failed"}}
        )

    def responder(bodies: list[JsonObject]):
        return 200, events if len(bodies) == 1 else _events_for("chat")

    async with _harness("chat", responder) as (send, bodies, _):
        stream = send(wire, [{"role": "user", "content": "hello"}])
        if not committed:
            saved = await _saved_reply(stream, wire)
            assert len(bodies) == 2
            assert chat_details(_carrier(saved, wire)) == object_array(
                _native("chat")["reasoning_details"]
            )
            return
        from tests.api.test_tool_call_buffer import _response

        response = await _response(wire, stream)
        try:
            output = "".join([str(chunk) async for chunk in response.body_iterator])
        finally:
            await response.aclose()
        if wire == "messages":

            async def replay_frames():
                yield output

            message, _, saw_stop = await aggregate_anthropic_sse_to_message(
                replay_frames()
            )
            assert not saw_stop
            saved = [{"role": "assistant", "content": message["content"]}]
        else:
            final = parse_sse_text(output)[-1].data["response"]
            assert object_payload(final)["status"] == "failed"
            saved = object_payload(final)["output"]
        assert len(bodies) == 1
        assert text in json.dumps(saved)
        assert "first" not in json.dumps(saved)
        assert "second" not in json.dumps(saved)


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("destination", ["chat", "messages", "responses"])
@pytest.mark.parametrize("incomplete_saved_record", [False, True])
async def test_chat_plaintext_beside_encrypted_details_survives_switching(
    wire: WireProtocol, destination: str, incomplete_saved_record: bool
) -> None:
    text = "The crucial visible reasoning."
    details = [{"type": "reasoning.encrypted", "data": "opaque-only", "index": 0}]
    events = _chat_reasoning_events(
        [{"reasoning_content": text, "reasoning_details": details}]
    )
    async with _harness("chat", lambda bodies: (200, events)) as (
        source,
        sent,
        provider,
    ):
        saved = await _saved_reply(
            source(wire, [{"role": "user", "content": "hello"}]), wire
        )
        if incomplete_saved_record:
            origin = replay_origin(
                "OPENROUTER", "chat", "actual-returned", client=provider._client
            )
            carrier = encode_replay(
                ReplayRecord(origin, {"reasoning_details": details})
            )
            if wire == "responses":
                next(item for item in saved if item["type"] == "reasoning")[
                    "encrypted_content"
                ] = carrier
            else:
                # Model an older complete v1 transcript before removing its readable field.
                saved[0]["content"] = resolve_messages_replay(
                    object_array(saved[0]["content"])
                )
                object_payload(
                    next(
                        block
                        for block in object_array(saved[0]["content"])
                        if object_payload(block)["type"] == "thinking"
                    )
                )["signature"] = carrier
        else:
            assert chat_details(_carrier(saved, wire)) == details
        history = load_json_value(
            json.dumps([*saved, {"role": "user", "content": "next"}])
        )
        original = deepcopy(history)
        async with _harness(destination, key="b") as (foreign, bodies, _):
            await _saved_reply(foreign(wire, history), wire)
            outgoing = json.dumps(bodies[-1])
            assert outgoing.count(text) == 1
            assert "fcc:history" not in outgoing
            assert "opaque-only" not in outgoing
        await _saved_reply(source(wire, history), wire)
        assert object_array(sent[-1]["messages"])[0]["reasoning_details"] == details
        assert json.dumps(sent[-1]).count(text) == 1
        assert history == original


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("encrypted", [False, True])
async def test_chat_summary_fragments_remain_readable_in_native_fields(
    wire: WireProtocol, encrypted: bool
) -> None:
    first = {"type": "reasoning.summary", "summary": "Short ", "index": 0}
    second = {"type": "reasoning.summary", "summary": "summary.", "index": 0}
    opaque = {"type": "reasoning.encrypted", "data": "opaque-only", "index": 1}
    events = _chat_reasoning_events(
        [
            {"reasoning_details": [first]},
            {"reasoning_details": [second, *([opaque] if encrypted else [])]},
        ]
    )
    async with _harness("chat", lambda bodies: (200, events)) as (source, sent, _):
        saved = await _saved_reply(
            source(wire, [{"role": "user", "content": "hello"}]), wire
        )
        assert json.dumps(saved).count("Short summary.") == 1
        assert ("fcc:history" in json.dumps(saved)) == encrypted
        if wire == "responses":
            assert saved[0]["summary"] == [
                {"type": "summary_text", "text": "Short summary."}
            ]
        if encrypted:
            assert chat_details(_carrier(saved, wire)) == [
                {**first, "summary": "Short summary."},
                opaque,
            ]
        history = [*saved, {"role": "user", "content": "next"}]
        async with _harness("responses", key="b") as (foreign, bodies, _):
            await _saved_reply(foreign(wire, history), wire)
            assert json.dumps(bodies[-1]).count("Short summary.") == 1
            assert "opaque-only" not in json.dumps(bodies[-1])
        await _saved_reply(source(wire, history), wire)
        assert json.dumps(sent[-1]).count("Short summary.") == 1
        assert json.dumps(sent[-1]).count("opaque-only") == int(encrypted)


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("independent_signed", [False, True])
async def test_scalar_first_summary_keeps_text_once_without_capturing_other_records(
    wire: WireProtocol, independent_signed: bool
) -> None:
    details = [
        {"type": "reasoning.summary", "summary": "Short summary.", "index": 0},
        {
            "type": "reasoning.text",
            "text": "Independent thought.",
            "index": 1,
            **({"signature": "independent-signature"} if independent_signed else {}),
        },
        {"type": "reasoning.summary", "summary": "Another summary.", "index": 2},
    ]
    events = _chat_reasoning_events(
        [{"reasoning_content": "Short summary."}, {"reasoning_details": details}]
    )
    async with _harness("chat", lambda _: (200, events)) as (send, bodies, _):
        saved = await _saved_reply(
            send(wire, [{"role": "user", "content": "hello"}]), wire
        )
        history = [*saved, {"role": "user", "content": "next"}]
        original = deepcopy(history)
        await _saved_reply(send(wire, history), wire)
    parts = [
        part
        for message in object_array(bodies[-1]["messages"])
        for part in readable_reasoning(message)
    ]
    text = "".join(text for text, _ in parts)
    assert all(
        text.count(value) == 1
        for value in ("Short summary.", "Another summary.", "Independent thought.")
    )
    assert json.dumps(bodies[-1]).count("independent-signature") == int(
        independent_signed
    )
    assert history == original


@pytest.mark.asyncio
@pytest.mark.parametrize("native_first", [False, True])
async def test_chat_alternate_readable_fields_replay_once(native_first: bool) -> None:
    native = {"reasoning_content": "One readable thought."}
    typed = {
        "reasoning_details": [
            {
                "type": "reasoning.text",
                "text": "One readable thought.",
                "index": 0,
            }
        ]
    }
    events = _chat_reasoning_events(
        [native, typed] if native_first else [typed, native]
    )
    async with _harness("chat", lambda bodies: (200, events)) as (source, sent, _):
        saved = await _saved_reply(
            source("messages", [{"role": "user", "content": "hi"}]), "messages"
        )
        assert json.dumps(saved).count("One readable thought.") == 1
        history = [*saved, {"role": "user", "content": "next"}]
        async with _harness("responses", key="b") as (foreign, bodies, _):
            await _saved_reply(foreign("messages", history), "messages")
            assert json.dumps(bodies[-1]).count("One readable thought.") == 1
        await _saved_reply(source("messages", history), "messages")
        assert json.dumps(sent[-1]).count("One readable thought.") == 1


@pytest.mark.asyncio
async def test_chat_reasoning_groups_do_not_inherit_previous_plaintext() -> None:
    events = _chat_reasoning_events(
        [
            {
                "reasoning_content": "First thought.",
                "reasoning_details": [
                    {"type": "reasoning.encrypted", "data": "first-", "index": 0}
                ],
            },
            {
                "reasoning_details": [
                    {"type": "reasoning.encrypted", "data": "secret", "index": 0}
                ]
            },
            {"content": "First answer."},
            {
                "reasoning_content": "Second thought.",
                "reasoning_details": [
                    {"type": "reasoning.encrypted", "data": "second-secret", "index": 0}
                ],
            },
        ]
    )
    async with _harness("chat", lambda bodies: (200, events)) as (source, _, _):
        saved = await _saved_reply(
            source("messages", [{"role": "user", "content": "hi"}]), "messages"
        )
    records = [
        (
            object_payload(block)["thinking"],
            chat_details(object_payload(block)["signature"])[0]["data"],
        )
        for block in object_array(saved[0]["content"])
        if object_payload(block)["type"] == "thinking"
    ]
    assert records == [
        ("First thought.", "first-secret"),
        ("Second thought.", "second-secret"),
    ]


@pytest.mark.asyncio
async def test_chat_plaintext_matching_multiple_detail_parts_is_not_repeated() -> None:
    events = _chat_reasoning_events(
        [
            {
                "reasoning_content": "First part. Second part.",
                "reasoning_details": [
                    {"type": "reasoning.text", "text": "First part. ", "index": 0},
                    {"type": "reasoning.text", "text": "Second part.", "index": 1},
                ],
            }
        ]
    )
    async with _harness("chat", lambda bodies: (200, events)) as (source, _, _):
        saved = await _saved_reply(
            source("messages", [{"role": "user", "content": "hi"}]), "messages"
        )
    async with _harness("responses", key="b") as (foreign, bodies, _):
        await _saved_reply(
            foreign("messages", [*saved, {"role": "user", "content": "next"}]),
            "messages",
        )
    outgoing = json.dumps(bodies[-1])
    assert outgoing.count("First part.") == outgoing.count("Second part.") == 1
