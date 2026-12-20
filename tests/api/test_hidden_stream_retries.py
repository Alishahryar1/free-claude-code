"""Physical provider retries use evidence from the public delivery boundary."""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from copy import deepcopy
from itertools import pairwise
from typing import Self, override

import httpx
import pytest
from openai.types.chat import ChatCompletionChunk
from starlette.responses import Content

from free_claude_code.api.response_streams import bind_response_lifetime
from free_claude_code.application.model_fallback import stream_model_candidates
from free_claude_code.application.response_collection import WireProtocol
from free_claude_code.application.routing import ProviderModelCandidate
from free_claude_code.core.anthropic import aggregate_anthropic_sse_to_message
from free_claude_code.core.anthropic.passthrough import NativeMessagesRequest
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.json_types import JsonObject, JsonValue, load_json_value
from free_claude_code.core.stream_delivery import current_stream_delivery
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.stream_recovery import ContinuationSeed
from free_claude_code.providers.nvidia_nim import NvidiaNimProvider
from free_claude_code.providers.nvidia_nim.client import NvidiaNimChatBehavior
from free_claude_code.providers.openai_chat.presentation import ChatStreamPresenter
from free_claude_code.providers.openai_stream import OpenAIStreamAdapter
from free_claude_code.providers.recovery_errors import RetryableProviderProtocolError
from tests.api.asgi_support import serve_response
from tests.api.tool_streams import read_tools, stream_response
from tests.application.execution_support import routed_messages_request
from tests.assertions import cancel_and_assert_cancelled
from tests.provider_calls import provider_call
from tests.providers.history_support import (
    events_for,
    history_harness,
    native_reasoning,
)
from tests.providers.messages_support import Wire, messages_sse
from tests.providers.support import immediate_admission, make_provider_config
from tests.providers.test_anthropic_provider import native_body, provider
from tests.providers.test_native_tool_arguments import tool_events
from tests.wire_payload import (
    array_payload,
    decode_object,
    int_payload,
    object_array,
    object_payload,
    string_payload,
)


def partial_tool(protocol: str) -> list[JsonObject]:
    events = tool_events(protocol, '{"path":"old"}')
    events = events[:2] if protocol == "chat" else events[:3]
    if protocol == "chat":
        object_payload(
            object_array(
                object_payload(object_array(events[1]["choices"])[0]["delta"])[
                    "tool_calls"
                ]
            )[0]["function"]
        )["arguments"] = '{"path":"abandoned'
    elif protocol == "messages":
        object_payload(events[2]["delta"])["partial_json"] = '{"path":"abandoned'
    else:
        events[2]["delta"] = '{"path":"abandoned'
    return object_array(
        load_json_value(
            json.dumps(events)
            .replace("call_probe", "call_abandoned")
            .replace("resp_probe", "resp_abandoned")
            .replace("fc_probe", "fc_abandoned")
        )
    )


def executed(
    body: AsyncIterator[StreamOutput], wire: WireProtocol
) -> AsyncGenerator[StreamOutput]:
    async def open_candidate(
        _index: int,
        _target: ProviderModelCandidate,
        _continuation: ContinuationSeed | None,
    ) -> AsyncIterator[StreamOutput]:
        return body

    return stream_model_candidates(
        (ProviderModelCandidate(routed_messages_request().resolved.primary),),
        get_delivery=current_stream_delivery,
        wire_api=wire,
        request_id="hidden-retry",
        open_candidate=open_candidate,
    )


async def delivered(body: AsyncIterator[StreamOutput], wire: WireProtocol) -> str:
    response = await stream_response(wire, executed(body, wire))
    messages = await serve_response(response)
    return b"".join(message.get("body", b"") for message in messages).decode()


def assert_winning_tool(result: str, wire: WireProtocol) -> None:
    events = parse_sse_text(result)
    assert "call_abandoned" not in result
    if wire == "messages":
        assert sum(event.event == "message_start" for event in events) == 1
        assert events[-1].event == "message_stop"
        assert (
            "".join(
                string_payload(object_payload(event.data["delta"])["partial_json"])
                for event in events
                if object_payload(event.data.get("delta", {})).get("type")
                == "input_json_delta"
            )
            == '{"path":"winning"}'
        )
    else:
        assert sum(event.event == "response.created" for event in events) == 1
        assert events[-1].event == "response.completed"
        call = array_payload(object_payload(events[-1].data["response"])["output"])[0]
        assert object_payload(call)["call_id"] == "call_probe"
        assert object_payload(call)["arguments"] == '{"path":"winning"}'
        numbers = [int_payload(event.data["sequence_number"]) for event in events]
        assert all(right > left for left, right in pairwise(numbers))
        ids = {
            object_payload(event.data["response"])["id"]
            for event in events
            if "response" in event.data
        }
        assert len(ids) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_hidden_tool_cutoff_retries_identical_generation(
    protocol: str, wire: WireProtocol
) -> None:
    def reply(bodies: list[JsonObject]) -> tuple[int, JsonValue]:
        return 200, (
            partial_tool(protocol)
            if len(bodies) == 1
            else tool_events(protocol, '{"path":"winning"}')
        )

    async with history_harness(protocol, reply) as (send, bodies, _):
        result = await delivered(
            send(wire, [{"role": "user", "content": "read"}], tools=read_tools(wire)),
            wire,
        )
    assert len(bodies) == 2
    assert bodies[0] == bodies[1]
    assert_winning_tool(result, wire)


@pytest.mark.asyncio
async def test_raw_native_messages_hidden_cutoff_retries_and_closes_first() -> None:
    bodies = []
    first = Wire([messages_sse(*partial_tool("messages"))])
    second = Wire([messages_sse(*tool_events("messages", '{"path":"winning"}'))])

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(decode_object(request.content))
        if len(bodies) == 2:
            assert first.closed
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=first if len(bodies) == 1 else second,
        )

    p = provider(reply)
    try:
        result = await delivered(
            p.stream_native_messages(
                NativeMessagesRequest(native_body(True)),
                provider_call("claude-test"),
                reasoning_override=None,
            ),
            "messages",
        )
        assert len(bodies) == 2
        assert bodies[0] == bodies[1]
        assert first.closed and second.closed
        assert_winning_tool(result, "messages")
    finally:
        await p.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", ["-", "\u2028", "\u2029", "\x85"])
async def test_raw_native_unicode_metadata_keeps_hidden_retry_eligible(
    separator: str,
) -> None:
    abandoned = partial_tool("messages")
    object_payload(abandoned[0]["message"])["extension"] = "a" + separator + "b"
    first = Wire([messages_sse(*abandoned)])
    winner = tool_events("messages", '{"path":"winning"}')
    object_payload(winner[0]["message"])["extension"] = "winner" + separator + "b"
    second = Wire([messages_sse(*winner)])
    bodies = []

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(decode_object(request.content))
        if len(bodies) == 2:
            assert first.closed
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=first if len(bodies) == 1 else second,
        )

    p = provider(reply)
    try:
        result = await delivered(
            p.stream_native_messages(
                NativeMessagesRequest(native_body(True)),
                provider_call("claude-test"),
                reasoning_override=None,
            ),
            "messages",
        )
        assert len(bodies) == 2 and bodies[0] == bodies[1]
        assert first.closed and second.closed
        assert_winning_tool(result, "messages")
        assert object_payload(parse_sse_text(result)[0].data["message"])[
            "extension"
        ] == ("winner" + separator + "b")
    finally:
        await p.cleanup()


def _nim_factory() -> NvidiaNimProvider:
    return NvidiaNimProvider(
        make_provider_config("test", "https://provider.invalid/v1"),
        admission=immediate_admission(max_attempts=3),
    )


class _FaultingNormalizedStream:
    def __init__(
        self,
        source: OpenAIStreamAdapter[ChatCompletionChunk],
        *,
        suppress_terminal: bool = False,
    ):
        self.source = source
        self.suppress_terminal = suppress_terminal

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> ChatCompletionChunk:
        while True:
            chunk = await anext(self.source)
            if len(chunk.choices) > 0:
                choice = chunk.choices[0]
                if self.suppress_terminal and choice.finish_reason is not None:
                    continue
                if choice.delta.content == "reject normalization":
                    raise RetryableProviderProtocolError("invalid normalized chunk")
            return chunk

    async def aclose(self) -> None:
        await self.source.aclose()


@pytest.fixture
def failing_normalizer(monkeypatch: pytest.MonkeyPatch) -> None:
    def replace_normalize_stream(
        self: object, stream: OpenAIStreamAdapter[ChatCompletionChunk], body: object
    ) -> _FaultingNormalizedStream:
        return _FaultingNormalizedStream(stream)

    monkeypatch.setattr(
        NvidiaNimChatBehavior,
        "normalize_stream",
        replace_normalize_stream,
    )


def _rejected_terminal(reason: str | None) -> list[JsonObject]:
    first = deepcopy(events_for("chat")[0])
    object_array(first["choices"])[0]["delta"] = {"role": "assistant"}
    object_array(first["choices"])[0]["finish_reason"] = None
    stopped = deepcopy(first)
    object_array(stopped["choices"])[0]["delta"] = {"content": "reject normalization"}
    object_array(stopped["choices"])[0]["finish_reason"] = reason
    return [first, stopped]


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("reason", ["stop", "length", "tool_calls", "content_filter"])
async def test_normal_chat_stop_survives_normalization_failure(
    wire: WireProtocol, reason: str, failing_normalizer: object
) -> None:
    async with history_harness(
        "chat",
        lambda bodies: (
            200,
            _rejected_terminal(reason)
            if len(bodies) == 1
            else tool_events("chat", '{"path":"winning"}'),
        ),
        chat_provider_factory=_nim_factory,
    ) as (send, bodies, _):
        result = await delivered(
            send(wire, [{"role": "user", "content": "read"}], tools=read_tools(wire)),
            wire,
        )
    assert len(bodies) == 1
    assert "reject normalization" not in result and "winning" not in result
    assert parse_sse_text(result)[-1].event == (
        "error" if wire == "messages" else "response.failed"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_unstopped_normalization_failure_can_retry(
    wire: WireProtocol, failing_normalizer: object
) -> None:
    async with history_harness(
        "chat",
        lambda bodies: (
            200,
            _rejected_terminal(None)
            if len(bodies) == 1
            else tool_events("chat", '{"path":"winning"}'),
        ),
        chat_provider_factory=_nim_factory,
    ) as (send, bodies, _):
        result = await delivered(
            send(wire, [{"role": "user", "content": "read"}], tools=read_tools(wire)),
            wire,
        )
    assert len(bodies) == 2 and bodies[0] == bodies[1]
    assert_winning_tool(result, wire)


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_replacement_stop_prevents_third_generation(
    wire: WireProtocol, failing_normalizer: object
) -> None:
    async with history_harness(
        "chat",
        lambda bodies: (
            200,
            _rejected_terminal(None if len(bodies) == 1 else "length")
            if len(bodies) <= 2
            else tool_events("chat", '{"path":"winning"}'),
        ),
        chat_provider_factory=_nim_factory,
    ) as (send, bodies, _):
        result = await delivered(
            send(wire, [{"role": "user", "content": "read"}], tools=read_tools(wire)),
            wire,
        )
    assert len(bodies) == 2 and bodies[0] == bodies[1]
    assert "winning" not in result
    assert parse_sse_text(result)[-1].event == (
        "error" if wire == "messages" else "response.failed"
    )


@pytest.mark.asyncio
async def test_concurrent_normalized_requests_keep_stop_evidence_independent(
    failing_normalizer: object,
) -> None:
    attempts = {"stopped": 0, "retry": 0}

    def reply(bodies: list[JsonObject]) -> tuple[int, JsonValue]:
        label = object_payload(array_payload(bodies[-1]["messages"])[-1])["content"]
        attempts[string_payload(label)] += 1
        if label == "retry" and attempts[label] > 1:
            return 200, tool_events("chat", '{"path":"winning"}')
        return 200, _rejected_terminal("stop" if label == "stopped" else None)

    async with history_harness("chat", reply, chat_provider_factory=_nim_factory) as (
        send,
        _,
        _,
    ):
        stopped, winning = await asyncio.gather(
            *[
                delivered(
                    send(
                        "messages",
                        [{"role": "user", "content": label}],
                        tools=read_tools("messages"),
                    ),
                    "messages",
                )
                for label in ("stopped", "retry")
            ]
        )
    assert attempts == {"stopped": 1, "retry": 2}
    assert parse_sse_text(stopped)[-1].event == "error"
    assert_winning_tool(winning, "messages")


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_raw_stop_survives_normalization_and_later_null_and_empty_choices(
    wire: WireProtocol, monkeypatch: pytest.MonkeyPatch
) -> None:
    def replace_normalize_stream(
        self: object, stream: OpenAIStreamAdapter[ChatCompletionChunk], body: object
    ) -> _FaultingNormalizedStream:
        return _FaultingNormalizedStream(stream, suppress_terminal=True)

    monkeypatch.setattr(
        NvidiaNimChatBehavior,
        "normalize_stream",
        replace_normalize_stream,
    )
    first, terminal = _rejected_terminal("stop")
    object_array(terminal["choices"])[0]["delta"] = {"content": ""}
    usage: JsonObject = {**deepcopy(first), "choices": []}
    async with history_harness(
        "chat",
        lambda _: (200, [first, terminal, deepcopy(first), usage]),
        chat_provider_factory=_nim_factory,
    ) as (send, bodies, _):
        result = await delivered(
            send(wire, [{"role": "user", "content": "read"}], tools=read_tools(wire)),
            wire,
        )
    assert len(bodies) == 1
    assert parse_sse_text(result)[-1].event == (
        "error" if wire == "messages" else "response.failed"
    )


def overlapping_tools(protocol: str) -> list[JsonValue]:
    complete = load_json_value(
        json.dumps(tool_events(protocol, '{"path":"oldA"}'))
        .replace("call_probe", "call_oldA")
        .replace("fc_probe", "fc_oldA")
    )
    partial = load_json_value(
        json.dumps(partial_tool(protocol))
        .replace("call_abandoned", "call_oldB")
        .replace("fc_abandoned", "fc_oldB")
    )
    if protocol == "chat":
        for event in array_payload(partial):
            object_array(
                object_payload(
                    object_array(object_payload(event)["choices"])[0]["delta"]
                )["tool_calls"]
            )[0]["index"] = 1
        return [
            array_payload(complete)[0],
            array_payload(partial)[0],
            *array_payload(array_payload(complete)[1:-1]),
            *array_payload(array_payload(partial)[1:]),
        ]
    index_field = "index" if protocol == "messages" else "output_index"
    for event in array_payload(partial)[1:]:
        object_payload(event)[index_field] = 1
    return [
        array_payload(complete)[0],
        array_payload(complete)[1],
        array_payload(partial)[1],
        *array_payload(array_payload(partial)[2:]),
        *array_payload(
            array_payload(complete)[2 : (-2 if protocol == "messages" else -1)]
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages"])
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_complete_call_held_by_partial_call_restarts_on_last_attempt(
    protocol: str, wire: WireProtocol
) -> None:
    async with history_harness(
        protocol,
        lambda bodies: (
            200,
            overlapping_tools(protocol)
            if len(bodies) == 1
            else tool_events(protocol, '{"path":"winning"}'),
        ),
        max_attempts=2,
    ) as (send, bodies, _):
        result = await delivered(
            send(wire, [{"role": "user", "content": "read"}], tools=read_tools(wire)),
            wire,
        )
    assert len(bodies) == 2 and bodies[0] == bodies[1]
    assert "call_oldA" not in result and "call_oldB" not in result
    assert_winning_tool(result, wire)


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages"])
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_hidden_failures_exhaust_one_budget_without_salvage(
    protocol: str, wire: WireProtocol
) -> None:
    async with history_harness(
        protocol,
        lambda _: (200, overlapping_tools(protocol)),
        max_attempts=2,
    ) as (send, bodies, _):
        result = await delivered(
            send(wire, [{"role": "user", "content": "read"}], tools=read_tools(wire)),
            wire,
        )
    assert len(bodies) == 2 and bodies[0] == bodies[1]
    assert "call_oldA" not in result and "call_oldB" not in result
    assert parse_sse_text(result)[-1].event == (
        "error" if wire == "messages" else "response.failed"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages"])
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_replacement_rejection_before_frames_uses_public_empty_envelope(
    protocol: str, wire: WireProtocol
) -> None:
    def reply(bodies: list[JsonObject]) -> tuple[int, JsonValue]:
        return (
            (200, overlapping_tools(protocol))
            if len(bodies) == 1
            else (
                400,
                {"code": "invalid_request_error", "message": "replacement rejected"},
            )
        )

    async with history_harness(protocol, reply) as (send, bodies, _):
        result = await delivered(
            send(wire, [{"role": "user", "content": "read"}], tools=read_tools(wire)),
            wire,
        )
    assert len(bodies) == 2 and bodies[0] == bodies[1]
    assert "call_oldA" not in result and "call_oldB" not in result
    events = parse_sse_text(result)
    assert events[-1].event == ("error" if wire == "messages" else "response.failed")
    if wire == "responses":
        assert (
            object_payload(events[-1].data["response"])["id"]
            == object_payload(events[0].data["response"])["id"]
        )
        assert object_payload(events[-1].data["response"])["output"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("retryable", [True, False])
async def test_typed_upstream_failure_qualifies_before_wire_error(
    protocol: str, wire: WireProtocol, retryable: bool
) -> None:
    failure = (
        {
            "type": "error",
            "error": {
                "type": "overloaded_error" if retryable else "invalid_request_error",
                "message": "temporary overload" if retryable else "invalid request",
            },
        }
        if protocol == "messages"
        else {
            "type": "error",
            "error": {
                "code": "rate_limit_exceeded" if retryable else "invalid_request_error",
                "message": "rate limit exceeded" if retryable else "invalid request",
            },
            "code": "rate_limit_exceeded" if retryable else "invalid_request_error",
            "message": "rate limit exceeded" if retryable else "invalid request",
            "sequence_number": 99,
        }
    )
    async with history_harness(
        protocol,
        lambda bodies: (
            200,
            [*partial_tool(protocol), failure]
            if len(bodies) == 1
            else tool_events(protocol, '{"path":"winning"}'),
        ),
    ) as (send, bodies, _):
        result = await delivered(
            send(wire, [{"role": "user", "content": "read"}], tools=read_tools(wire)),
            wire,
        )
    assert len(bodies) == (2 if retryable else 1)
    if retryable:
        assert bodies[0] == bodies[1]
        assert_winning_tool(result, wire)
    else:
        assert "call_abandoned" not in result
        assert parse_sse_text(result)[-1].event == (
            "error" if wire == "messages" else "response.failed"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("terminal", ["response.completed", "response.incomplete"])
async def test_normal_responses_stop_prevents_retry_when_adapter_raises(
    wire: WireProtocol, terminal: str
) -> None:
    events: list[JsonObject] = [
        *partial_tool("responses"),
        {
            "type": terminal,
            "response": {"status": terminal.split(".")[1], "output": []},
            "sequence_number": 4,
        },
    ]

    def adapter(kind: str, payload: JsonObject) -> JsonObject:
        if kind == terminal:
            raise RetryableProviderProtocolError("terminal adapter rejected snapshot")
        return payload

    async with history_harness("responses", lambda _: (200, events)) as (
        send,
        bodies,
        transport,
    ):
        transport._event_adapter_factory = lambda: adapter
        result = await delivered(
            send(wire, [{"role": "user", "content": "read"}], tools=read_tools(wire)),
            wire,
        )
    assert len(bodies) == 1
    assert "call_abandoned" not in result
    assert parse_sse_text(result)[-1].event == (
        "error" if wire == "messages" else "response.failed"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("stop", ["end_turn", "max_tokens", "refusal", "pause_turn"])
async def test_messages_normal_stop_with_open_hidden_block_cannot_retry(
    wire: WireProtocol, stop: str
) -> None:
    events = [
        *partial_tool("messages"),
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop},
            "usage": {"output_tokens": 10},
        },
    ]
    async with history_harness("messages", lambda _: (200, events)) as (
        send,
        bodies,
        _,
    ):
        result = await delivered(
            send(wire, [{"role": "user", "content": "read"}], tools=read_tools(wire)),
            wire,
        )
    assert len(bodies) == 1 and "call_abandoned" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_thinking_behind_abandoned_tool_drains_before_recovery(
    wire: WireProtocol,
) -> None:
    events = overlapping_tools("messages")
    events += [
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {"type": "thinking", "thinking": ""},
        },
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "thinking_delta", "thinking": "hidden old reasoning"},
        },
    ]
    async with history_harness(
        "messages",
        lambda bodies: (
            200,
            events
            if len(bodies) == 1
            else tool_events("messages", '{"path":"winning"}'),
        ),
    ) as (send, bodies, _):
        result = await delivered(
            send(wire, [{"role": "user", "content": "read"}], tools=read_tools(wire)),
            wire,
        )
    assert len(bodies) == 1 and "hidden old reasoning" in result
    assert "call_oldA" not in result and "call_oldB" not in result
    assert parse_sse_text(result)[-1].event == (
        "error" if wire == "messages" else "response.failed"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("reason", ["stop", "length", "tool_calls", "content_filter"])
async def test_normal_chat_finish_survives_later_parser_failure(
    wire: WireProtocol, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    feed = ChatStreamPresenter.feed

    def rejected_terminal(
        self: ChatStreamPresenter, chunk: ChatCompletionChunk
    ) -> Iterator[StreamOutput]:
        yield from feed(self, chunk)
        if len(chunk.choices) > 0 and chunk.choices[0].finish_reason is not None:
            raise RetryableProviderProtocolError("terminal parsing failed")

    monkeypatch.setattr(ChatStreamPresenter, "feed", rejected_terminal)
    terminal = tool_events("chat", "")[-1]
    object_array(terminal["choices"])[0]["finish_reason"] = reason
    async with history_harness(
        "chat", lambda _: (200, [*partial_tool("chat"), terminal])
    ) as (
        send,
        bodies,
        _,
    ):
        result = await delivered(
            send(wire, [{"role": "user", "content": "read"}], tools=read_tools(wire)),
            wire,
        )
    assert len(bodies) == 1
    assert ("call_abandoned" in result) == (reason in {"stop", "tool_calls"})
    assert parse_sse_text(result)[-1].event == (
        "error" if wire == "messages" else "response.failed"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind", ["text", "thinking", "server_tool_use", "future_block"]
)
async def test_raw_native_published_activity_prevents_clean_retry(kind: str) -> None:
    events = partial_tool("messages")
    events.insert(
        1,
        {
            "type": "content_block_start",
            "index": 7,
            "content_block": {
                "type": kind,
                "text": "",
                "thinking": "",
                "id": "hosted",
                "name": "search",
                "input": {},
            },
        },
    )
    bodies = []

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(decode_object(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Wire([messages_sse(*events)]),
        )

    p = provider(reply)
    try:
        result = await delivered(
            p.stream_native_messages(
                NativeMessagesRequest(native_body(True)),
                provider_call("claude-test"),
                reasoning_override=None,
            ),
            "messages",
        )
        assert len(bodies) == 1 and f'"type": "{kind}"' in result
        assert "call_abandoned" not in result
    finally:
        await p.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_details", ["missing", "null", "zero", "partial"])
async def test_raw_native_retry_uses_winning_initial_usage_and_final_overrides(
    cache_details: str,
) -> None:
    first = partial_tool("messages")
    object_payload(first[0]["message"])["usage"] = {
        "input_tokens": 1,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 70,
        "cache_creation": {
            "ephemeral_5m_input_tokens": 70,
            "ephemeral_1h_input_tokens": 0,
        },
        "abandoned_extension": {"old": 7},
        "output_tokens": 0,
    }
    winner = tool_events("messages", '{"path":"winning"}')
    object_payload(winner[0]["message"])["id"] = "msg_winning"
    object_payload(winner[0]["message"])["usage"] = {
        "input_tokens": 0,
        "cache_read_input_tokens": 70,
        "cache_creation_input_tokens": 0,
        "output_tokens": 1,
        "winning_extension": {"note": "a\u2028b", "counts": [0, None]},
    }
    if cache_details != "missing":
        object_payload(object_payload(winner[0]["message"])["usage"])[
            "cache_creation"
        ] = (
            None
            if cache_details == "null"
            else {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0}
            if cache_details == "zero"
            else {"ephemeral_1h_input_tokens": 0}
        )
    winner[-2]["usage"] = {"input_tokens": 25, "output_tokens": 10}
    bodies = []

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(decode_object(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Wire([messages_sse(*(first if len(bodies) < 3 else winner))]),
        )

    p = provider(reply, admission=immediate_admission(max_attempts=3))
    try:
        result = await delivered(
            p.stream_native_messages(
                NativeMessagesRequest(native_body(True)),
                provider_call("claude-test"),
                reasoning_override=None,
            ),
            "messages",
        )
        assert len(bodies) == 3 and bodies[0] == bodies[1] == bodies[2]
        events = parse_sse_text(result)
        assert object_payload(events[0].data["message"])["id"] == "msg_winning"
        assert (
            object_payload(events[0].data["message"])["usage"]
            == object_payload(winner[0]["message"])["usage"]
        )
        assert events[-2].data["usage"] == winner[-2]["usage"]

        async def emitted() -> AsyncIterator[str]:
            yield result

        message, error, complete = await aggregate_anthropic_sse_to_message(emitted())
        assert complete and error is None
        assert message["usage"] == {
            **object_payload(object_payload(winner[0]["message"])["usage"]),
            **winner[-2]["usage"],
        }
        assert "abandoned_extension" not in result
    finally:
        await p.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("before_first_read", [False, True])
async def test_raw_native_cancellation_closes_once_without_replacement(
    before_first_read: bool,
) -> None:
    reading = asyncio.Event()
    calls = []
    releases = []

    class BlockingWire(httpx.AsyncByteStream):
        closes = 0

        @override
        async def __aiter__(self) -> AsyncIterator[bytes]:
            events = partial_tool("messages")
            yield messages_sse(events[0])
            yield messages_sse(*events[1:])
            reading.set()
            await asyncio.Event().wait()

        @override
        async def aclose(self) -> None:
            self.closes += 1

    wire = BlockingWire()

    def reply(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=wire
        )

    async def release() -> None:
        releases.append(True)

    p = provider(reply)
    try:
        response = await stream_response(
            "messages",
            p.stream_native_messages(
                NativeMessagesRequest(native_body(True)),
                provider_call("claude-test"),
                reasoning_override=None,
            ),
        )
        await bind_response_lifetime(response, release)
        if not before_first_read:
            iterator = aiter(response.body_iterator)

            async def read() -> list[Content]:
                return [chunk async for chunk in iterator]

            task = asyncio.create_task(read())
            await asyncio.wait_for(reading.wait(), 1)
            await cancel_and_assert_cancelled(task)
        await response.aclose()
        await response.aclose()
        assert len(calls) == 1 and wire.closes == 1 and releases == [True]
    finally:
        await p.cleanup()


@pytest.mark.asyncio
async def test_hidden_retry_keeps_correction_and_uses_its_remaining_budget() -> None:
    def reply(bodies: list[JsonObject]) -> tuple[int, JsonValue]:
        if len(bodies) == 1:
            return 400, {
                "code": "invalid_value",
                "param": "input[0].id",
                "message": "Invalid 'input[0].id': 'rs_a:rs_b'. Expected an ID that contains letters, numbers, underscores, or dashes.",
            }
        return 200, partial_tool("responses") if len(bodies) == 2 else tool_events(
            "responses", '{"path":"winning"}'
        )

    async with history_harness("responses", reply, max_attempts=3) as (send, bodies, _):
        result = await delivered(
            send(
                "responses",
                [native_reasoning("responses"), {"role": "user", "content": "read"}],
                tools=read_tools("responses"),
            ),
            "responses",
        )
    assert len(bodies) == 3
    assert bodies[0] != bodies[1] and bodies[1] == bodies[2]
    assert ":" not in string_payload(object_array(bodies[1]["input"])[0]["id"])
    assert_winning_tool(result, "responses")
