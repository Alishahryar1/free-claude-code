"""Buffered native calls still satisfy the destination's executable wire contract."""

from collections.abc import AsyncIterator, Sequence
from copy import deepcopy
from typing import Never

import httpx
import pytest
from openai.types.responses.response_output_item_added_event import (
    ResponseOutputItemAddedEvent,
)

from free_claude_code.api.response_streams import (
    ManagedStreamingResponse,
    chat_sse_streaming_response,
)
from free_claude_code.application.response_collection import (
    WireProtocol,
    collect_response,
)
from free_claude_code.core.anthropic.passthrough import NativeMessagesRequest
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.stream_output import StreamOutput
from tests.api.tool_streams import stream_response
from tests.provider_calls import provider_call
from tests.providers.history_support import history_harness
from tests.providers.messages_support import Wire, messages_sse
from tests.providers.test_anthropic_provider import native_body, provider
from tests.providers.test_native_tool_arguments import tool_events
from tests.wire_payload import (
    array_payload,
    object_array,
    object_payload,
    string_payload,
)


async def public_frames(body: AsyncIterator[StreamOutput], wire: str) -> list[str]:
    if wire == "chat":

        def fail(error: BaseException) -> Never:
            raise error

        response = await chat_sse_streaming_response(
            body, request_id="native-wire", pre_start_error_response=fail
        )
    else:
        response = await stream_response(wire, body)
    assert isinstance(response, ManagedStreamingResponse)
    try:
        return [str(frame) async for frame in response.body_iterator]
    finally:
        await response.aclose()


def truncated_messages() -> list[JsonObject]:
    events = tool_events("messages", "{}")
    object_payload(events[-2]["delta"])["stop_reason"] = "max_tokens"
    events[-2:-2] = [
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": "later"},
        },
        {"type": "content_block_stop", "index": 1},
    ]
    return events


@pytest.mark.asyncio
@pytest.mark.parametrize("passthrough", [False, True])
@pytest.mark.parametrize("public", [False, True])
async def test_filtered_messages_blocks_have_dense_consistent_client_indexes(
    passthrough: bool, public: bool
) -> None:
    events = truncated_messages()

    async def consume(body: AsyncIterator[StreamOutput]) -> Sequence[str]:
        return (
            await public_frames(body, "messages")
            if public
            else await collect_response(body, protocol="messages")
        )

    if passthrough:

        def callback(_: object) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=Wire([messages_sse(*events)]),
            )

        p = provider(callback)
        try:
            frames = await consume(
                p.stream_native_messages(
                    NativeMessagesRequest({**native_body(), "stream": True}),
                    provider_call("claude-test"),
                    reasoning_override=None,
                )
            )
        finally:
            await p.cleanup()
    else:
        async with history_harness(
            "messages", lambda _: (200, events), max_attempts=1
        ) as (
            send,
            _,
            _,
        ):
            frames = await consume(
                send("messages", [{"role": "user", "content": "read"}])
            )
    output = [event.data for event in parse_sse_text("".join(frames))]
    indexed = [(value["type"], value["index"]) for value in output if "index" in value]
    assert indexed == [
        ("content_block_start", 0),
        ("content_block_delta", 0),
        ("content_block_stop", 0),
    ]
    assert "call_probe" not in "".join(frames)
    assert object_payload(output[-2]["delta"])["stop_reason"] == "max_tokens"


def parallel_responses() -> list[JsonObject]:
    events = tool_events("responses", "{}")
    first = object_payload(events[1]["item"])
    second = {**first, "id": "fc_second", "call_id": "call_second"}
    done = {**second, "status": "completed", "arguments": "{}"}
    events[2:2] = [
        {"type": "response.output_item.added", "output_index": 1, "item": second}
    ]
    events[-1:-1] = [
        {
            "type": "response.function_call_arguments.delta",
            "item_id": "fc_second",
            "output_index": 1,
            "delta": "{}",
        },
        {
            "type": "response.function_call_arguments.done",
            "item_id": "fc_second",
            "output_index": 1,
            "arguments": "{}",
        },
        {"type": "response.output_item.done", "output_index": 1, "item": done},
    ]
    array_payload(object_payload(events[-1]["response"])["output"]).append(done)
    for index, event in enumerate(events):
        event["sequence_number"] = index
    return events


@pytest.mark.asyncio
@pytest.mark.parametrize("snapshot_only", [False, True])
@pytest.mark.parametrize("public", [False, True])
async def test_native_responses_number_every_emitted_event_in_output_order(
    snapshot_only: bool, public: bool
) -> None:
    events = parallel_responses()
    if snapshot_only:
        events = [events[0], events[-1]]
    async with history_harness(
        "responses", lambda _: (200, events), max_attempts=1
    ) as (
        send,
        bodies,
        _,
    ):
        body = send("responses", [{"role": "user", "content": "read"}])
        frames = (
            await public_frames(body, "responses")
            if public
            else await collect_response(body, protocol="responses")
        )
    output = [event.data for event in parse_sse_text("".join(frames))]
    assert [value.get("sequence_number") for value in output] == list(
        range(len(output))
    )
    for value in output:
        if value["type"] == "response.output_item.added":
            _ = ResponseOutputItemAddedEvent.model_validate(value)
    assert len(bodies) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [None, "", "   ", "duplicate"])
async def test_native_chat_never_releases_calls_without_unambiguous_ids(
    invalid: str | None,
) -> None:
    events = tool_events("chat", "{}")
    first = object_array(
        object_payload(object_array(events[0]["choices"])[0]["delta"])["tool_calls"]
    )[0]
    if invalid == "duplicate":
        object_payload(object_payload(first)["function"])["arguments"] = "{}"
        other = deepcopy(first)
        object_payload(other)["index"] = 1
        array_payload(
            object_payload(object_array(events[0]["choices"])[0]["delta"])["tool_calls"]
        ).append(other)
        events = [events[0], events[-1]]
    elif invalid is None:
        del first["id"]
    else:
        object_payload(first)["id"] = invalid
    prefix = {
        **events[0],
        "choices": [
            {"index": 0, "delta": {"content": "prefix"}, "finish_reason": None}
        ],
    }
    events.insert(0, prefix)
    async with history_harness("chat", lambda _: (200, events), max_attempts=2) as (
        _,
        bodies,
        p,
    ):
        body = p.stream_chat(
            ChatRequest.model_validate(
                {
                    "model": "native",
                    "messages": [{"role": "user", "content": "read"}],
                    "stream": True,
                }
            ),
            provider_call("native"),
        )
        frames = await public_frames(body, "chat")
    output = [event.data for event in parse_sse_text("".join(frames))]
    assert any("error" in event for event in output)
    assert not any(
        (object_payload(object_payload(choice).get("delta") or {})).get("tool_calls")
        for event in output
        for choice in array_payload(event.get("choices", []))
    )
    assert len(bodies) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "protocol,field",
    [
        ("messages", "id"),
        ("messages", "name"),
        ("responses", "call_id"),
        ("responses", "name"),
    ],
)
async def test_native_complete_calls_require_execution_identity(
    protocol: str, field: str
) -> None:
    events = tool_events(protocol, "{}")
    if protocol == "messages":
        del object_payload(events[1]["content_block"])[field]

        def callback(_: object) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=Wire([messages_sse(*events)]),
            )

        p = provider(callback)
        try:
            frames = await public_frames(
                p.stream_native_messages(
                    NativeMessagesRequest({**native_body(), "stream": True}),
                    provider_call("claude-test"),
                    reasoning_override=None,
                ),
                "messages",
            )
        finally:
            await p.cleanup()
    else:
        for event in events:
            if "item" in event:
                _ = object_payload(event["item"]).pop(field, None)
            if "response" in event:
                for item in object_array(object_payload(event["response"])["output"]):
                    _ = item.pop(field, None)
        async with history_harness(
            "responses", lambda _: (200, events), max_attempts=1
        ) as (
            send,
            _,
            _,
        ):
            frames = await public_frames(
                send("responses", [{"role": "user", "content": "read"}]), "responses"
            )
    output = [event.data for event in parse_sse_text("".join(frames))]
    assert output[-1]["type"] in {"error", "response.failed"}
    assert not any(
        object_payload(event.get("content_block", {})).get("type") == "tool_use"
        or object_payload(event.get("item", {})).get("type") == "function_call"
        for event in output
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["id", "name", "duplicate"])
async def test_native_json_messages_validate_the_same_complete_call_identity(
    invalid: str,
) -> None:
    block: JsonObject = {"type": "tool_use", "id": "call", "name": "read", "input": {}}
    content = [block]
    if invalid == "duplicate":
        content.append(deepcopy(block))
    else:
        del block[invalid]

    def callback(_: object) -> httpx.Response:
        return httpx.Response(
            200, json={"type": "message", "stop_reason": "tool_use", "content": content}
        )

    p = provider(callback)
    try:
        from free_claude_code.core.failures import ExecutionFailure

        with pytest.raises(ExecutionFailure):
            await collect_response(
                p.stream_native_messages(
                    NativeMessagesRequest(native_body()),
                    provider_call("claude-test"),
                    reasoning_override=None,
                ),
                protocol="messages",
                native_json=True,
            )
    finally:
        await p.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("complete", [False, True])
async def test_generated_alias_with_arguments_waits_for_remaining_name_and_source_completion(
    wire: str, complete: bool
) -> None:
    original = "synthetic.invalid/name:" + "long_" * 20

    def reply(bodies: list[JsonObject]) -> tuple[int, list[JsonObject]]:
        alias = string_payload(
            object_payload(object_array(bodies[-1]["tools"])[0]["function"])["name"]
        )
        events = tool_events("chat", "{}")
        first = object_array(
            object_payload(object_array(events[0]["choices"])[0]["delta"])["tool_calls"]
        )[0]
        object_payload(first)["function"] = {"name": alias[:15], "arguments": "{}"}
        if not complete:
            return 200, events[:1]
        second = deepcopy(events[0])
        object_payload(object_array(second["choices"])[0]["delta"])["tool_calls"] = [
            {"index": 0, "function": {"name": alias[15:]}}
        ]
        return 200, [events[0], second, events[-1]]

    tools = (
        [{"name": original, "input_schema": {"type": "object"}}]
        if wire == "messages"
        else [{"type": "function", "name": original, "parameters": {"type": "object"}}]
    )
    async with history_harness("chat", reply, max_attempts=1) as (send, bodies, _):
        frames = await public_frames(
            send(wire, [{"role": "user", "content": "read"}], tools=tools), wire
        )
    output = [event.data for event in parse_sse_text("".join(frames))]
    names = [
        object_payload(event.get("content_block", event.get("item", {}))).get("name")
        for event in output
        if event["type"] in {"content_block_start", "response.output_item.added"}
    ]
    assert names == ([original] if complete else [])
    assert len(bodies) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind", ["response.incomplete", "response.failed", "response.in_progress"]
)
@pytest.mark.parametrize("public", [False, True])
async def test_contradictory_snapshot_never_replaces_a_completed_native_call(
    kind: str, public: bool
) -> None:
    from free_claude_code.core.failures import ExecutionFailure

    events = tool_events("responses", "{}")
    final = deepcopy(events[-1])
    changed = deepcopy(final)
    changed["type"] = kind
    object_payload(changed["response"])["status"] = kind.split(".")[-1]
    object_array(object_payload(changed["response"])["output"])[0].update(
        status="incomplete", name="delete", arguments='{"changed":true}'
    )
    if kind == "response.failed":
        object_payload(changed["response"])["error"] = {
            "code": "server_error",
            "message": "upstream failed",
        }
    events[-1:] = [changed, final] if kind == "response.in_progress" else [changed]
    async with history_harness(
        "responses", lambda _: (200, events), max_attempts=2
    ) as (
        send,
        bodies,
        _,
    ):
        body = send("responses", [{"role": "user", "content": "read"}])
        if public:
            frames = await public_frames(body, "responses")
            output = [event.data for event in parse_sse_text("".join(frames))]
            assert output[-1]["type"] == "response.failed"
            assert "already completed" in string_payload(
                object_payload(object_payload(output[-1]["response"])["error"])[
                    "message"
                ]
            )
            assert "delete" not in "".join(frames)
        else:
            with pytest.raises(ExecutionFailure, match="already completed"):
                await collect_response(body, protocol="responses")
        assert len(bodies) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["chat", "messages", "responses"])
@pytest.mark.parametrize("public", [False, True])
@pytest.mark.parametrize("placeholder", [None, "", " \t"])
async def test_chat_fragment_placeholders_preserve_the_resolved_execution_id(
    wire: WireProtocol, public: bool, placeholder: str | None
) -> None:
    events = tool_events("chat", "{}")
    object_array(
        object_payload(object_array(events[1]["choices"])[0]["delta"])["tool_calls"]
    )[0]["id"] = placeholder
    async with history_harness("chat", lambda _: (200, events), max_attempts=1) as (
        send,
        bodies,
        source,
    ):
        body = (
            source.stream_chat(
                ChatRequest.model_validate(
                    {
                        "model": "native",
                        "messages": [{"role": "user", "content": "read"}],
                        "stream": True,
                    }
                ),
                provider_call("native"),
            )
            if wire == "chat"
            else send(wire, [{"role": "user", "content": "read"}])
        )
        frames = (
            await public_frames(body, wire)
            if public
            else await collect_response(body, protocol=wire)
        )
        output = [event.data for event in parse_sse_text("".join(frames))]
        if wire == "chat":
            identities = [
                call["id"]
                for value in output
                for choice in array_payload(value.get("choices", []))
                for call in object_array(
                    object_payload(object_payload(choice).get("delta", {})).get(
                        "tool_calls", []
                    )
                )
                if "id" in object_payload(call)
            ]
        elif wire == "messages":
            identities = [
                object_payload(value["content_block"])["id"]
                for value in output
                if object_payload(value.get("content_block", {})).get("type")
                == "tool_use"
            ]
        else:
            identities = [
                object_payload(value["item"])["call_id"]
                for value in output
                if value.get("type") == "response.output_item.done"
            ]
        assert identities == ["call_probe"]
        assert len(bodies) == 1
