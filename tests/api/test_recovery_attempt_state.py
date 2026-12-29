"""A continued response retains corrected requests and counts actual output."""

import json
from copy import deepcopy

import httpx
import pytest

from free_claude_code.application.response_collection import WireProtocol
from free_claude_code.core.anthropic.passthrough import NativeMessagesRequest
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.json_types import JsonObject, JsonValue
from tests.api.test_delivered_stream_recovery import (
    assert_completed,
    public_text,
    text_events,
)
from tests.api.test_hidden_stream_retries import delivered
from tests.provider_calls import provider_call
from tests.providers.history_support import events_for, history_harness, saved_reply
from tests.providers.messages_support import Wire, messages_sse
from tests.providers.support import (
    assistant_history_text,
    immediate_admission,
    without_empty_reasoning,
)
from tests.providers.test_anthropic_provider import native_body, provider
from tests.wire_payload import array_payload, decode_object, object_array


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_empty_continuation_fails_without_compatibility_padding(
    protocol: str, wire: WireProtocol
) -> None:
    def reply(bodies: list[JsonObject]) -> tuple[int, JsonValue]:
        return 200, text_events(
            protocol,
            "Hello" if len(bodies) == 1 else "",
            complete=len(bodies) > 1,
        )

    async with history_harness(protocol, reply, max_attempts=3) as (send, bodies, _):
        result = await delivered(
            send(wire, [{"role": "user", "content": "greet"}]), wire
        )

    events = parse_sse_text(result)
    assert len(bodies) == 2
    assert public_text(events, wire) == "Hello"
    assert events[-1].event == ("error" if wire == "messages" else "response.failed")


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_empty_initial_generation_preserves_compatibility_padding(
    protocol: str, wire: WireProtocol
) -> None:
    async with history_harness(
        protocol, lambda _: (200, text_events(protocol, ""))
    ) as (
        send,
        bodies,
        _,
    ):
        result = await delivered(
            send(wire, [{"role": "user", "content": "greet"}]), wire
        )

    events = parse_sse_text(result)
    assert_completed(events, wire)
    assert len(bodies) == 1
    padded = protocol == "chat" or (protocol == "responses" and wire == "messages")
    assert public_text(events, wire) == (" " if padded else "")


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_real_provider_whitespace_is_continuation_output(
    protocol: str, wire: WireProtocol
) -> None:
    async with history_harness(
        protocol,
        lambda bodies: (
            200,
            text_events(
                protocol,
                "Hello" if len(bodies) == 1 else " ",
                complete=len(bodies) > 1,
            ),
        ),
        max_attempts=2,
    ) as (send, bodies, _):
        result = await delivered(
            send(wire, [{"role": "user", "content": "greet"}]), wire
        )

    events = parse_sse_text(result)
    assert_completed(events, wire)
    assert public_text(events, wire) == "Hello "
    assert len(bodies) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_readable_reasoning_continuation_succeeds_without_padding(
    wire: WireProtocol,
) -> None:
    reasoning = text_events("chat", "")
    object_array(reasoning[0]["choices"])[0]["delta"] = {
        "reasoning_content": "Consider the greeting."
    }
    async with history_harness(
        "chat",
        lambda bodies: (
            200,
            text_events("chat", "Hello", complete=False)
            if len(bodies) == 1
            else reasoning,
        ),
        max_attempts=2,
    ) as (send, bodies, _):
        result = await delivered(
            send(wire, [{"role": "user", "content": "greet"}]), wire
        )

    events = parse_sse_text(result)
    assert_completed(events, wire)
    assert public_text(events, wire) == "Hello"
    assert "Consider the greeting." in result
    assert len(bodies) == 2


def rejected_history_error(protocol: str, body: JsonObject) -> JsonObject:
    if protocol == "responses":
        index = next(
            i
            for i, item in enumerate(object_array(body["input"]))
            if bool(item.get("encrypted_content"))
        )
        param = f"input[{index}].encrypted_content"
    else:
        field = "content" if protocol == "messages" else "reasoning_details"
        key = "signature" if protocol == "messages" else "data"
        index, block_index = next(
            (i, j)
            for i, message in enumerate(object_array(body["messages"]))
            if isinstance(message.get(field), list)
            for j, block in enumerate(object_array(message[field]))
            if block.get(key) == "opaque-original"
        )
        param = f"messages[{index}].{field}[{block_index}].{key}"
    return {
        "type": "invalid_request_error",
        "code": "invalid_signature"
        if protocol == "messages"
        else "invalid_encrypted_content",
        "param": param,
        "message": "Historical reasoning record expired.",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_history_correction_survives_another_interruption(
    protocol: str, wire: WireProtocol
) -> None:
    def reply(bodies: list[JsonObject]) -> tuple[int, JsonValue]:
        if len(bodies) == 1:
            return 200, events_for(protocol)
        if len(bodies) > 2 and "opaque-original" in json.dumps(bodies[-1]):
            return 400, rejected_history_error(protocol, bodies[-1])
        return 200, text_events(
            protocol,
            "Hello "
            if len(bodies) == 2
            else "world "
            if len(bodies) == 4
            else "again.",
            complete=len(bodies) == 5,
        )

    async with history_harness(protocol, reply, max_attempts=4) as (send, bodies, _):
        saved = await saved_reply(
            send(wire, [{"role": "user", "content": "think"}]), wire
        )
        history = [*saved, {"role": "user", "content": "greet"}]
        original = deepcopy(history)
        result = await delivered(send(wire, history), wire)

    assert len(bodies) == 5
    assert history == original
    assert "opaque-original" in json.dumps(bodies[2])
    assert all("opaque-original" not in json.dumps(body) for body in bodies[3:])
    history_field = "input" if protocol == "responses" else "messages"
    before_history = array_payload(bodies[3][history_field])[:-2]
    assert (
        array_payload(bodies[4][history_field])[: len(before_history)] == before_history
    )
    assert (
        assistant_history_text(
            array_payload(bodies[4][history_field])[len(before_history) :]
        )
        == "Hello world "
    )
    events = parse_sse_text(result)
    assert_completed(events, wire)
    assert public_text(events, wire) == "Hello world again."


@pytest.mark.asyncio
async def test_removed_history_row_stays_removed_after_another_interruption() -> None:
    history: list[JsonObject] = [
        {
            "type": "reasoning",
            "id": "rs_old",
            "encrypted_content": "opaque-original",
            "summary": [],
        },
        {"role": "user", "content": "greet"},
    ]

    def reply(bodies: list[JsonObject]) -> tuple[int, JsonValue]:
        if len(bodies) > 1 and "opaque-original" in json.dumps(bodies[-1]):
            return 400, rejected_history_error("responses", bodies[-1])
        return 200, text_events(
            "responses",
            "Hello "
            if len(bodies) == 1
            else "world "
            if len(bodies) == 3
            else "again.",
            complete=len(bodies) == 4,
        )

    async with history_harness("responses", reply, max_attempts=4) as (send, bodies, _):
        result = await delivered(send("responses", history), "responses")

    assert len(bodies) == 4
    assert (
        len(object_array(bodies[2]["input"]))
        == len(object_array(bodies[1]["input"])) - 1
    )
    before_history = array_payload(bodies[2]["input"])[:-2]
    assert array_payload(bodies[3]["input"])[: len(before_history)] == before_history
    assert (
        assistant_history_text(array_payload(bodies[3]["input"])[len(before_history) :])
        == "Hello world "
    )
    assert_completed(parse_sse_text(result), "responses")
    assert public_text(parse_sse_text(result), "responses") == "Hello world again."


@pytest.mark.asyncio
async def test_native_messages_repeated_continuation_replaces_only_private_tail() -> (
    None
):
    bodies = []
    wires = [
        Wire([messages_sse(*text_events("messages", text, complete=index == 2))])
        for index, text in enumerate(["Hello ", "world ", "again."])
    ]

    def reply(request: httpx.Request) -> httpx.Response:
        assert all(wire.closed for wire in wires[: len(bodies)])
        bodies.append(decode_object(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=wires[len(bodies) - 1],
        )

    p = provider(reply, admission=immediate_admission(max_attempts=3))
    initial = native_body(True)
    try:
        result = await delivered(
            p.stream_native_messages(
                NativeMessagesRequest(initial),
                provider_call("claude-test"),
                reasoning_override=None,
            ),
            "messages",
        )
        assert_completed(parse_sse_text(result), "messages")
        assert public_text(parse_sse_text(result), "messages") == "Hello world again."
        assert len(bodies) == 3
        assert (
            without_empty_reasoning(array_payload(bodies[-1]["messages"])[:-2])
            == initial["messages"]
        )
        assert (
            assistant_history_text(array_payload(bodies[-1]["messages"])[-2:])
            == "Hello world "
        )
        assert all(wire.closed for wire in wires)
    finally:
        await p.cleanup()
