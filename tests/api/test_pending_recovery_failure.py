"""A pending recovery retains public output even before its first new event."""

import asyncio
import json
from collections.abc import AsyncIterator
from itertools import pairwise
from typing import override

import httpx
import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.application.response_collection import WireProtocol
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.stream_delivery import current_stream_delivery
from free_claude_code.core.stream_output import StreamOutput, completed_output
from tests.api.test_delivered_stream_recovery import public_text, text_events
from tests.api.test_hidden_stream_retries import delivered
from tests.api.test_stream_delivery import drained
from tests.api.tool_streams import stream_response
from tests.providers.history_support import history_harness
from tests.providers.test_native_tool_arguments import tool_events
from tests.wire_payload import (
    array_payload,
    int_payload,
    object_array,
    object_payload,
    string_payload,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("metadata_first", [False, True])
async def test_continuation_timeout_retains_delivered_output(
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
    wire: WireProtocol,
    metadata_first: bool,
) -> None:
    module = httpx if protocol == "messages" else httpx2
    closed = []

    class TimedOutStream(httpx.AsyncByteStream, httpx2.AsyncByteStream):
        @override
        async def __aiter__(self) -> AsyncIterator[bytes]:
            if metadata_first:
                start = text_events(protocol, "")[0]
                yield ("data: " + json.dumps(start) + "\n\n").encode()
            raise module.ReadTimeout("Continuation read timed out")

        @override
        async def aclose(self) -> None:
            closed.append(True)

    def reply(
        bodies: list[JsonObject],
    ) -> tuple[int, TimedOutStream | list[JsonObject]]:
        if len(bodies) == 1:
            return 200, text_events(protocol, "Hello ", complete=False)
        return 200, TimedOutStream()

    with monkeypatch.context():
        async with history_harness(
            protocol,
            reply,
            max_attempts=3,
        ) as (send, bodies, _):
            raw = await delivered(
                send(wire, [{"role": "user", "content": "greet"}]), wire
            )

    events = parse_sse_text(raw)
    assert len(bodies) == 3 and closed == [True, True]
    assert public_text(events, wire) == "Hello "
    failure_type = "error" if wire == "messages" else "response.failed"
    assert events[-1].event == failure_type
    assert sum(event.event == failure_type for event in events) == 1
    assert not any(
        event.event in {"message_stop", "response.completed"} for event in events
    )
    failure = events[-1].data if wire == "messages" else events[-1].data["response"]
    assert object_payload(object_payload(failure)["error"])["type"] == "api_error"
    assert "Continuation read timed out" in string_payload(
        object_payload(object_payload(failure)["error"])["message"]
    )
    if wire == "messages":
        return

    assert (
        object_payload(failure)["id"]
        == object_payload(events[0].data["response"])["id"]
    )
    assert object_payload(failure)["status"] == "failed"
    assert (
        int_payload(object_payload(object_payload(failure)["usage"])["output_tokens"])
        > 0
    )
    assert all(
        int_payload(left.data["sequence_number"])
        < int_payload(right.data["sequence_number"])
        for left, right in pairwise(events)
    )
    assert (
        "".join(
            string_payload(object_payload(part).get("text", ""))
            for item in array_payload(object_payload(failure)["output"])
            for part in object_array(object_payload(item).get("content") or [])
        )
        == "Hello "
    )

    http = httpx2.AsyncClient(
        transport=httpx2.MockTransport(
            lambda _: httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, content=raw.encode()
            )
        )
    )
    async with (
        AsyncOpenAI(api_key="fixture", max_retries=0, http_client=http) as client,
        client.responses.stream(model="fixture", input="greet") as stream,
    ):
        seen = [event async for event in stream]
        assert seen[-1].type == "response.failed"
        output = seen[-1].response.output[0]
        assert output.type == "message"
        part = output.content[0]
        assert part.type == "output_text" and part.text == "Hello "
        with pytest.raises(RuntimeError, match=r"response\.completed"):
            await stream.get_final_response()


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", [False, True])
async def test_pending_recovery_failure_does_not_require_successful_closures(
    handoff: bool,
) -> None:
    prefix = (
        tool_events("responses", '{"path":"x"}')[:-1]
        if handoff
        else text_events("responses", "Hello ", complete=False)
    )

    async def source() -> AsyncIterator[StreamOutput]:
        for payload in prefix:
            yield completed_output(
                (f"event: {payload['type']}\ndata: {json.dumps(payload)}\n\n",)
            )
        state = current_stream_delivery()
        assert state is not None
        state.begin_continuation(handoff=handoff)
        raise ValueError("recovery boundary failed")

    events = parse_sse_text(await drained(source(), "responses"))
    failure = events[-1].data["response"]
    assert events[-1].event == "response.failed"
    assert "recovery boundary failed" in string_payload(
        object_payload(object_payload(failure)["error"])["message"]
    )
    assert len(events) == len(prefix) + 1
    assert len(array_payload(object_payload(failure)["output"])) == 1
    if handoff:
        assert array_payload(object_payload(failure)["output"])[0] == prefix[-1]["item"]
    else:
        assert (
            object_array(object_payload(failure)["output"])[0]["status"]
            == "in_progress"
        )
        assert (
            object_array(object_array(object_payload(failure)["output"])[0]["content"])[
                0
            ]["text"]
            == "Hello "
        )


@pytest.mark.asyncio
async def test_cancellation_during_pending_continuation_emits_no_failure() -> None:
    closed = []
    events = []

    async def source() -> AsyncIterator[StreamOutput]:
        try:
            for payload in text_events("responses", "Hello ", complete=False):
                yield completed_output(
                    (f"event: {payload['type']}\ndata: {json.dumps(payload)}\n\n",)
                )
            state = current_stream_delivery()
            assert state is not None
            state.begin_continuation()
            raise asyncio.CancelledError
        finally:
            closed.append(True)

    response = await stream_response("responses", source())
    try:
        with pytest.raises(asyncio.CancelledError):
            async for chunk in response.body_iterator:
                events.extend(parse_sse_text(str(chunk)))
    finally:
        await response.aclose()
    assert public_text(events, "responses") == "Hello "
    assert not any(event.event == "response.failed" for event in events)
    assert closed == [True]
