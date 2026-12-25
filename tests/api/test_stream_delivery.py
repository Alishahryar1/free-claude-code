"""Public envelope observation preserves ordinary frames and invisible retries."""

import asyncio
import json
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import override

import pytest
import simplejson
from starlette.responses import Content, StreamingResponse

from free_claude_code.api.response_streams import anthropic_sse_streaming_response
from free_claude_code.application.ports import ProviderCall
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.json_types import DecimalJsonObject, JsonObject
from free_claude_code.core.stream_delivery import current_stream_delivery
from free_claude_code.core.stream_output import StreamOutput, completed_output
from tests.api.asgi_support import json_error, serve_response
from tests.api.search_support import (
    ScriptedSelectionProvider,
    automatic_search_request,
    automatic_search_service,
    provider_text_events,
)
from tests.api.tool_streams import (
    sse_frames,
    stream_end,
    stream_response,
    stream_start,
    tool_call_events,
)
from tests.wire_payload import object_payload


async def drained(body: AsyncIterator[StreamOutput], wire: str) -> str:
    response = await stream_response(wire, body)
    try:
        return "".join([str(chunk) async for chunk in response.body_iterator])
    finally:
        await response.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending", ["activity", "empty", "stop", "error", "raise", "eof"]
)
async def test_messages_start_is_published_only_with_committed_activity(
    ending: str,
) -> None:
    start = sse_frames("messages", [stream_start("messages")])[0]
    harmless = ': keepalive\r\n\r\nevent: ping\r\ndata: {"type":"ping"}\r\n\r\n'
    activity = (
        'event: future\ndata: {"type":"future","extension":0.1234567890123456789}\n\n'
    )

    async def source() -> AsyncIterator[StreamOutput]:
        yield completed_output((start,))
        yield completed_output((harmless,))
        if ending == "activity":
            yield completed_output((activity,))
        if ending in {"activity", "empty"}:
            yield completed_output(
                ("".join(sse_frames("messages", stream_end("messages"))),)
            )
        elif ending == "stop":
            yield completed_output(
                ('event: message_stop\ndata: {"type":"message_stop"}\n\n',)
            )
        elif ending == "error":
            yield completed_output(
                ("".join(sse_frames("messages", stream_end("messages", failed=True))),)
            )
        elif ending == "raise":
            raise RuntimeError("stream interrupted")

    response = await stream_response("messages", source())
    try:
        iterator = aiter(response.body_iterator)
        assert str(await anext(iterator)) == harmless
        remaining = "".join([str(chunk) async for chunk in iterator])
        if ending in {"activity", "empty", "stop"}:
            assert remaining.startswith(start)
            assert parse_sse_text(remaining)[-1].event == "message_stop"
            if ending == "activity":
                assert activity in remaining
        else:
            assert "message_start" not in remaining
            if ending != "eof":
                assert parse_sse_text(remaining)[-1].event == "error"
    finally:
        await response.aclose()


@pytest.mark.asyncio
async def test_messages_deferral_preserves_duplicate_starts_within_one_attempt() -> (
    None
):
    raw = "".join(
        sse_frames(
            "messages",
            [
                stream_start("messages"),
                stream_start("messages"),
                *stream_end("messages"),
            ],
        )
    )

    async def source() -> AsyncIterator[StreamOutput]:
        yield completed_output((raw,))

    assert await drained(source(), "messages") == raw


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x85"])
@pytest.mark.parametrize("ending", ["\r", "\n", "\r\n"])
async def test_unicode_metadata_preserves_bytes_and_retry_eligibility(
    wire: str, separator: str, ending: str
) -> None:
    start = stream_start(wire)
    envelope = object_payload(start[1]["message" if wire == "messages" else "response"])
    envelope["extension"] = "before" + separator + "after"
    raw = sse_frames(wire, [start])[0].replace("\n", ending)
    released = []

    async def source() -> AsyncIterator[StreamOutput]:
        state = current_stream_delivery()
        assert state is not None
        yield completed_output((raw,))
        released.append(state.content_released)
        yield completed_output(("".join(sse_frames(wire, stream_end(wire))),))

    result = await drained(source(), wire)
    assert released == [False]
    assert result.startswith(raw)
    payload = parse_sse_text(result)[0].data
    assert object_payload(payload["message" if wire == "messages" else "response"])[
        "extension"
    ] == ("before" + separator + "after")


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x85"])
async def test_unicode_comment_does_not_release_content(separator: str) -> None:
    raw = ": before" + separator + "after\r\n\r\n"
    released = []

    async def source() -> AsyncIterator[StreamOutput]:
        state = current_stream_delivery()
        assert state is not None
        yield completed_output((raw,))
        released.append(state.content_released)
        yield completed_output(
            (
                "".join(
                    sse_frames(
                        "messages", [stream_start("messages"), *stream_end("messages")]
                    )
                ),
            )
        )

    assert (await drained(source(), "messages")).startswith(raw)
    assert released == [False]


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x85"])
async def test_unicode_meaningful_frame_still_releases_content(separator: str) -> None:
    raw = sse_frames("messages", [stream_start("messages")])[0]
    raw += 'event: future\ndata: {"type":"future","text":"a' + separator + 'b"}\n\n'
    released = []

    async def source() -> AsyncIterator[StreamOutput]:
        state = current_stream_delivery()
        assert state is not None
        yield completed_output((raw,))
        released.append(state.content_released)
        yield completed_output(
            ("".join(sse_frames("messages", stream_end("messages"))),)
        )

    assert (await drained(source(), "messages")).startswith(raw)
    assert released == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"type": {"future": 7}},
        {"type": ["future"]},
        {
            "type": "response.created",
            "response": {"status": {"future": 7}, "output": []},
        },
    ],
)
async def test_opaque_frame_closes_eligibility_and_preserves_payload_fields(
    payload: JsonObject,
) -> None:
    raw = sse_frames("responses", [stream_start("responses")])[0]
    raw += "event: future\ndata: " + json.dumps(payload) + "\n\n"
    seen = []

    async def source() -> AsyncIterator[StreamOutput]:
        seen.append(current_stream_delivery())
        yield completed_output((raw,))

    output = await drained(source(), "responses")
    assert json.loads(output.split("data: ")[-1]) == {**payload, "sequence_number": 1}
    assert seen[0] is not None
    assert seen[0].content_released


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", ["", "\u2028", "\u2029", "\x85"])
async def test_public_sequence_preserves_decimal_extensions_and_call_ids(
    separator: str,
) -> None:
    async def source() -> AsyncIterator[StreamOutput]:
        state = current_stream_delivery()
        assert state is not None
        state.begin_attempt()
        yield completed_output(
            (
                'event: response.created\r\ndata: {"type":"response.created","sequence_number":40,"response":{"id":"resp_old","created_at":7,"status":"in_progress","output":[]}}\r\n\r\n',
            )
        )
        state.begin_attempt()
        yield completed_output(
            (
                'event: response.created\r\ndata: {"type":"response.created","sequence_number":0,"response":{"id":"resp_new","created_at":9,"status":"in_progress","output":[]}}\r\n\r\n',
            )
        )
        yield (
            completed_output(
                (
                    'id: native-event\r\nevent: response.completed\r\ndata: {"type":"response.completed","sequence_number":3,"response_id":"resp_new","response":{"id":"resp_new","created_at":9,"status":"completed","output":[]},"native":1.234567890123456789,"call_id":"resp_new","extension":"a'
                    + separator
                    + 'b"}\r\n\r\n',
                )
            )
        )

    output = await drained(source(), "responses")
    payload: DecimalJsonObject = simplejson.loads(
        output.split("data: ")[-1], use_decimal=True
    )
    assert payload["sequence_number"] == 1
    assert (
        payload["response_id"]
        == object_payload(payload["response"])["id"]
        == "resp_old"
    )
    assert object_payload(payload["response"])["created_at"] == 7
    assert payload["call_id"] == "resp_new"
    assert payload["native"] == Decimal("1.234567890123456789")
    assert payload["extension"] == "a" + separator + "b"
    assert "id: native-event\r\n" in output
    assert output.endswith("\r\n\r\n")


@pytest.mark.asyncio
async def test_classifier_resets_projection_when_hidden_attempt_is_replaced() -> None:
    async def source() -> AsyncIterator[StreamOutput]:
        state = current_stream_delivery()
        assert state is not None
        state.begin_attempt()
        yield completed_output(
            ("".join(sse_frames("messages", [stream_start("messages")])),)
        )
        yield completed_output(
            (
                'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"hidden"}}\n\n',
            )
        )
        yield completed_output(("event: content_block_delta\ndata: {",))
        state.begin_attempt()
        yield completed_output(
            (
                "".join(
                    sse_frames(
                        "messages",
                        [
                            stream_start("messages"),
                            *tool_call_events("messages", 0),
                            *stream_end("messages"),
                        ],
                    )
                ),
            )
        )

    response = await anthropic_sse_streaming_response(
        source(),
        pre_start_error_response=json_error,
        request_id="classifier-retry",
        hide_reasoning=True,
    )
    assert isinstance(response, StreamingResponse)
    output = b"".join(
        message.get("body", b"") for message in await serve_response(response)
    ).decode()
    assert "hidden" not in output
    assert "call_0" in output and "message_stop" in output
    assert '"index": 0' in output


@pytest.mark.asyncio
async def test_prefetch_read_and_close_can_migrate_tasks_without_context_leak() -> None:
    seen = []
    closed = []

    async def source() -> AsyncIterator[StreamOutput]:
        state = current_stream_delivery()
        seen.append(state)
        try:
            yield completed_output(
                ("".join(sse_frames("messages", [stream_start("messages")])),)
            )
            assert current_stream_delivery() is state
            yield completed_output(
                ("".join(sse_frames("messages", stream_end("messages"))),)
            )
        finally:
            closed.append(current_stream_delivery())

    response = await asyncio.create_task(stream_response("messages", source()))
    assert current_stream_delivery() is None
    iterator = aiter(response.body_iterator)

    async def read() -> Content:
        return await anext(iterator)

    async def finish() -> list[Content]:
        return [chunk async for chunk in iterator]

    await asyncio.create_task(read())
    await asyncio.create_task(finish())
    await asyncio.create_task(response.aclose())
    assert closed == seen and current_stream_delivery() is None


@pytest.mark.asyncio
async def test_private_web_search_masks_public_observer_during_read_and_close() -> None:
    seen = []
    closed = []

    class ObservedSelection(ScriptedSelectionProvider):
        @override
        async def stream_messages(
            self, request: MessagesRequest, call: ProviderCall
        ) -> AsyncIterator[StreamOutput]:
            seen.append(current_stream_delivery())
            try:
                async for frame in super().stream_messages(request, call):
                    yield frame
            finally:
                closed.append(current_stream_delivery())

    provider = ObservedSelection(provider_text_events("private decision"))
    response = await automatic_search_service(provider).create(
        automatic_search_request()
    )
    assert isinstance(response, StreamingResponse)
    messages = await serve_response(response)
    output = b"".join(message.get("body", b"") for message in messages).decode()
    assert "private decision" in output
    assert seen == closed
    assert len(seen) == 1 and seen[0] is not None
    assert not seen[0].content_released
    assert len(provider.requests) == 1 and provider.close_count == 1
    assert current_stream_delivery() is None


@pytest.mark.asyncio
async def test_concurrent_responses_do_not_share_delivery_or_call_aliases() -> None:
    states = {}
    both = asyncio.Event()
    other_done = asyncio.Event()

    async def source(label: str) -> AsyncIterator[StreamOutput]:
        state = current_stream_delivery()
        assert state is not None
        states[label] = state
        state.begin_attempt()
        yield completed_output(
            ("".join(sse_frames("messages", [stream_start("messages")])),)
        )
        call = tool_call_events("messages", 0, '{"path":"' + label + '"}')
        yield completed_output(("".join(sse_frames("messages", call[:2])),))
        if len(states) == 2:
            both.set()
        await both.wait()
        if label == "alpha":
            await other_done.wait()
            assert not state.content_released
            state.begin_attempt()
            yield completed_output(
                (
                    "".join(
                        sse_frames(
                            "messages",
                            [stream_start("messages"), *call, *stream_end("messages")],
                        )
                    ),
                )
            )
        else:
            yield completed_output(
                ("".join(sse_frames("messages", [call[2], *stream_end("messages")])),)
            )
            other_done.set()

    alpha, beta = await asyncio.gather(
        drained(source("alpha"), "messages"), drained(source("beta"), "messages")
    )
    assert states["alpha"] is not states["beta"]
    assert "alpha" in alpha and "beta" not in alpha
    assert "beta" in beta and "alpha" not in beta
    assert current_stream_delivery() is None
