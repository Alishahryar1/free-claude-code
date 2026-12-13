"""Native reasoning survives conversion without trailing FCC replay records."""

import asyncio
import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import override

import httpx2
import pytest

from free_claude_code.application.response_collection import WireProtocol
from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.history_replay import ReplayOrigin, decode_replay
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.openai_responses.chat_request import (
    build_responses_chat_request,
)
from free_claude_code.core.openai_responses.models import OpenAIResponsesRequest
from free_claude_code.core.openai_responses.provider_input import (
    build_responses_provider_request,
)
from free_claude_code.core.openai_responses.provider_stream import (
    ResponsesProviderStream,
)
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.google_openai import GoogleOpenAIProvider
from free_claude_code.providers.openai_chat.provider import OpenAIChatProvider
from free_claude_code.providers.vertex.client import _PROFILE as GOOGLE_PROFILE
from tests.api.test_hidden_stream_retries import delivered
from tests.provider_calls import provider_call
from tests.providers.support import immediate_admission, make_provider_config
from tests.providers.test_history_transports import (
    _events_for,
    _harness,
    _native,
    _saved_reply,
    chat_details,
)
from tests.wire_payload import (
    array_payload,
    object_array,
    object_payload,
    string_payload,
)


def _chunks(deltas: Sequence[tuple[Mapping[str, JsonValue], str | None]]):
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


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("thinking", ["", "Plan."])
async def test_plain_reasoning_emits_no_artificial_replay_state(
    wire: str, thinking: str
) -> None:
    upstream = _chunks(
        [
            ({"reasoning_content": thinking}, None),
            ({"content": "Answer."}, "stop"),
        ]
    )
    async with _harness("chat", lambda _: (200, upstream)) as (send, _, _):
        stream = "".join(
            [
                frame
                async for chunk in send(wire, [{"role": "user", "content": "hello"}])
                for frame in chunk.frames
            ]
        )
    assert "fcc:history:" not in stream
    events = parse_sse_text(stream)
    if wire == "messages":
        starts = [
            event.data for event in events if event.event == "content_block_start"
        ]
        assert [object_payload(event["content_block"])["type"] for event in starts] == (
            ["thinking"] if thinking else []
        ) + ["text"]
        stops = [
            event.data["index"]
            for event in events
            if event.event == "content_block_stop"
        ]
        assert stops[-1] == next(
            event["index"]
            for event in starts
            if object_payload(event["content_block"])["type"] == "text"
        )
    else:
        output = object_payload(events[-1].data["response"])["output"]
        assert [object_payload(item)["type"] for item in array_payload(output)] == (
            ["reasoning"] if thinking else []
        ) + ["message"]
        assert all(
            not object_payload(item).get("encrypted_content")
            for item in array_payload(output)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_late_opaque_metadata_finishes_before_answer(wire: str) -> None:
    upstream = _chunks(
        [
            (
                {
                    "reasoning_content": "Plan.",
                    "reasoning_details": [
                        {"type": "reasoning.encrypted", "data": "first", "index": 0}
                    ],
                },
                None,
            ),
            ({"content": "Answer."}, None),
            (
                {
                    "reasoning_details": [
                        {"type": "reasoning.encrypted", "data": "second", "index": 0}
                    ]
                },
                "stop",
            ),
        ]
    )
    async with _harness("chat", lambda _: (200, upstream)) as (send, _, _):
        stream = "".join(
            [
                frame
                async for chunk in send(wire, [{"role": "user", "content": "hello"}])
                for frame in chunk.frames
            ]
        )
    events = parse_sse_text(stream)
    if wire == "messages":
        starts = [
            event.data for event in events if event.event == "content_block_start"
        ]
        text_index = next(
            event["index"]
            for event in starts
            if object_payload(event["content_block"])["type"] == "text"
        )
        assert [
            event.data["index"]
            for event in events
            if event.event == "content_block_stop"
        ][-1] == text_index
        assert [
            chat_details(object_payload(event.data["delta"])["signature"])[0]["data"]
            for event in events
            if object_payload(event.data.get("delta", {})).get("type")
            == "signature_delta"
        ] == ["firstsecond"]
    else:
        done = [
            event.data["item"]
            for event in events
            if event.event == "response.output_item.done"
        ]
        assert [
            chat_details(object_payload(item).get("encrypted_content"))[0]["data"]
            for item in done
            if object_payload(item)["type"] == "reasoning"
        ] == ["firstsecond"]
        assert object_payload(done[-1])["type"] == "message"


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["messages", "responses"])
async def test_native_reasoning_is_forwarded_without_replacement(
    protocol: WireProtocol,
) -> None:
    async with _harness(protocol) as (send, _, _):
        saved = await _saved_reply(
            send(protocol, [{"role": "user", "content": "hello"}]), protocol
        )
    item = array_payload(saved[0]["content"])[0] if protocol == "messages" else saved[0]
    assert item == _native(protocol)


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("signature_first", [False, True])
async def test_google_message_signature_round_trips_in_its_native_field(
    wire: WireProtocol, signature_first: bool
) -> None:
    upstream = _chunks(
        [
            ({"content": "Pong"}, None),
            (
                {
                    "extra_content": {
                        "google": {"thought_signature": "google-signature"}
                    }
                },
                "stop",
            ),
        ]
    )
    if signature_first:
        signature = upstream[1]["choices"][0]
        signature["finish_reason"] = None
        upstream[0]["choices"][0]["finish_reason"] = "stop"
        upstream.reverse()

    def factory():
        return GoogleOpenAIProvider(
            make_provider_config(
                api_key="test-key", base_url="https://provider.invalid/v1"
            ),
            profile=GOOGLE_PROFILE,
            admission=immediate_admission(),
        )

    async with _harness(
        "chat", lambda _: (200, upstream), chat_provider_factory=factory
    ) as (send, bodies, _):
        saved = await _saved_reply(
            send(wire, [{"role": "user", "content": "hello"}]), wire
        )
        await _saved_reply(
            send(wire, [*saved, {"role": "user", "content": "next"}]), wire
        )
    assistant = [
        message
        for message in object_array(bodies[-1]["messages"])
        if object_payload(message)["role"] == "assistant"
    ]
    assert len(assistant) == 1
    assert object_payload(assistant[0])["content"] == "Pong"
    assert (
        object_payload(
            object_payload(object_payload(assistant[0])["extra_content"])["google"]
        )["thought_signature"]
        == "google-signature"
    )
    assert "reasoning_details" not in assistant[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("provider_kind", ["google", "structured"])
async def test_interrupted_opaque_only_state_keeps_hidden_retry_eligible(
    wire: WireProtocol, provider_kind: str
) -> None:
    delta = (
        {"extra_content": {"google": {"thought_signature": "abandoned-signature"}}}
        if provider_kind == "google"
        else {
            "reasoning_details": [
                {
                    "type": "reasoning.encrypted",
                    "data": "abandoned-signature",
                    "index": 0,
                }
            ]
        }
    )
    first = _chunks([(delta, None)])

    class Cutoff(httpx2.AsyncByteStream):
        @override
        async def __aiter__(self):
            yield ("data: " + json.dumps(first[0]) + "\n\n").encode()
            await asyncio.sleep(0.9)

    def factory():
        return GoogleOpenAIProvider(
            make_provider_config(
                api_key="test-key", base_url="https://provider.invalid/v1"
            ),
            profile=GOOGLE_PROFILE,
            admission=immediate_admission(max_attempts=2),
        )

    second = _chunks([({"content": "Recovered answer."}, "stop")])
    async with _harness(
        "chat",
        lambda bodies: (200, Cutoff() if len(bodies) == 1 else second),
        chat_provider_factory=factory if provider_kind == "google" else None,
        max_attempts=2,
    ) as (_, bodies, provider):
        assert isinstance(provider, OpenAIChatProvider)
        if wire == "messages":
            stream = provider.stream_messages(
                MessagesRequest(
                    model="requested", messages=[{"role": "user", "content": "hello"}]
                ),
                provider_call("requested", reasoning=ReasoningPolicy.off()),
            )
        else:
            stream = provider.stream_responses(
                OpenAIResponsesRequest(model="requested", input="hello"),
                provider_call("requested", reasoning=ReasoningPolicy.off()),
            )
        raw = await delivered(stream, wire)
    assert len(bodies) == 2
    assert "Recovered answer." in raw
    assert "abandoned-signature" not in raw
    assert "response.failed" not in raw


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("provider_kind", ["google", "structured"])
async def test_public_failure_after_partial_answer_withholds_unfinished_cipher(
    wire: WireProtocol, provider_kind: str
) -> None:
    opaque: JsonObject = (
        {"extra_content": {"google": {"thought_signature": "partial-cipher"}}}
        if provider_kind == "google"
        else {
            "reasoning_details": [
                {"type": "reasoning.encrypted", "data": "partial-cipher", "index": 0}
            ]
        }
    )
    upstream = _chunks(
        [
            ({"reasoning_content": "Plan.", **opaque}, None),
            ({"content": "Partial answer."}, None),
        ]
    )

    def factory():
        return GoogleOpenAIProvider(
            make_provider_config(
                api_key="test-key", base_url="https://provider.invalid/v1"
            ),
            profile=GOOGLE_PROFILE,
            admission=immediate_admission(max_attempts=1),
        )

    async with _harness(
        "chat",
        lambda _: (200, upstream),
        chat_provider_factory=factory if provider_kind == "google" else None,
        max_attempts=1,
    ) as (send, bodies, _):
        raw = await delivered(send(wire, [{"role": "user", "content": "hi"}]), wire)
    events = parse_sse_text(raw)
    names = [event.event for event in events]
    failure = "error" if wire == "messages" else "response.failed"
    text_deltas = [
        event.data["delta"]
        for event in events
        if event.event == "response.output_text.delta"
    ] + [
        delta.get("text")
        for event in events
        if event.event == "content_block_delta"
        and (delta := object_payload(event.data["delta"])).get("type") == "text_delta"
    ]
    assert len(bodies) == 1
    # FCC replay records are base64, so check their prefix as well as the raw cipher.
    assert "partial-cipher" not in raw
    assert "fcc:history" not in raw
    assert names[-1] == failure
    assert names.count(failure) == 1
    assert not {"message_stop", "response.completed", "response.incomplete"} & set(
        names
    )
    assert text_deltas == ["Partial answer."]


@pytest.mark.asyncio
async def test_responses_late_cipher_preserves_thinking_and_final_answer() -> None:
    original = _events_for("responses")
    message = {
        "id": "msg_answer",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "Pong", "annotations": []}],
    }
    terminal = original[-1]
    array_payload(object_payload(terminal["response"])["output"]).append(message)
    upstream: list[JsonObject] = [
        *original[:3],
        {
            "type": "response.output_item.added",
            "sequence_number": 3,
            "output_index": 1,
            "item": {**message, "status": "in_progress", "content": []},
        },
        {
            "type": "response.output_text.delta",
            "sequence_number": 4,
            "output_index": 1,
            "item_id": "msg_answer",
            "content_index": 0,
            "delta": "Pong",
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 5,
            "output_index": 1,
            "item": message,
        },
        {**original[3], "sequence_number": 6},
        {**terminal, "sequence_number": 7},
    ]
    async with _harness("responses", lambda _: (200, upstream)) as (send, _, _):
        stream = "".join(
            [
                frame
                async for chunk in send(
                    "messages", [{"role": "user", "content": "hello"}]
                )
                for frame in chunk.frames
            ]
        )
    events = parse_sse_text(stream)
    starts = [event.data for event in events if event.event == "content_block_start"]
    text_index = next(
        event["index"]
        for event in starts
        if object_payload(event["content_block"])["type"] == "text"
    )
    assert [
        event.data["index"] for event in events if event.event == "content_block_stop"
    ][-1] == text_index
    assert [
        decode_replay(
            string_payload(object_payload(event.data["delta"])["signature"])
        ).native["encrypted_content"]
        for event in events
        if object_payload(event.data.get("delta", {})).get("type") == "signature_delta"
    ] == ["opaque-original"]


@pytest.mark.asyncio
async def test_responses_retains_distinct_summary_and_full_reasoning() -> None:
    upstream = _chunks(
        [
            (
                {
                    "reasoning_details": [
                        {
                            "type": "reasoning.summary",
                            "summary": "Short summary.",
                            "index": 0,
                        }
                    ]
                },
                None,
            ),
            ({"reasoning_content": "Distinct full thought."}, None),
            ({"content": "Answer."}, "stop"),
        ]
    )
    async with _harness("chat", lambda _: (200, upstream)) as (send, _, _):
        saved = await _saved_reply(
            send("responses", [{"role": "user", "content": "hello"}]), "responses"
        )
    reasoning = saved[0]
    assert reasoning["summary"] == [{"type": "summary_text", "text": "Short summary."}]
    assert reasoning["content"] == [
        {"type": "reasoning_text", "text": "Distinct full thought."}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_hiding_readable_thinking_preserves_opaque_replay_state(
    wire: str,
) -> None:
    upstream = _chunks(
        [
            (
                {
                    "reasoning_content": "Hidden thought.",
                    "reasoning_details": [
                        {
                            "type": "reasoning.encrypted",
                            "data": "opaque-kept",
                            "index": 0,
                        }
                    ],
                },
                None,
            ),
            ({"content": "Answer."}, "stop"),
        ]
    )
    async with _harness("chat", lambda _: (200, upstream)) as (_, _, provider):
        if wire == "messages":
            stream = provider.stream_messages(
                MessagesRequest(
                    model="requested", messages=[{"role": "user", "content": "hello"}]
                ),
                provider_call(
                    "requested", reasoning=ReasoningPolicy.off(), input_tokens=0
                ),
            )
        else:
            stream = provider.stream_responses(
                OpenAIResponsesRequest(model="requested", input="hello"),
                provider_call(
                    "requested", reasoning=ReasoningPolicy.off(), input_tokens=0
                ),
            )
        output = "".join([frame async for chunk in stream for frame in chunk.frames])
    assert "Hidden thought." not in output
    events = parse_sse_text(output)
    carriers = (
        [
            object_payload(event.data["content_block"])["data"]
            for event in events
            if event.event == "content_block_start"
            and object_payload(event.data["content_block"])["type"]
            == "redacted_thinking"
        ]
        if wire == "messages"
        else [
            object_payload(event.data["item"])["encrypted_content"]
            for event in events
            if event.event == "response.output_item.done"
            and object_payload(event.data["item"])["type"] == "reasoning"
        ]
    )
    assert len(carriers) == 1
    assert chat_details(carriers[0])[0]["data"] == "opaque-kept"


def test_converted_top_level_thought_has_valid_responses_identity() -> None:
    body = build_responses_provider_request(
        MessagesRequest(
            model="native",
            messages=[
                {
                    "role": "assistant",
                    "content": "Answer.",
                    "reasoning_content": "Plan.",
                }
            ],
        ),
        reasoning=ReasoningPolicy.on(),
    )
    items: list[JsonObject] = body["input"]
    assert string_payload(items[0]["id"]).startswith("rs_")


def test_responses_summary_maps_to_structured_chat_summary() -> None:
    request = OpenAIResponsesRequest(
        model="native",
        input=[
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Short summary."}],
                "content": [{"type": "reasoning_text", "text": "Full thought."}],
                "encrypted_content": "cipher",
            },
            {"type": "message", "role": "assistant", "content": "Answer."},
        ],
    )
    body = build_responses_chat_request(
        request,
        reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
        structured_reasoning_details=True,
    ).body
    messages = body["messages"]
    assert isinstance(messages, list)
    assistant = messages[0]
    assert assistant["content"] == "Answer."
    assert assistant["reasoning_details"] == [
        {"type": "reasoning.text", "text": "Full thought."},
        {"type": "reasoning.summary", "summary": "Short summary."},
    ]
    assert json.dumps(body).count("Full thought.") == 1


def test_existing_responses_tool_delta_does_not_close_final_text() -> None:
    stream = ResponsesProviderStream(
        origin=ReplayOrigin("test", "responses", "", "", "m"),
        message_id="msg_test",
        model="native",
        input_tokens=1,
    )
    frames = stream.start()
    frames += stream.feed(
        "response.output_item.added",
        {
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "lookup",
            }
        },
    )
    frames += stream.feed(
        "response.function_call_arguments.delta", {"item_id": "fc_1", "delta": '{"q":'}
    )
    frames += stream.feed(
        "response.output_text.delta", {"item_id": "msg_answer", "delta": "Answer."}
    )
    frames += stream.feed(
        "response.function_call_arguments.delta", {"item_id": "fc_1", "delta": '"x"}'}
    )
    frames += stream.feed("response.completed", {"response": {}})
    events = parse_sse_text("".join(frames))
    starts = [event.data for event in events if event.event == "content_block_start"]
    text_index = next(
        event["index"]
        for event in starts
        if object_payload(event["content_block"])["type"] == "text"
    )
    assert [
        event.data["index"] for event in events if event.event == "content_block_stop"
    ][-1] == text_index


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_unrecognized_detail_data_is_not_a_reasoning_signature(
    wire: WireProtocol,
) -> None:
    upstream = _chunks(
        [
            (
                {
                    "reasoning_details": [
                        {"type": "provider.usage", "data": "ordinary-extra-data"}
                    ],
                    "content": "Answer.",
                },
                "stop",
            )
        ]
    )
    async with _harness("chat", lambda _: (200, upstream)) as (send, _, _):
        saved = await _saved_reply(
            send(wire, [{"role": "user", "content": "hello"}]), wire
        )
    assert "ordinary-extra-data" not in str(saved)
    blocks = object_array(saved[0]["content"]) if wire == "messages" else saved
    assert [object_payload(block)["type"] for block in blocks] == [
        "text" if wire == "messages" else "message"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_fragmented_summary_and_distinct_full_thought_replay_once(
    wire: WireProtocol,
) -> None:
    upstream = _chunks(
        [
            (
                {
                    "reasoning_details": [
                        {"type": "reasoning.summary", "summary": "Short ", "index": 0}
                    ]
                },
                None,
            ),
            (
                {
                    "reasoning_details": [
                        {"type": "reasoning.summary", "summary": "summary.", "index": 0}
                    ]
                },
                None,
            ),
            ({"reasoning_content": "Full thought."}, None),
            ({"content": "Answer."}, "stop"),
        ]
    )
    async with _harness("chat", lambda _: (200, upstream)) as (send, bodies, _):
        saved = await _saved_reply(
            send(wire, [{"role": "user", "content": "hello"}]), wire
        )
        await _saved_reply(
            send(wire, [*saved, {"role": "user", "content": "next"}]), wire
        )
    assert json.dumps(saved).count("Short summary.") == 1
    assert json.dumps(saved).count("Full thought.") == 1
    assert json.dumps(bodies[-1]).count("Short summary.") == 1
    assert json.dumps(bodies[-1]).count("Full thought.") == 1


@pytest.mark.asyncio
async def test_hidden_readable_only_cutoff_retries_without_delivered_content() -> None:
    first = _chunks(
        [
            (
                {
                    "reasoning_details": [
                        {
                            "type": "reasoning.text",
                            "text": "Hidden thought.",
                            "index": 0,
                        }
                    ]
                },
                None,
            )
        ]
    )

    class Cutoff(httpx2.AsyncByteStream):
        @override
        async def __aiter__(self):
            yield ("data: " + json.dumps(first[0]) + "\n\n").encode()
            await asyncio.sleep(0.9)

    second = _chunks([({"content": "Recovered answer."}, "stop")])
    async with _harness(
        "chat",
        lambda bodies: (200, Cutoff() if len(bodies) == 1 else second),
        max_attempts=2,
    ) as (_, bodies, provider):
        stream = provider.stream_responses(
            OpenAIResponsesRequest(model="requested", input="hello"),
            provider_call("requested", reasoning=ReasoningPolicy.off()),
        )
        raw = await delivered(stream, "responses")
    assert len(bodies) == 2
    assert "Recovered answer." in raw
    assert "Hidden thought." not in raw
    assert "response.failed" not in raw
    assert '"type": "reasoning"' not in raw


@pytest.mark.asyncio
@pytest.mark.parametrize("answer_before_done", [False, True])
async def test_completed_full_reasoning_survives_streamed_summary(
    answer_before_done: bool,
) -> None:
    upstream = deepcopy(_events_for("responses"))
    object_payload(upstream[3]["item"])["content"] = [
        {"type": "reasoning_text", "text": "Distinct full thought."}
    ]
    if answer_before_done:
        message = {
            "id": "msg_answer",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Answer.", "annotations": []}],
        }
        upstream[3:3] = [
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {**message, "status": "in_progress", "content": []},
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_answer",
                "output_index": 1,
                "content_index": 0,
                "delta": "Answer.",
            },
            {"type": "response.output_item.done", "output_index": 1, "item": message},
        ]
        array_payload(object_payload(upstream[-1]["response"])["output"]).append(
            message
        )
        for sequence, event in enumerate(upstream):
            event["sequence_number"] = sequence
    async with _harness("responses", lambda _: (200, upstream)) as (send, bodies, _):
        frames = [
            frame
            async for frame in send("messages", [{"role": "user", "content": "hello"}])
            for frame in frame.frames
        ]

        async def saved_frames():
            for frame in frames:
                yield StreamOutput((frame,))

        saved = await _saved_reply(saved_frames(), "messages")
        await _saved_reply(
            send("messages", [*saved, {"role": "user", "content": "next"}]), "messages"
        )
    assert json.dumps(saved).count("Find 17.") == 1
    assert json.dumps(saved).count("Distinct full thought.") == 1
    assert json.dumps(bodies[-1]).count("Find 17.") == 1
    assert json.dumps(bodies[-1]).count("Distinct full thought.") == 1
    if answer_before_done:
        events = parse_sse_text("".join(frames))
        text_index = next(
            event.data["index"]
            for event in events
            if event.event == "content_block_start"
            and object_payload(event.data["content_block"])["type"] == "text"
        )
        assert [
            event.data["index"]
            for event in events
            if event.event == "content_block_stop"
        ][-1] == text_index


@pytest.mark.parametrize("summary", [False, True])
def test_responses_seeded_reasoning_and_fragments_are_completed_once(
    summary: bool,
) -> None:
    stream = ResponsesProviderStream(
        origin=ReplayOrigin("test", "responses", "", "", "m"),
        message_id="msg_test",
        model="native",
        input_tokens=1,
    )
    field = "summary" if summary else "content"
    part = "summary_text" if summary else "reasoning_text"
    item = {
        "type": "reasoning",
        "id": "rs_seeded",
        field: [{"type": part, "text": "First, "}],
    }
    frames = stream.start()
    frames += stream.feed("response.output_item.added", {"item": item})
    frames += stream.feed(
        "response.reasoning_summary_text.delta"
        if summary
        else "response.reasoning_text.delta",
        {"item_id": "rs_seeded", "delta": "think."},
    )
    frames += stream.feed(
        "response.output_item.done",
        {"item": {**item, field: [{"type": part, "text": "First, think."}]}},
    )
    frames += stream.feed("response.completed", {"response": {}})
    events = parse_sse_text("".join(frames))
    assert (
        "".join(
            string_payload(object_payload(event.data["delta"])["thinking"])
            for event in events
            if object_payload(event.data.get("delta", {})).get("type")
            == "thinking_delta"
        )
        == "First, think."
    )
