"""One history policy applies to initial requests, continuation, and fallback."""

import asyncio
from collections.abc import AsyncIterator
from copy import deepcopy

import pytest
from starlette.types import Message

from free_claude_code.application.response_collection import WireProtocol
from free_claude_code.core.anthropic import aggregate_anthropic_sse_to_message
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.history_replay import readable_reasoning
from free_claude_code.core.json_types import JsonObject, JsonValue
from tests.api.test_delivered_stream_recovery import (
    assert_completed,
    public_text,
    text_events,
)
from tests.api.test_hidden_stream_retries import delivered, executed
from tests.api.test_initial_stream_holdback import GatedBody, encode
from tests.api.test_midstream_model_fallback import delivered_candidates
from tests.api.test_recovery_reasoning import followed_by_text, reasoning_events
from tests.api.test_response_streams import _serve
from tests.api.test_tool_call_buffer import _response
from tests.api.test_tool_call_buffer_transports import _tools
from tests.providers.history_support import chat_reasoning_events, history_harness
from tests.wire_payload import (
    array_payload,
    object_array,
    object_payload,
    string_payload,
)


def history() -> list[JsonObject]:
    return [
        {"role": "user", "content": "First question"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Old thought"},
                {"type": "text", "text": "Old answer"},
            ],
        },
        {"role": "user", "content": "Current question"},
    ]


def interrupted() -> list[JsonObject]:
    return followed_by_text(reasoning_events(field="content", closed=False), "Hello ")


def assert_modes(bodies: list[JsonObject]) -> None:
    assert [
        ("Old thought" in str(body), "Find 17." in str(body)) for body in bodies
    ] == [(True, True), (False, True), (False, False)]
    for body in bodies:
        rows = body.get("input", body.get("messages"))
        assert "Find 17." not in str(array_payload(rows)[-1])


@pytest.mark.asyncio
async def test_continuation_negotiates_all_modes_then_next_request_uses_cache() -> None:
    def reply(bodies: list[JsonObject]) -> tuple[int, JsonObject | list[JsonObject]]:
        if len(bodies) == 1:
            return 200, interrupted()
        if len(bodies) in {2, 3}:
            return 400, {"message": "Rejected"}
        return 200, text_events("responses", "world.")

    original = history()
    before = deepcopy(original)
    async with history_harness("responses", reply, max_attempts=4) as (send, bodies, _):
        output = await delivered(send("messages", original), "messages")
        assert len(bodies) == 4
        assert_modes(bodies[1:])
        assert_completed(parse_sse_text(output), "messages")
        assert public_text(parse_sse_text(output), "messages") == "Hello world."
        await delivered(send("messages", original), "messages")
        assert len(bodies) == 5
        assert "Old thought" not in str(bodies[-1])
    assert original == before


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["chat", "messages", "responses"])
async def test_fallback_restarts_modes_from_original_history_and_delivered_prefix(
    target: str,
) -> None:
    def first_reply(
        bodies: list[JsonObject],
    ) -> tuple[int, JsonObject | list[JsonObject]]:
        if len(bodies) == 1:
            return 200, interrupted()
        if len(bodies) in {2, 3}:
            return 400, {"message": "Rejected"}
        return 200, text_events("responses", "world ", complete=False)

    def second_reply(
        bodies: list[JsonObject],
    ) -> tuple[int, JsonObject | list[JsonObject]]:
        if len(bodies) < 3:
            return 400, {"message": "Rejected"}
        return 200, text_events(target, "again.")

    original = history()
    before = deepcopy(original)
    async with (
        history_harness("responses", first_reply, max_attempts=4) as (
            first,
            first_bodies,
            _,
        ),
        history_harness(target, second_reply, max_attempts=3) as (
            second,
            second_bodies,
            _,
        ),
    ):
        output = await delivered_candidates(
            [first, second], "messages", history=original
        )
    assert len(first_bodies) == 4 and len(second_bodies) == 3
    assert_modes(first_bodies[1:])
    assert_modes(second_bodies)
    assert original == before
    events = parse_sse_text(output)
    assert_completed(events, "messages")
    assert public_text(events, "messages") == "Hello world again."


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("field", ["content", "summary"])
async def test_repeated_thinking_alone_does_not_complete_a_continuation(
    wire: WireProtocol, field: str
) -> None:
    async with history_harness(
        "responses",
        lambda bodies: (200, reasoning_events(field=field, closed=len(bodies) > 1)),
        max_attempts=2,
    ) as (send, bodies, _):
        output = await delivered(
            send(wire, [{"role": "user", "content": "Think"}]), wire
        )
    assert len(bodies) == 2
    events = parse_sse_text(output)
    assert events[-1].event in {"error", "response.failed"}
    assert "without adding output" in output


def completed_thinking_and_text(field: str, suffix: str = "") -> list[JsonObject]:
    reasoning = reasoning_events(field=field, delta="Find 17." + suffix)
    text = text_events("responses", "world.")
    for event in text:
        if "output_index" in event:
            event["output_index"] = 1
    array_payload(object_payload(text[-1]["response"])["output"]).insert(
        0, array_payload(object_payload(reasoning[-1]["response"])["output"])[0]
    )
    return [*reasoning[:-1], *text[1:]]


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("field", ["content", "summary"])
async def test_matched_thinking_releases_answer_before_upstream_completes(
    wire: WireProtocol, field: str
) -> None:
    first = followed_by_text(reasoning_events(field=field, closed=False), "Hello ")
    second = completed_thinking_and_text(field)
    gated = GatedBody(
        encode("responses", second[:-1]), encode("responses", second[-1:])
    )
    visible = asyncio.Event()
    sent = []

    async def capture(message: Message) -> None:
        data: bytes = message.get("body", b"")
        sent.append(data)
        if b"world." in data:
            visible.set()

    async with history_harness(
        "responses",
        lambda bodies: (200, first if len(bodies) == 1 else gated),
        max_attempts=2,
    ) as (send, bodies, _):

        async def serve() -> None:
            source = send(wire, [{"role": "user", "content": "hello"}])
            response = await _response(wire, executed(source, wire))
            await _serve(response, send=capture)

        serving = asyncio.create_task(serve())
        wait_visible = asyncio.create_task(visible.wait())
        try:
            await asyncio.wait_for(gated.waiting.wait(), 2)
            done, _ = await asyncio.wait({wait_visible, serving}, timeout=1)
            assert wait_visible in done, "Answer is still waiting for upstream"
            assert not gated.release.is_set()
            assert not serving.done()
            assert len(bodies) == 2
        finally:
            gated.release.set()
            wait_visible.cancel()
            await asyncio.gather(wait_visible, return_exceptions=True)
            await asyncio.wait_for(serving, 2)

    events = parse_sse_text(b"".join(sent).decode())
    assert public_text(events, wire) == "Hello world."
    assert_completed(events, wire)
    assert gated.close_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("field", ["content", "summary"])
async def test_second_cutoff_retains_answer_after_matched_thinking(
    wire: WireProtocol, field: str
) -> None:
    first = followed_by_text(reasoning_events(field=field, closed=False), "Hello ")
    async with history_harness(
        "responses",
        lambda bodies: (
            200,
            first if len(bodies) == 1 else completed_thinking_and_text(field)[:-1],
        ),
        max_attempts=2,
    ) as (send, bodies, _):
        raw = await delivered(send(wire, [{"role": "user", "content": "hello"}]), wire)
    events = parse_sse_text(raw)
    assert len(bodies) == 2
    assert events[-1].event in {"error", "response.failed"}
    assert public_text(events, wire) == "Hello world."


@pytest.mark.asyncio
@pytest.mark.parametrize("second_cutoff", [False, True])
async def test_interleaved_thinking_continuation_keeps_new_part_and_answer(
    second_cutoff: bool,
) -> None:
    def upstream(*, continued: bool, complete: bool) -> list[JsonObject]:
        template = reasoning_events()
        item: JsonObject = {
            "type": "reasoning",
            "id": "rs_mixed",
            "content": [],
            "summary": [],
        }
        events = [
            template[0],
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": deepcopy(item),
            },
        ]
        parts = [("content", "Plan"), ("summary", "Act")]
        if continued:
            parts.append(("content", "Details"))
        for field, text in parts:
            blocks = array_payload(item[field])
            index = len(blocks)
            blocks.append(
                {
                    "type": "summary_text" if field == "summary" else "reasoning_text",
                    "text": text,
                }
            )
            kind = (
                "response.reasoning_summary_text"
                if field == "summary"
                else "response.reasoning_text"
            )
            identity = {
                "output_index": 0,
                "item_id": item["id"],
                f"{field}_index": index,
            }
            events.extend(
                [
                    {"type": f"{kind}.delta", **identity, "delta": text},
                    {"type": f"{kind}.done", **identity, "text": text},
                ]
            )
        events.append(
            {"type": "response.output_item.done", "output_index": 0, "item": item}
        )
        tail = text_events("responses", "world." if continued else "Hello ")
        for event in tail:
            if "output_index" in event:
                event["output_index"] = 1
        array_payload(object_payload(tail[-1]["response"])["output"]).insert(
            0, deepcopy(item)
        )
        events.extend(tail[1:] if complete else tail[1:-1])
        return [
            {**event, "sequence_number": sequence}
            for sequence, event in enumerate(events)
        ]

    async with history_harness(
        "responses",
        lambda bodies: (
            200,
            upstream(
                continued=len(bodies) > 1,
                complete=len(bodies) > 1 and not second_cutoff,
            ),
        ),
        max_attempts=2,
    ) as (send, bodies, _):
        raw = await delivered(
            send("responses", [{"role": "user", "content": "Think"}]), "responses"
        )
    events = parse_sse_text(raw)
    assert len(bodies) == 2
    assert (
        "".join(
            string_payload(event.data["delta"])
            for event in events
            if event.event
            in {
                "response.reasoning_text.delta",
                "response.reasoning_summary_text.delta",
            }
        )
        == "PlanActDetails"
    )
    assert public_text(events, "responses") == "Hello world."
    if second_cutoff:
        assert events[-1].event == "response.failed"
    else:
        assert_completed(events, "responses")
    snapshot = object_payload(events[-1].data["response"])["output"]
    assert [
        object_payload(part)["text"]
        for item in object_array(snapshot)
        if object_payload(item)["type"] == "reasoning"
        for field in ("content", "summary")
        for part in object_array(object_payload(item).get(field) or [])
        if object_payload(part)["text"]
    ] == ["Plan", "Act", "Details"]


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("field", ["content", "summary"])
@pytest.mark.parametrize("suffix", ["", " Act"])
async def test_followup_does_not_restore_thinking_removed_by_overlap(
    wire: WireProtocol, field: str, suffix: str
) -> None:
    first = followed_by_text(reasoning_events(field=field, closed=False), "Hello ")

    def reply(bodies: list[JsonObject]) -> tuple[int, list[JsonObject]]:
        return 200, (
            first
            if len(bodies) == 1
            else completed_thinking_and_text(field, suffix)
            if len(bodies) == 2
            else text_events("responses", "Next")
        )

    async with history_harness("responses", reply, max_attempts=2) as (send, bodies, _):
        raw = await delivered(send(wire, [{"role": "user", "content": "Think"}]), wire)
        events = parse_sse_text(raw)
        assert_completed(events, wire)
        if wire == "messages":

            async def stream() -> AsyncIterator[str]:
                yield raw

            message, error, stopped = await aggregate_anthropic_sse_to_message(stream())
            assert error is None and stopped
            content: JsonValue = message["content"]
            visible = "".join(
                string_payload(block.get("thinking", ""))
                for block in object_array(content)
            )
            saved = [{"role": "assistant", "content": deepcopy(content)}]
        else:
            saved = object_payload(events[-1].data["response"])["output"]
            visible = "".join(
                text
                for item in array_payload(saved)
                if object_payload(item).get("type") == "reasoning"
                for text, _ in readable_reasoning(object_payload(item))
            )
        assert visible == "Find 17." + suffix
        await delivered(
            send(wire, [*array_payload(saved), {"role": "user", "content": "Next"}]),
            wire,
        )
    replayed = "".join(
        text
        for item in object_array(bodies[-1]["input"])
        if item.get("type") == "reasoning"
        for text, _ in readable_reasoning(item)
    )
    assert replayed == visible


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_late_summary_alias_replays_only_thinking_delivered_after_overlap(
    wire: WireProtocol,
) -> None:
    def reply(bodies: list[JsonObject]) -> tuple[int, list[JsonObject]]:
        if len(bodies) > 2:
            return 200, text_events("chat", "Next")
        text = "Plan" if len(bodies) == 1 else "PlanAct"
        events = chat_reasoning_events(
            [
                {"reasoning_content": text},
                {
                    "reasoning_details": [
                        {"type": "reasoning.summary", "summary": text, "index": 0}
                    ]
                },
            ]
        )
        return 200, events[:-1] if len(bodies) == 1 else events

    async with history_harness("chat", reply, max_attempts=2) as (send, bodies, _):
        raw = await delivered(send(wire, [{"role": "user", "content": "hello"}]), wire)
        events = parse_sse_text(raw)
        assert_completed(events, wire)
        if wire == "messages":

            async def stream() -> AsyncIterator[str]:
                yield raw

            message, error, stopped = await aggregate_anthropic_sse_to_message(stream())
            assert error is None and stopped
            saved = [{"role": "assistant", "content": message["content"]}]
            content: JsonValue = message["content"]
            visible = "".join(
                string_payload(block.get("thinking", ""))
                for block in object_array(content)
            )
        else:
            saved = object_payload(events[-1].data["response"])["output"]
            visible = "".join(
                string_payload(object_payload(part)["text"])
                for item in array_payload(saved)
                if object_payload(item).get("type") == "reasoning"
                for part in object_array(object_payload(item).get("content") or [])
            )
        assert visible == "PlanAct"
        await delivered(
            send(wire, [*array_payload(saved), {"role": "user", "content": "Next"}]),
            wire,
        )
    replayed = [
        part
        for message in object_array(bodies[-1]["messages"])
        for part in readable_reasoning(message)
    ]
    assert "".join(text for text, _ in replayed).replace("\n", "") == "PlanAct"


@pytest.mark.asyncio
async def test_completed_alias_can_resume_as_typed_summary_without_repeating_it() -> (
    None
):
    summary = {
        "reasoning_details": [
            {"type": "reasoning.summary", "summary": "Plan", "index": 0}
        ]
    }
    first = chat_reasoning_events(
        [
            {"reasoning_content": "Plan"},
            summary,
            {"content": "Hello "},
            {"reasoning_content": "Extra"},
        ]
    )[:-1]
    second = chat_reasoning_events([summary])
    object_array(second[-1]["choices"])[0]["delta"] = {"content": "world."}
    async with history_harness(
        "chat",
        lambda bodies: (200, first if len(bodies) == 1 else second),
        max_attempts=2,
    ) as (send, bodies, _):
        raw = await delivered(
            send("responses", [{"role": "user", "content": "hello"}]), "responses"
        )
    events = parse_sse_text(raw)
    assert len(bodies) == 2
    assert_completed(events, "responses")
    assert public_text(events, "responses") == "Hello world."
    assert (
        "".join(
            string_payload(object_payload(part)["text"])
            for item in array_payload(
                object_payload(events[-1].data["response"])["output"]
            )
            if object_payload(item).get("type") == "reasoning"
            for field in ("content", "summary")
            for part in object_array(object_payload(item).get(field) or [])
        )
        == "PlanExtra"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_equal_late_alias_records_held_by_tool_gate_keep_independent_ranges(
    wire: WireProtocol,
) -> None:
    scalar = {"reasoning_content": "Plan"}
    typed = {
        "reasoning_details": [
            {"type": "reasoning.summary", "summary": "Plan", "index": 0}
        ]
    }

    def reply(bodies: list[JsonObject]) -> tuple[int, list[JsonObject]]:
        if len(bodies) == 1:
            return 200, chat_reasoning_events([scalar, typed])[:-1]
        if len(bodies) > 2:
            return 200, text_events("chat", "Next")
        return 200, chat_reasoning_events(
            [
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_read",
                            "type": "function",
                            "function": {"name": "read", "arguments": "{"},
                        }
                    ]
                },
                scalar,
                typed,
                {"content": "A"},
                scalar,
                typed,
                {"content": "B"},
                {"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]},
            ]
        )

    async with history_harness("chat", reply, max_attempts=2) as (send, bodies, _):
        raw = await delivered(
            send(wire, [{"role": "user", "content": "hello"}], tools=_tools(wire)),
            wire,
        )
        events = parse_sse_text(raw)
        assert_completed(events, wire)
        if wire == "messages":

            async def stream() -> AsyncIterator[str]:
                yield raw

            message, error, stopped = await aggregate_anthropic_sse_to_message(stream())
            assert error is None and stopped
            saved = [{"role": "assistant", "content": message["content"]}]
            content: JsonValue = message["content"]
            visible = "".join(
                string_payload(block.get("thinking", ""))
                for block in object_array(content)
            )
        else:
            saved = object_payload(events[-1].data["response"])["output"]
            visible = "".join(
                string_payload(object_payload(part)["text"])
                for item in array_payload(saved)
                if object_payload(item).get("type") == "reasoning"
                for part in object_array(object_payload(item).get("content") or [])
            )
        assert visible == "PlanPlan"
        result = (
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_read",
                        "content": "Result",
                    }
                ],
            }
            if wire == "messages"
            else {
                "type": "function_call_output",
                "call_id": "call_read",
                "output": "Result",
            }
        )
        await delivered(
            send(
                wire,
                [*array_payload(saved), result, {"role": "user", "content": "Next"}],
            ),
            wire,
        )
    replayed = [
        part
        for message in object_array(bodies[-1]["messages"])
        for part in readable_reasoning(message)
    ]
    assert "".join(text for text, _ in replayed).replace("\n", "") == "PlanPlan"


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("fallback", [False, True])
async def test_signed_sibling_is_rejected_before_late_alias_metadata_is_published(
    wire: WireProtocol, fallback: bool
) -> None:
    first = chat_reasoning_events([{"reasoning_content": "Plan"}])[:-1]
    second = chat_reasoning_events(
        [
            {"reasoning_content": "PlanAct"},
            {
                "reasoning_details": [
                    {"type": "reasoning.summary", "summary": "PlanAct", "index": 0},
                    {
                        "type": "reasoning.text",
                        "text": "Signed sibling",
                        "signature": "signed",
                        "index": 1,
                    },
                ]
            },
        ]
    )
    async with (
        history_harness(
            "chat",
            lambda bodies: (200, first if len(bodies) == 1 else second),
            max_attempts=1 if fallback else 2,
        ) as (primary, first_bodies, _),
        history_harness("chat", lambda _: (200, second), max_attempts=1) as (
            backup,
            backup_bodies,
            _,
        ),
    ):
        raw = await delivered_candidates(
            [primary, backup] if fallback else [primary], wire
        )
    events = parse_sse_text(raw)
    assert len(first_bodies) + len(backup_bodies) == 2
    assert events[-1].event in {"error", "response.failed"}
    assert "Signed sibling" not in raw
    assert "fcc:history" not in raw
    if wire == "messages":
        thinking = "".join(
            string_payload(
                object_payload(event.data.get("delta", {})).get("thinking", "")
            )
            for event in events
        )
    else:
        thinking = "".join(
            string_payload(event.data.get("delta", ""))
            for event in events
            if event.event == "response.reasoning_text.delta"
        )
    assert thinking == "PlanAct"
