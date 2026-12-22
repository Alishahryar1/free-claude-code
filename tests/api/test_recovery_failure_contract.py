"""Recovery exhaustion preserves failure semantics and public stream ownership."""

from copy import deepcopy
from itertools import pairwise
from typing import TYPE_CHECKING

import pytest
from starlette.responses import Response

from free_claude_code.api.request_outcomes import RequestOutcomeMiddleware
from free_claude_code.application.response_collection import WireProtocol
from free_claude_code.core.anthropic.sse import SSEEvent, parse_sse_text
from free_claude_code.core.continuation_stream import ContinuationStream
from free_claude_code.core.json_types import DecimalJsonObject, JsonObject
from free_claude_code.providers.admission import (
    ProviderAdmissionController,
    ProviderExecution,
    ProviderExecutionState,
)
from tests.api.asgi_support import serve_response
from tests.api.test_delivered_stream_recovery import (
    assert_completed,
    public_text,
    text_events,
)
from tests.api.test_hidden_stream_retries import delivered
from tests.providers.history_support import history_harness
from tests.wire_payload import (
    array_payload,
    int_payload,
    object_array,
    object_payload,
    string_payload,
)

if TYPE_CHECKING:
    from loguru import Record


def assert_unavailable_snapshot(events: list[SSEEvent]) -> None:
    assert events[-1].event == "response.failed"
    assert events[-1].data["type"] == "response.failed"
    assert sum(event.event == "response.failed" for event in events) == 1
    assert not any(event.event == "response.completed" for event in events)
    response = events[-1].data["response"]
    assert object_payload(response)["status"] == "failed"
    assert object_payload(response)["output"] == []
    assert object_payload(response)["usage"] is None
    assert (
        "snapshot"
        in string_payload(
            object_payload(object_payload(response)["error"])["message"]
        ).lower()
    )
    assert (
        object_payload(response)["id"]
        == object_payload(events[0].data["response"])["id"]
    )
    numbers = [int_payload(event.data["sequence_number"]) for event in events]
    assert all(left < right for left, right in pairwise(numbers))


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("continuing", [False, True])
async def test_retention_failure_does_not_claim_a_partial_final_snapshot(
    monkeypatch: pytest.MonkeyPatch, protocol: str, wire: WireProtocol, continuing: bool
) -> None:
    monkeypatch.setattr(
        "free_claude_code.core.delivered_response.RECOVERY_RETENTION_BYTES", 1200
    )

    def reply(bodies: list[JsonObject]) -> tuple[int, list[JsonObject]]:
        text = "First " if continuing and len(bodies) == 1 else "x" * 2000
        return 200, text_events(protocol, text, complete=False)

    async with history_harness(protocol, reply, max_attempts=3) as (send, bodies, _):
        raw = await delivered(send(wire, [{"role": "user", "content": "write"}]), wire)
    events = parse_sse_text(raw)
    assert len(bodies) == (2 if continuing else 1)
    assert public_text(events, wire) == ("First " if continuing else "") + "x" * 2000
    if wire == "responses":
        assert_unavailable_snapshot(events)
    else:
        assert events[-1].event == "error"
        assert sum(event.event == "error" for event in events) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("code", [None, "context_length_exceeded"])
async def test_failed_frame_keeps_error_category_and_finishes_execution(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[Record],
    limited: bool,
    code: str | None,
) -> None:
    if limited:
        monkeypatch.setattr(
            "free_claude_code.core.delivered_response.RECOVERY_RETENTION_BYTES", 1200
        )
    executions = []
    original = ProviderAdmissionController.start_execution

    def capture(
        self: ProviderAdmissionController,
        *,
        request_id: str | None = None,
        model: str | None = None,
        session_id: str | None = None,
        fallback_available: bool = False,
        api_key_number: int = 1,
    ) -> ProviderExecution:
        execution = original(
            self,
            request_id=request_id,
            model=model,
            session_id=session_id,
            fallback_available=fallback_available,
            api_key_number=api_key_number,
        )
        executions.append(execution)
        return execution

    monkeypatch.setattr(ProviderAdmissionController, "start_execution", capture)
    error = {
        "type": "rate_limit_error" if code is None else "invalid_request_error",
        "code": code,
        "param": "input",
        "message": "Provider rejected the request.",
    }

    def reply(bodies: list[JsonObject]) -> tuple[int, list[JsonObject]]:
        if len(bodies) == 1:
            return 200, text_events("responses", "First ", complete=False)
        events = text_events("responses", "x" * 2000)
        events[-1]["type"] = "response.failed"
        object_payload(events[-1]["response"]).update(status="failed", error=error)
        return 200, events

    async with history_harness("responses", reply, max_attempts=2) as (send, bodies, _):
        raw = await delivered(
            send("responses", [{"role": "user", "content": "write"}]), "responses"
        )
    events = parse_sse_text(raw)
    assert len(bodies) == 2
    assert executions[-1].state is ProviderExecutionState.FAILED
    failure = events[-1].data["response"]
    assert object_payload(object_payload(failure)["error"])["type"] == error["type"]
    assert object_payload(object_payload(failure)["error"])["code"] == code
    assert object_payload(object_payload(failure)["error"])["param"] == "input"
    assert string_payload(
        object_payload(object_payload(failure)["error"])["message"]
    ).startswith(error["message"])

    # Observe the wire alone. A live execution records its own failure reason first.
    replay = Response(raw, media_type="text/event-stream")
    _ = await serve_response(RequestOutcomeMiddleware(replay), path="/v1/responses")
    assert len(outcomes) == 1
    fields = outcomes[0]["extra"]
    assert fields["outcome"] == "failure"
    assert fields["failure_reason"] == (code if code is not None else error["type"])
    if limited:
        assert_unavailable_snapshot(events)
    else:
        assert (
            "".join(
                string_payload(object_payload(part).get("text", ""))
                for item in array_payload(object_payload(failure)["output"])
                for part in object_array(object_payload(item).get("content", []))
            )
            == "First " + "x" * 2000
        )
        assert object_payload(failure)["error"] == error


@pytest.mark.asyncio
@pytest.mark.parametrize("candidate", ["", "New text."])
async def test_production_cap_during_closures_does_not_count_as_new_output(
    candidate: str,
) -> None:
    # The production holdback releases this prefix by size before the disconnect.
    prefix = "A" * 400_000

    def reply(bodies: list[JsonObject]) -> tuple[int, list[JsonObject]]:
        return 200, text_events(
            "responses",
            prefix if len(bodies) == 1 else candidate,
            complete=len(bodies) > 1,
        )

    async with history_harness("responses", reply, max_attempts=2) as (send, bodies, _):
        raw = await delivered(
            send("responses", [{"role": "user", "content": "write"}]), "responses"
        )
    events = parse_sse_text(raw)
    assert len(bodies) == 2
    assert public_text(events, "responses") == prefix + candidate
    if candidate != "":
        assert_completed(events, "responses")
    else:
        assert_unavailable_snapshot(events)


@pytest.mark.asyncio
async def test_cap_during_closures_does_not_turn_pure_echo_into_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "free_claude_code.core.delivered_response.RECOVERY_RETENTION_BYTES", 1200
    )
    async with history_harness(
        "responses",
        lambda bodies: (
            200,
            text_events("responses", "A" * 600, complete=len(bodies) > 1),
        ),
        max_attempts=2,
    ) as (send, bodies, _):
        raw = await delivered(
            send("responses", [{"role": "user", "content": "write"}]), "responses"
        )
    events = parse_sse_text(raw)
    assert len(bodies) == 2
    assert public_text(events, "responses") == "A" * 600
    assert_unavailable_snapshot(events)


@pytest.mark.asyncio
async def test_cap_failure_formatting_does_not_reenter_a_failed_mapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "free_claude_code.core.delivered_response.RECOVERY_RETENTION_BYTES", 1200
    )
    original = ContinuationStream.prepare

    def prepare(
        self: ContinuationStream, payload: JsonObject
    ) -> list[DecimalJsonObject]:
        if payload["type"] == "response.output_text.done":
            raise ValueError("public processing failed")
        return original(self, object_payload(payload))

    monkeypatch.setattr(ContinuationStream, "prepare", prepare)
    async with history_harness(
        "responses",
        lambda bodies: (
            200,
            text_events(
                "responses",
                "First " if len(bodies) == 1 else "x" * 2000,
                complete=len(bodies) > 1,
            ),
        ),
        max_attempts=3,
    ) as (send, bodies, _):
        raw = await delivered(
            send("responses", [{"role": "user", "content": "write"}]), "responses"
        )
    events = parse_sse_text(raw)
    assert len(bodies) == 2
    assert public_text(events, "responses") == "First " + "x" * 2000
    assert_unavailable_snapshot(events)
    assert "public processing failed" in string_payload(
        object_payload(object_payload(events[-1].data["response"])["error"])["message"]
    )


ANNOTATION = {
    "type": "url_citation",
    "url": "https://example.com/source",
    "title": "Source",
    "start_index": 0,
    "end_index": 5,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("part_event", ["added", "done"])
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("continuing", [False, True])
async def test_annotated_part_blocks_continuation_before_its_item_snapshot(
    part_event: str, wire: WireProtocol, continuing: bool
) -> None:
    annotated_attempt = 2 if continuing else 1

    def reply(bodies: list[JsonObject]) -> tuple[int, list[JsonObject]]:
        if continuing and len(bodies) == 1:
            return 200, text_events("responses", "First ", complete=False)
        if len(bodies) != annotated_attempt:
            return 200, text_events("responses", "Tail.")
        events = deepcopy(text_events("responses", "Cited "))[:6]
        object_payload(events[2 if part_event == "added" else 5]["part"])[
            "annotations"
        ] = [ANNOTATION]
        return 200, events

    async with history_harness("responses", reply, max_attempts=3) as (send, bodies, _):
        raw = await delivered(send(wire, [{"role": "user", "content": "cite"}]), wire)
    events = parse_sse_text(raw)
    assert len(bodies) == annotated_attempt
    assert events[-1].event == ("error" if wire == "messages" else "response.failed")
    assert "Tail." not in public_text(events, wire)
    if continuing:
        assert not any(
            object_payload(event.data.get("part", {})).get("annotations")
            for event in events
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("annotated", [False, True])
async def test_healthy_original_response_preserves_annotations(annotated: bool) -> None:
    source = text_events("responses", "Cited ")
    if annotated:
        object_payload(source[2]["part"])["annotations"] = [ANNOTATION]
        object_payload(source[5]["part"])["annotations"] = [ANNOTATION]
    async with history_harness("responses", lambda _: (200, source)) as (
        send,
        bodies,
        _,
    ):
        raw = await delivered(
            send("responses", [{"role": "user", "content": "cite"}]), "responses"
        )
    events = parse_sse_text(raw)
    assert len(bodies) == 1
    assert_completed(events, "responses")
    assert public_text(events, "responses") == "Cited "
    assert object_array(
        object_array(object_payload(events[-1].data["response"])["output"])[0][
            "content"
        ]
    )[0]["annotations"] == ([ANNOTATION] if annotated else [])
