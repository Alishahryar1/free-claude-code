"""Gemini recovery preserves published tool calls and their replay state."""

import asyncio
import json
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import httpx
import httpx2
import pytest
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI

from free_claude_code.api.response_streams import (
    ManagedStreamingResponse,
    bind_response_lifetime,
    gemini_sse_streaming_response,
)
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.gemini.models import GeminiRequest
from free_claude_code.core.gemini.replay import decode_bundle
from free_claude_code.core.gemini.response import GeminiOutput, gemini_parts
from free_claude_code.core.history_replay import readable_reasoning
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput, completed_output
from free_claude_code.providers.anthropic_messages.transport import (
    AnthropicMessagesTransport,
)
from free_claude_code.providers.deepseek.client import _PROFILE, DeepSeekChatBehavior
from tests.api.test_delivered_stream_recovery import text_events
from tests.api.test_recovery_reasoning import followed_by_text, reasoning_events
from tests.api.test_response_streams import _serve
from tests.api.test_unified_thinking_recovery import completed_thinking_and_text
from tests.provider_calls import provider_call
from tests.providers.history_support import events_for, history_harness
from tests.providers.messages_support import (
    Endpoint,
    Wire,
    messages_events,
    messages_sse,
    messages_transport,
)
from tests.providers.test_gemini_review_regressions import TOOLS, transport
from tests.providers.test_gemini_transport import (
    chat_response,
    collect,
    collect_frames,
    gemini_request,
)
from tests.wire_payload import (
    array_payload,
    decode_object,
    int_payload,
    object_array,
    object_payload,
    string_payload,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["content", "summary"])
@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("suffix", ["", " Act"])
@pytest.mark.parametrize("interrupt_again", [False, True])
async def test_gemini_followup_replays_only_delivered_thinking_after_overlap(
    field: str, closed: bool, suffix: str, interrupt_again: bool
) -> None:
    reasoning = reasoning_events(field=field, closed=closed)
    first = followed_by_text(reasoning[:-1] if closed else reasoning, "Hello ")

    def reply(bodies: list[JsonObject]) -> tuple[int, list[JsonObject]]:
        return 200, (
            first
            if len(bodies) == 1
            else completed_thinking_and_text(field, suffix)[:-1]
            if interrupt_again and len(bodies) == 2
            else completed_thinking_and_text(field, suffix)
            if len(bodies) == 2
            else text_events("responses", "Next")
        )

    async with history_harness(
        "responses", reply, max_attempts=3 if interrupt_again else 2
    ) as (_, bodies, adapter):

        async def send(request: GeminiRequest):
            response = await gemini_sse_streaming_response(
                adapter.stream_gemini(
                    request,
                    provider_call(
                        "public",
                        request_id="gemini-overlap-replay",
                        reasoning=ReasoningPolicy.provider_default(),
                        input_tokens=0,
                    ),
                ),
                request_id="gemini-overlap-replay",
                pre_start_error_response=lambda error: JSONResponse(
                    status_code=502, content={"error": str(error)}
                ),
            )
            assert isinstance(response, ManagedStreamingResponse)
            try:
                result, _ = await collect_frames(response.body_iterator)
                return result
            finally:
                await response.aclose()

        value = await send(
            gemini_request(
                generationConfig={"thinkingConfig": {"includeThoughts": True}}
            )
        )
        content = value["candidates"][0]["content"]
        visible = "".join(
            part.get("text", "") for part in content["parts"] if part.get("thought")
        )
        assert visible == "Find 17." + suffix
        await send(
            gemini_request(
                contents=[content, {"role": "user", "parts": [{"text": "Next"}]}]
            )
        )
    replayed = "".join(
        text
        for item in object_array(bodies[-1]["input"])
        if item.get("type") == "reasoning"
        for text, _ in readable_reasoning(item)
    )
    assert replayed == visible


@pytest.mark.asyncio
@pytest.mark.parametrize("native_first", [False, True])
async def test_gemini_open_chat_group_survives_cutoff_and_overlap(
    native_first: bool,
) -> None:
    def reply(bodies: list[JsonObject]) -> tuple[int, list[JsonObject]]:
        if len(bodies) > 2:
            return 200, text_events("chat", "Next")
        thought = "Plan" if len(bodies) == 1 else "PlanAct"
        scalar = {"reasoning_content": thought}
        detail = {
            "reasoning_details": [
                {"type": "reasoning.text", "text": thought, "index": 0}
            ]
        }
        deltas = [scalar, detail] if native_first else [detail, scalar]
        if len(bodies) == 2:
            deltas.append({"content": "Answer"})
        template = events_for("chat")[0]
        events = [
            {
                **template,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            for delta in deltas
        ]
        if len(bodies) == 2:
            events.extend(text_events("chat", "", complete=True)[-1:])
        return 200, events

    async with history_harness("chat", reply, max_attempts=2) as (_, bodies, adapter):
        request = gemini_request(
            generationConfig={"thinkingConfig": {"includeThoughts": True}}
        )
        response = await gemini_sse_streaming_response(
            adapter.stream_gemini(
                request,
                provider_call(
                    "public",
                    request_id="open-chat",
                    reasoning=ReasoningPolicy.on(),
                    input_tokens=0,
                ),
            ),
            request_id="open-chat",
            pre_start_error_response=lambda error: JSONResponse(
                status_code=502, content={"error": str(error)}
            ),
        )
        assert isinstance(response, ManagedStreamingResponse)
        try:
            value, _ = await collect_frames(response.body_iterator)
        finally:
            await response.aclose()
        content = value["candidates"][0]["content"]
        assert (
            "".join(
                part.get("text", "") for part in content["parts"] if part.get("thought")
            )
            == "PlanAct"
        )
        assert all("thoughtSignature" not in part for part in content["parts"])
        followup = gemini_request(
            contents=[content, {"role": "user", "parts": [{"text": "Next"}]}]
        )
        await collect(
            adapter.stream_gemini(
                followup,
                provider_call(
                    "public",
                    request_id="chat-followup",
                    reasoning=ReasoningPolicy.on(),
                    input_tokens=0,
                ),
            )
        )
    replayed = "".join(
        text
        for message in object_array(bodies[-1]["messages"])
        if message.get("role") == "assistant"
        for text, _ in readable_reasoning(
            {
                key: value
                for key, value in message.items()
                if key in {"reasoning_content", "reasoning", "reasoning_details"}
            }
        )
    )
    assert replayed.count("Plan") == replayed.count("Act") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("visible", [False, True])
@pytest.mark.parametrize("invisible_retry", [False, True])
async def test_public_continuation_uses_delivered_thinking_without_native_copies(
    visible: bool, invisible_retry: bool
) -> None:
    sent = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent.append(decode_object(request.content))
        first = len(sent) == 1
        if invisible_retry and len(sent) == 2:
            return httpx2.Response(503, json={"error": "temporarily unavailable"})
        return chat_response(
            [
                {
                    "reasoning_content": "original thought"
                    if first
                    else "replacement thought"
                },
                {"content": "visible " * 10000 if first else " continued"},
            ],
            finish=None if first else "stop",
        )

    async with AsyncOpenAI(
        api_key="test",
        base_url="https://source.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    ) as client:
        adapter = transport(client, DeepSeekChatBehavior(_PROFILE))
        response = await gemini_sse_streaming_response(
            adapter.stream_gemini(
                gemini_request(
                    tools=TOOLS,
                    generationConfig={"thinkingConfig": {"includeThoughts": visible}},
                ),
                provider_call("model"),
            ),
            request_id="replay-continuation",
            pre_start_error_response=lambda error: JSONResponse(
                status_code=502, content={"error": str(error)}
            ),
        )
        assert isinstance(response, ManagedStreamingResponse)
        try:
            value, _ = await collect_frames(response.body_iterator)
        finally:
            await response.aclose()
    assert len(sent) == (3 if invisible_retry else 2)
    for body in sent[1:]:
        assert ("original thought" in json.dumps(body)) is visible
    signatures = [
        part["thoughtSignature"]
        for part in value["candidates"][0]["content"]["parts"]
        if "thoughtSignature" in part
    ]
    assert not signatures
    assert "".join(
        part.get("text", "")
        for part in value["candidates"][0]["content"]["parts"]
        if part.get("thought")
    ) == ("original thoughtreplacement thought" if visible else "")


@pytest.mark.asyncio
async def test_large_delivered_reasoning_prevents_unsafe_public_continuation() -> None:
    sent = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent.append(decode_object(request.content))
        return chat_response(
            [
                {"reasoning_content": "native thought " * 100000},
                {"content": "visible " * 10000},
            ],
            finish=None,
        )

    async with AsyncOpenAI(
        api_key="test",
        base_url="https://source.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    ) as client:
        adapter = transport(client, DeepSeekChatBehavior(_PROFILE))
        response = await gemini_sse_streaming_response(
            adapter.stream_gemini(
                gemini_request(
                    generationConfig={"thinkingConfig": {"includeThoughts": True}}
                ),
                provider_call("model"),
            ),
            request_id="native-retention",
            pre_start_error_response=lambda error: JSONResponse(
                status_code=502, content={"error": str(error)}
            ),
        )
        assert isinstance(response, ManagedStreamingResponse)
        try:
            raw = "".join([str(chunk) async for chunk in response.body_iterator])
        finally:
            await response.aclose()
    assert len(sent) == 1
    values = [event.data for event in parse_sse_text(raw)]
    assert int_payload(object_payload(values[-1]["error"])["code"]) >= 400
    assert not any(
        object_payload(candidate).get("finishReason")
        for value in values
        for candidate in array_payload(value.get("candidates", []))
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("visible", [False, True])
async def test_public_continuation_retains_unencrypted_responses_reasoning(
    visible: bool,
) -> None:
    def reply(bodies: list[JsonObject]) -> tuple[int, list[JsonObject]]:
        first = len(bodies) == 1
        events = text_events(
            "responses",
            "visible " * 10000 if first else " continued",
            complete=not first,
        )
        if first:
            events.insert(
                1,
                {
                    "type": "response.output_item.done",
                    "output_index": 1,
                    "item": {
                        "type": "reasoning",
                        "id": "reasoning-source",
                        "summary": [
                            {"type": "summary_text", "text": "original summary"}
                        ],
                    },
                },
            )
        return 200, events

    async with history_harness("responses", reply, max_attempts=2) as (
        _,
        bodies,
        adapter,
    ):
        response = await gemini_sse_streaming_response(
            adapter.stream_gemini(
                gemini_request(
                    generationConfig={"thinkingConfig": {"includeThoughts": visible}}
                ),
                provider_call(
                    "public",
                    request_id="responses-replay",
                    reasoning=ReasoningPolicy.provider_default(),
                    input_tokens=0,
                ),
            ),
            request_id="responses-replay",
            pre_start_error_response=lambda error: JSONResponse(
                status_code=502, content={"error": str(error)}
            ),
        )
        assert isinstance(response, ManagedStreamingResponse)
        try:
            value, _ = await collect_frames(response.body_iterator)
        finally:
            await response.aclose()
    assert len(bodies) == 2
    assert ("original summary" in json.dumps(bodies[1])) is visible
    parts = value["candidates"][0]["content"]["parts"]
    assert all("thoughtSignature" not in part for part in parts)
    assert "".join(part.get("text", "") for part in parts if part.get("thought")) == (
        "original summary" if visible else ""
    )


@pytest.mark.asyncio
async def test_messages_success_keeps_completed_reasoning_replay_and_calls() -> None:
    requests = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        events: list[JsonObject] = [
            *messages_events("x" * 70_000)[:4],
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {
                    "type": "thinking",
                    "thinking": "thought",
                    "signature": "signed",
                },
            },
            {"type": "content_block_stop", "index": 1},
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {
                    "type": "tool_use",
                    "id": "call-a",
                    "name": "read",
                    "input": {"path": "a"},
                },
            },
            {"type": "content_block_stop", "index": 2},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
            {"type": "message_stop"},
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Wire([messages_sse(*events)]),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        body = messages_transport(client).stream_gemini(
            gemini_request(tools=[{"functionDeclarations": [{"name": "read"}]}]),
            provider_call("model"),
            endpoint_context=Endpoint(),
        )
        response = await gemini_sse_streaming_response(
            body,
            request_id="handoff",
            pre_start_error_response=lambda error: JSONResponse(
                status_code=502, content={"failure": str(error)}
            ),
        )
        assert isinstance(response, ManagedStreamingResponse)
        try:
            value, _ = await collect_frames(response.body_iterator)
        finally:
            await response.aclose()
    parts = value["candidates"][0]["content"]["parts"]
    assert len(requests) == 1
    assert len([part for part in parts if "functionCall" in part]) == 1
    carriers = [
        part["thoughtSignature"] for part in parts if "thoughtSignature" in part
    ]
    assert len(carriers) == 1
    bundle = decode_bundle(carriers[0])
    assert bundle is not None and bundle.records[0].native["signature"] == "signed"


@pytest.mark.asyncio
async def test_responses_handoff_keeps_source_order_and_echo_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = {
        "type": "reasoning",
        "id": "rs_first",
        "summary": [{"type": "summary_text", "text": "Alpha"}],
        "encrypted_content": "first",
    }
    second = {
        "type": "reasoning",
        "id": "rs_second",
        "summary": [{"type": "summary_text", "text": "Beta"}],
        "encrypted_content": "second",
    }
    call = {
        "type": "function_call",
        "id": "fc",
        "call_id": "call_read",
        "name": "read",
        "arguments": "{}",
        "status": "completed",
    }
    events = [
        {"type": "response.output_item.done", "output_index": index, "item": item}
        for index, item in [(1, second), (0, first), (2, call)]
    ]
    async with history_harness(
        "responses", lambda _: (200, events), max_attempts=1
    ) as (
        _,
        bodies,
        adapter,
    ):
        response = await gemini_sse_streaming_response(
            adapter.stream_gemini(
                gemini_request(
                    generationConfig={"thinkingConfig": {"includeThoughts": True}},
                    tools=[{"functionDeclarations": [{"name": "read"}]}],
                ),
                provider_call(
                    "public",
                    request_id="ordered-handoff",
                    reasoning=ReasoningPolicy.provider_default(),
                    input_tokens=0,
                ),
            ),
            request_id="ordered-handoff",
            pre_start_error_response=lambda error: JSONResponse(
                status_code=502, content={"error": str(error)}
            ),
        )
        assert isinstance(response, ManagedStreamingResponse)
        try:
            value, _ = await collect_frames(response.body_iterator)
        finally:
            await response.aclose()
    assert len(bodies) == 1
    parts = value["candidates"][0]["content"]["parts"]
    bundle = decode_bundle(
        next(part["thoughtSignature"] for part in parts if "thoughtSignature" in part)
    )
    assert bundle is not None
    assert [record.native for record in bundle.records] == [first, second]
    assert bundle.protected_echo == ((1, 0, 4), (0, 4, 9))
    assert [part["functionCall"]["id"] for part in parts if "functionCall" in part] == [
        "call_read"
    ]
    assert "usageMetadata" not in value


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
@pytest.mark.parametrize("stage", ["hidden", "portable", "structured", "retention"])
async def test_gemini_recovery_uses_published_evidence(
    protocol: str, stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = (
        "x" * 1_100_000
        if stage == "retention"
        else '{"value":'
        if stage == "structured"
        else "Hello world"
    )

    def reply(bodies: list[JsonObject]) -> tuple[int, JsonValue]:
        if len(bodies) == 1 and stage == "hidden":
            return 200, []
        return 200, text_events(
            protocol,
            prefix if len(bodies) == 1 else "world again",
            complete=len(bodies) > 1,
        )

    request = gemini_request(
        **(
            {
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": {"type": "object"},
                }
            }
            if stage == "structured"
            else {}
        )
    )
    async with history_harness(protocol, reply, max_attempts=2) as (
        _,
        bodies,
        transport,
    ):
        if isinstance(transport, AnthropicMessagesTransport):
            stream = transport.stream_gemini(
                request,
                provider_call(
                    "public",
                    request_id="recovery",
                    reasoning=ReasoningPolicy.provider_default(),
                ),
                endpoint_context=Endpoint(),
            )
        else:
            stream = transport.stream_gemini(
                request,
                provider_call(
                    "public",
                    request_id="recovery",
                    reasoning=ReasoningPolicy.provider_default(),
                    input_tokens=0,
                ),
            )
        response = await gemini_sse_streaming_response(
            stream,
            request_id="recovery",
            pre_start_error_response=lambda error: JSONResponse(
                status_code=502, content={"failure": str(error)}
            ),
        )
        assert isinstance(response, ManagedStreamingResponse)
        try:
            raw = "".join([str(chunk) async for chunk in response.body_iterator])
        finally:
            await response.aclose()
    values = [event.data for event in parse_sse_text(raw)]
    text = "".join(
        string_payload(part.get("text", ""))
        for value in values
        for part in gemini_parts(value)
    )
    if stage in {"structured", "retention"}:
        assert len(bodies) == 1
        assert int_payload(object_payload(values[-1]["error"])["code"]) >= 400
        assert not any(
            object_payload(candidate).get("finishReason")
            for value in values
            for candidate in array_payload(value.get("candidates", []))
        )
        assert text == prefix
    else:
        assert len(bodies) == 2
        assert text == ("world again" if stage == "hidden" else "Hello world again")
        assert object_array(values[-1]["candidates"])[0]["finishReason"] == "STOP"
        assert len({value["responseId"] for value in values}) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["prefetch", "text", "call"])
async def test_gemini_cancel_closes_source_before_releasing_lease(phase: str) -> None:
    entered, closed = asyncio.Event(), asyncio.Event()
    release = AsyncMock()

    async def source() -> AsyncIterator[StreamOutput]:
        try:
            output = GeminiOutput("cancel", "model", include_thoughts=False)
            if phase != "prefetch":
                part: JsonObject = (
                    {"text": "started"}
                    if phase == "text"
                    else {"functionCall": {"id": "call", "name": "read", "args": {}}}
                )
                yield completed_output(output.part(part))
            entered.set()
            await asyncio.Event().wait()
        finally:
            closed.set()

    async def consume() -> None:
        response = await gemini_sse_streaming_response(
            source(),
            request_id="cancel",
            pre_start_error_response=lambda error: JSONResponse(
                status_code=502, content={"error": str(error)}
            ),
        )
        assert isinstance(response, ManagedStreamingResponse)
        await bind_response_lifetime(response, release)
        await _serve(response)

    task = asyncio.create_task(consume())
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()
    if phase != "prefetch":
        release.assert_awaited_once()
    else:
        release.assert_not_awaited()  # The handler still owns a lease before binding.
