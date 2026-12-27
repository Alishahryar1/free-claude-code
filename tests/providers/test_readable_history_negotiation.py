"""Acceptance-based history correction through the real provider transports."""

import json
from copy import deepcopy
from dataclasses import replace

import httpx
import pytest

from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.history_replay import (
    HistoryMode,
    ReplayOrigin,
    ReplayRecord,
    encode_replay,
)
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.providers.anthropic_messages.transport import (
    AnthropicMessagesTransport,
)
from free_claude_code.providers.deepseek import DeepSeekProvider
from free_claude_code.providers.endpoint_types import HttpEndpoint
from free_claude_code.providers.history_negotiation import (
    HistoryModeCache,
    HistoryNegotiation,
    RequestHistory,
    resolve_history_overrides,
)
from tests.provider_calls import provider_call
from tests.providers.history_support import events_for, history_harness, saved_reply
from tests.providers.messages_support import (
    messages_events,
    messages_sse,
    messages_transport,
)
from tests.providers.support import immediate_admission, make_provider_config
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_array,
    object_payload,
)


def readable_history() -> list[JsonObject]:
    return [
        {"role": "user", "content": "First"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Old"},
                {"type": "text", "text": "First answer"},
            ],
        },
        {"role": "user", "content": "Next"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "New"},
                {"type": "text", "text": "Next answer"},
            ],
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("foreign_carrier", [False, True])
async def test_deepseek_tool_history_keeps_empty_reasoning_after_native_filtering(
    foreign_carrier: bool,
) -> None:
    opaque = "cipher"
    if foreign_carrier:
        opaque = encode_replay(
            ReplayRecord(
                ReplayOrigin(
                    "OPENAI_API", "responses", "https://openai.test/v1", "", "model"
                ),
                {
                    "type": "reasoning",
                    "id": "rs_a",
                    "summary": [{"type": "summary_text", "text": "Use search"}],
                    "encrypted_content": "cipher",
                },
            )
        )
    request = MessagesRequest.model_validate(
        {
            "model": "deepseek-reasoner",
            "messages": [
                {"role": "user", "content": "Question"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking", "data": opaque},
                        {
                            "type": "tool_use",
                            "id": "call_1",
                            "name": "search",
                            "input": {},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_1",
                            "content": "Result",
                        }
                    ],
                },
            ],
            "tools": [
                {"name": "search", "input_schema": {"type": "object", "properties": {}}}
            ],
        }
    )
    original = request.model_dump()

    def reply(bodies: list[JsonObject]) -> tuple[int, JsonValue]:
        assistant = next(
            m
            for m in object_array(bodies[-1]["messages"])
            if object_payload(m)["role"] == "assistant"
        )
        if "reasoning_content" not in assistant:
            return 400, {
                "message": "Missing reasoning_content in assistant tool history"
            }
        return 200, events_for("chat")

    async with history_harness(
        "chat",
        reply,
        chat_provider_factory=lambda: DeepSeekProvider(
            make_provider_config(api_key="a", base_url="https://provider.test/v1"),
            admission=immediate_admission(),
        ),
    ) as (_, bodies, provider):
        await saved_reply(
            provider.stream_messages(
                request,
                provider_call(
                    "public",
                    request_id="test",
                    reasoning=ReasoningPolicy.on(),
                    input_tokens=0,
                ),
            ),
            "messages",
        )
    assert len(bodies) == 1
    assistant = next(
        m
        for m in object_array(bodies[0]["messages"])
        if object_payload(m)["role"] == "assistant"
    )
    assert object_payload(assistant)["reasoning_content"] == ""
    assert "reasoning_details" not in assistant
    assert object_payload(assistant)["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "search", "arguments": "{}"},
        }
    ]
    assert request.model_dump() == original


@pytest.mark.asyncio
async def test_http_400_tries_all_current_none_without_changing_source() -> None:
    def reply(bodies: list[JsonObject]) -> tuple[int, JsonValue]:
        if len(bodies) < 3:
            return 400, {"type": "invalid_request_error", "message": "Rejected"}
        return 200, events_for("chat")

    history = readable_history()
    original = deepcopy(history)
    async with history_harness("chat", reply) as (send, bodies, _):
        await saved_reply(send("messages", history), "messages")
    assert len(bodies) == 3
    fields = [
        [
            m.get("reasoning_content")
            for m in object_array(body["messages"])
            if object_payload(m)["role"] == "assistant"
        ]
        for body in bodies
    ]
    assert fields == [["Old", "New"], [None, "New"], [None, None]]
    assert [
        [
            object_payload(m)["content"]
            for m in object_array(body["messages"])
            if object_payload(m)["role"] == "assistant"
        ]
        for body in bodies
    ] == [["First answer", "Next answer"]] * 3
    assert history == original


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "responses", "messages"])
async def test_modes_are_shared_across_transports_and_cached(protocol: str) -> None:
    def reply(bodies: list[JsonObject]) -> tuple[int, JsonValue]:
        if len(bodies) < 3:
            return 400, {"type": "invalid_request_error", "message": "Rejected"}
        return 200, events_for(protocol)

    async with history_harness(protocol, reply) as (send, bodies, _):
        await saved_reply(send("messages", readable_history()), "messages")
        await saved_reply(send("messages", readable_history()), "messages")
        assert len(bodies) == 4
        assert bodies[2] == bodies[3] or protocol == "responses"
        expected_thoughts: tuple[tuple[str, ...], ...] = (
            ("Old", "New"),
            ("New",),
            (),
            (),
        )
        for body, expected in zip(bodies, expected_thoughts, strict=True):
            serialized = json.dumps(body)
            for thought in ("Old", "New"):
                assert (thought in serialized) == (thought in expected)
            assert "First answer" in serialized and "Next answer" in serialized


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "responses", "messages"])
async def test_cached_none_rejection_restores_all(protocol: str) -> None:
    def reply(bodies: list[JsonObject]) -> tuple[int, JsonValue]:
        if len(bodies) in {1, 2, 4}:
            return 400, {"message": "Rejected"}
        return 200, events_for(protocol)

    async with history_harness(protocol, reply) as (send, bodies, _):
        await saved_reply(send("messages", readable_history()), "messages")
        await saved_reply(send("messages", readable_history()), "messages")
        assert len(bodies) == 5
        assert "Old" not in json.dumps(bodies[3])
        assert "Old" in json.dumps(bodies[4])
        assert "New" in json.dumps(bodies[4])


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "responses", "messages"])
@pytest.mark.parametrize("status", [401, 403, 404, 422, 429, 500])
async def test_non_400_does_not_change_mode(protocol: str, status: int) -> None:
    def reply(bodies: object) -> tuple[int, JsonValue]:
        return status, {"type": "invalid_request_error", "message": "Rejected"}

    async with history_harness(protocol, reply, max_attempts=3) as (send, bodies, _):
        with pytest.raises(ExecutionFailure):
            await saved_reply(send("messages", readable_history()), "messages")
        assert len(bodies) > 0
        assert all(
            "Old" in json.dumps(body) and "New" in json.dumps(body) for body in bodies
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "responses", "messages"])
async def test_total_rejection_does_not_teach_success(protocol: str) -> None:
    reject = True

    def reply(bodies: object) -> tuple[int, JsonValue]:
        return (400, {"message": "Rejected"}) if reject else (200, events_for(protocol))

    async with history_harness(protocol, reply) as (send, bodies, _):
        with pytest.raises(ExecutionFailure):
            await saved_reply(send("messages", readable_history()), "messages")
        assert len(bodies) == 3
        reject = False
        await saved_reply(send("messages", readable_history()), "messages")
        assert "Old" in json.dumps(bodies[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "responses", "messages"])
async def test_equivalent_current_and_none_are_not_sent_twice(protocol: str) -> None:
    history = readable_history()[:3]
    async with history_harness(protocol, lambda _: (400, {"message": "Rejected"})) as (
        send,
        bodies,
        _,
    ):
        with pytest.raises(ExecutionFailure):
            await saved_reply(send("messages", history), "messages")
        assert len(bodies) == 2


def cache_origin() -> ReplayOrigin:
    return ReplayOrigin(
        "provider", "chat", "https://provider.test/v1", "private-credential", "model"
    )


def cache_source() -> JsonObject:
    return {
        "model": "model",
        "messages": [
            {"role": "assistant", "content": "Answer", "reasoning_content": "Old"},
            {"role": "user", "content": "Next"},
            {"role": "assistant", "content": "Answer", "reasoning_content": "New"},
        ],
    }


@pytest.mark.parametrize("dimension", ["endpoint", "model"])
def test_destination_change_restarts_mode_order_and_seen_shapes(dimension: str) -> None:
    cache = HistoryModeCache()
    origin = cache_origin()
    state = HistoryNegotiation(cache, origin)
    source = cache_source()
    _ = state.prepare(source, origin)
    assert state.rejected() is not None
    _ = state.prepare(source, origin)
    original_mode = state.mode
    assert original_mode is HistoryMode.CURRENT

    target = (
        replace(origin, endpoint="https://new.test/v1")
        if dimension == "endpoint"
        else replace(origin, model="new")
    )
    target_key = (target.provider, target.endpoint, target.protocol, target.model)
    assert cache.update(target_key, 0, HistoryMode.NONE) is not None
    source = {**source, "model": target.model}
    wire = state.prepare(source, target)
    assert "Old" not in json.dumps(wire) and "New" not in json.dumps(wire)
    cached_mode = state.mode
    assert cached_mode is HistoryMode.NONE
    assert state.rejected() is not None
    wire = state.prepare(source, target)
    assert "Old" in json.dumps(wire) and "New" in json.dumps(wire)
    assert state.mode is HistoryMode.ALL
    state.accepted()
    assert cache.read(target_key).mode is HistoryMode.ALL


def test_credential_refresh_at_same_destination_keeps_negotiation_progress() -> None:
    state = HistoryNegotiation(HistoryModeCache(), cache_origin())
    _ = state.prepare(cache_source(), cache_origin())
    assert state.rejected() is not None
    refreshed = replace(cache_origin(), connection="refreshed")
    wire = state.prepare(cache_source(), refreshed)
    assert "Old" not in json.dumps(wire) and "New" in json.dumps(wire)
    assert state.mode is HistoryMode.CURRENT
    assert state.rejected() is not None
    wire = state.prepare(cache_source(), refreshed)
    assert "New" not in json.dumps(wire)
    assert state.rejected() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("new_status", [200, 400])
async def test_auth_refresh_uses_new_endpoint_mode(
    new_status: int,
) -> None:
    class Endpoint:
        fresh = False

        async def endpoint(self, *, force_refresh: bool = False) -> HttpEndpoint:
            self.fresh |= force_refresh
            return HttpEndpoint(
                "https://new.test/v1" if self.fresh else "https://old.test/v1",
                {},
                "token",
            )

    bodies = []

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append((request.url.host, decode_object(request.content)))
        if request.url.host == "old.test":
            return httpx.Response(
                401,
                json={"error": {"type": "authentication_error", "message": "expired"}},
            )
        if new_status == 400:
            return httpx.Response(400, json={"error": {"message": "Rejected"}})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=messages_sse(*messages_events()),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        cache = HistoryModeCache()
        adapter = messages_transport(client, history_cache=cache)
        for endpoint, mode in [("old", HistoryMode.NONE), ("new", HistoryMode.ALL)]:
            assert (
                cache.update(
                    (
                        "test/messages",
                        f"https://{endpoint}.test/v1",
                        "messages",
                        "route",
                    ),
                    0,
                    mode,
                )
                is not None
            )
        stream = adapter.stream_messages(
            MessagesRequest.model_validate(
                {"model": "route", "messages": readable_history()}
            ),
            provider_call("route", reasoning=ReasoningPolicy.provider_default()),
            endpoint_context=Endpoint(),
        )
        if new_status == 400:
            with pytest.raises(ExecutionFailure):
                await saved_reply(stream, "messages")
        else:
            await saved_reply(stream, "messages")
            assert (
                cache.read(
                    ("test/messages", "https://new.test/v1", "messages", "route")
                ).mode
                is HistoryMode.ALL
            )
    # The refresh uses the second try; the new endpoint's other modes are free.
    new_requests = 1 if new_status == 200 else 3
    assert [host for host, _ in bodies] == ["old.test"] + ["new.test"] * new_requests
    assert "Old" not in json.dumps(bodies[0][1]) and "New" not in json.dumps(
        bodies[0][1]
    )
    assert "Old" in json.dumps(bodies[1][1]) and "New" in json.dumps(bodies[1][1])


def test_late_cold_completion_cannot_replace_newer_suggestion() -> None:
    cache = HistoryModeCache()
    origin = cache_origin()
    early = HistoryNegotiation(cache, origin)
    late = HistoryNegotiation(cache, origin)
    for state in (early, late):
        _ = state.prepare(cache_source(), origin)
    assert early.rejected() is not None
    _ = early.prepare(cache_source(), origin)
    early.accepted()
    late.accepted()
    assert HistoryNegotiation(cache, origin).mode is HistoryMode.CURRENT


def test_cached_invalidation_keeps_update_token_but_cannot_replace_newer_acceptance() -> (
    None
):
    cache = HistoryModeCache()
    origin = cache_origin()
    seed = HistoryNegotiation(cache, origin)
    _ = seed.prepare(cache_source(), origin)
    seed.accepted()
    stale = HistoryNegotiation(cache, origin)
    _ = stale.prepare(cache_source(), origin)
    assert stale.rejected() is not None
    fresh = HistoryNegotiation(cache, origin)
    _ = fresh.prepare(cache_source(), origin)
    fresh.accepted()
    _ = stale.prepare(cache_source(), origin)
    stale.accepted()
    assert HistoryNegotiation(cache, origin).mode is HistoryMode.ALL
    assert "private-credential" not in repr(cache._entries)
    assert "Answer" not in repr(cache._entries)


@pytest.mark.parametrize(
    "field,value",
    [
        ("provider", "other"),
        ("endpoint", "https://provider.test/v2"),
        ("protocol", "responses"),
        ("model", "other"),
    ],
)
def test_cache_dimensions(field: str, value: str) -> None:
    cache = HistoryModeCache()
    origin = cache_origin()
    state = HistoryNegotiation(cache, origin)
    _ = state.prepare(cache_source(), origin)
    assert state.rejected() is not None
    _ = state.prepare(cache_source(), origin)
    state.accepted()
    if field == "protocol":
        assert value == "responses"
        other = replace(origin, protocol=value)
    elif field == "provider":
        other = replace(origin, provider=value)
    elif field == "endpoint":
        other = replace(origin, endpoint=value)
    else:
        assert field == "model"
        other = replace(origin, model=value)
    assert HistoryNegotiation(cache, other).mode is HistoryMode.ALL
    assert (
        HistoryNegotiation(cache, replace(origin, connection="another-account")).mode
        is HistoryMode.CURRENT
    )
    cache.clear()
    assert HistoryNegotiation(cache, origin).mode is HistoryMode.ALL


def test_sdk_history_and_model_override_project_without_conflicting_overlay() -> None:
    original: JsonObject = {
        "model": "wrong",
        "messages": [],
        "extra_body": {**cache_source(), "temperature": 0.4},
    }
    resolved = resolve_history_overrides(original)
    assert resolved["model"] == "model"
    state = HistoryNegotiation(HistoryModeCache(), cache_origin())
    all_body = state.prepare(resolved, cache_origin())
    assert "Old" in json.dumps(all_body)
    assert state.rejected() is not None
    _ = state.prepare(resolved, cache_origin())
    assert state.rejected() is not None
    none_body = state.prepare(resolved, cache_origin())
    assert "Old" not in json.dumps(none_body)
    assert "New" not in json.dumps(none_body)
    assert none_body["extra_body"] == {"temperature": 0.4}
    assert original["messages"] == []


class _NativeEndpoint:
    async def endpoint(self, *, force_refresh: bool = False) -> HttpEndpoint:
        return HttpEndpoint("https://provider.test/v1", {})


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_native_messages_negotiates_stream_and_json_and_reuses_cache(
    streaming: bool,
) -> None:
    bodies = []
    cache = HistoryModeCache()

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(decode_object(request.content))
        if len(bodies) < 3:
            return httpx.Response(
                400,
                json={
                    "error": {"type": "invalid_request_error", "message": "Rejected"}
                },
            )
        if not streaming:
            return httpx.Response(
                200,
                json={
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": "model",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            )
        events = events_for("messages")
        raw = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=raw
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        transport = AnthropicMessagesTransport(
            client=client,
            admission=immediate_admission(),
            history_cache=cache,
            provider_name="native",
            replay_scope="native",
            read_timeout_s=30,
        )
        for _ in range(2):
            result = [
                event
                async for event in transport.forward_messages(
                    {
                        "model": "model",
                        "messages": readable_history(),
                        "max_tokens": 100,
                        "stream": streaming,
                    },
                    provider_call("public", request_id="native-history"),
                    endpoint_context=_NativeEndpoint(),
                    headers={},
                )
            ]
            assert len(result) > 0
    assert len(bodies) == 4
    assert "Old" in json.dumps(bodies[0])
    assert "Old" not in json.dumps(bodies[1]) and "New" in json.dumps(bodies[1])
    assert "New" not in json.dumps(bodies[2])
    assert bodies[2] == bodies[3]


def test_precise_native_repair_keeps_other_records_in_same_carrier() -> None:
    from free_claude_code.core.history_replay import ReplayRecord, encode_replay
    from free_claude_code.providers.request_correction import (
        Correction,
        Rejection,
        RequestCorrector,
    )

    origin = cache_origin()
    first = {"type": "reasoning.text", "text": "First", "signature": "first-sig"}
    second = {"type": "reasoning.text", "text": "Second", "signature": "second-sig"}
    carrier = encode_replay(
        ReplayRecord(origin, {"reasoning_details": [first, second]})
    )
    source: JsonObject = {
        "model": "model",
        "messages": [
            {
                "role": "assistant",
                "content": "Answer",
                "reasoning_details": [{"type": "reasoning.encrypted", "data": carrier}],
            }
        ],
    }
    corrections = RequestCorrector("chat")
    history = RequestHistory(HistoryModeCache())
    sent = history.prepare(source, origin)
    response = httpx.Response(
        400,
        request=httpx.Request("POST", "https://provider.test"),
        json={
            "error": {
                "code": "invalid_signature",
                "message": "invalid signature",
                "param": "messages[0].reasoning_details[0]",
            }
        },
    )
    error = httpx.HTTPStatusError(
        "rejected", request=response.request, response=response
    )
    corrected = corrections.correct(
        Rejection(
            error,
            source,
            sent,
            history_source=history.source,
            history_paths=history.paths,
        )
    )
    assert isinstance(corrected, Correction)
    retried = history.prepare(corrected.body, origin)
    assert object_array(retried["messages"])[0]["reasoning_details"] == [second]
    assert "first-sig" not in json.dumps(retried)
    original = object_array(source["messages"])[0]
    assert object_array(original["reasoning_details"])[0]["data"] == carrier


@pytest.mark.asyncio
async def test_scoped_native_correction_then_all_restores_only_readable_source() -> (
    None
):
    history: list[JsonObject] = [
        {
            "type": "reasoning",
            "content": [{"type": "reasoning_text", "text": "Old"}],
            "summary": [],
        },
        {
            "type": "reasoning",
            "id": "rs_signed",
            "encrypted_content": "cipher",
            "summary": [],
        },
        {"role": "assistant", "content": "Answer"},
        {"role": "user", "content": "Next"},
        {
            "type": "reasoning",
            "content": [{"type": "reasoning_text", "text": "New"}],
            "summary": [],
        },
        {"role": "assistant", "content": "Next answer"},
    ]
    original = deepcopy(history)

    def reply(bodies: list[JsonObject]) -> tuple[int, JsonValue]:
        if len(bodies) in {1, 2, 5}:
            return 400, {"message": "Rejected"}
        if len(bodies) == 4:
            assert (
                object_payload(array_payload(bodies[-1]["input"])[0])["id"]
                == "rs_signed"
            )
            return 400, {
                "code": "invalid_encrypted_content",
                "message": "Invalid cipher",
                "param": "input[0]",
            }
        return 200, events_for("responses")

    async with history_harness("responses", reply) as (send, bodies, _):
        await saved_reply(send("responses", history), "responses")
        await saved_reply(send("responses", history), "responses")
        assert len(bodies) == 6
        assert "Old" in json.dumps(bodies[-1]) and "New" in json.dumps(bodies[-1])
        assert "cipher" not in json.dumps(bodies[-1])
        assert history == original


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "responses", "messages"])
async def test_first_in_band_error_neither_changes_mode_nor_teaches_acceptance(
    protocol: str,
) -> None:
    reject = True

    def reply(bodies: object) -> tuple[int, JsonValue]:
        if reject:
            event = {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "400 bad request",
                    "code": "invalid_request_error",
                },
            }
            return 200, [event]
        return 200, events_for(protocol)

    async with history_harness(protocol, reply, max_attempts=2) as (send, bodies, _):
        with pytest.raises(ExecutionFailure):
            await saved_reply(send("messages", readable_history()), "messages")
        assert all("Old" in json.dumps(body) for body in bodies)
        reject = False
        await saved_reply(send("messages", readable_history()), "messages")
        assert "Old" in json.dumps(bodies[-1])


@pytest.mark.asyncio
async def test_non_history_correction_survives_all_three_modes() -> None:
    def reply(bodies: list[JsonObject]) -> tuple[int, JsonValue]:
        if len(bodies) == 1:
            return 400, {
                "message": "Unsupported parameter: stream_options.include_usage"
            }
        if len(bodies) < 4:
            return 400, {"message": "Rejected"}
        return 200, events_for("chat")

    async with history_harness("chat", reply) as (send, bodies, _):
        await saved_reply(send("messages", readable_history()), "messages")
        assert len(bodies) == 4
        assert "Old" in json.dumps(bodies[1])
        assert "Old" not in json.dumps(bodies[2]) and "New" in json.dumps(bodies[2])
        assert "New" not in json.dumps(bodies[3])
        assert all(
            object_payload(b.get("stream_options", {})).get("include_usage")
            in (None, False)
            for b in bodies[1:]
        )
