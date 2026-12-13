"""Public API routes preserve parallel Chat calls with imperfect indexes."""

import json
from collections.abc import Mapping, Sequence

import httpx2
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from free_claude_code.application.response_collection import (
    WireProtocol,
    collect_response,
)
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic.sse import SSEEvent, parse_sse_text
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.history_replay import HistoryReplayError, tool_replay
from free_claude_code.core.json_types import JsonObject, JsonValue, load_json_value
from free_claude_code.providers.google_openai import GoogleOpenAIProvider
from free_claude_code.providers.vertex.client import _PROFILE as GOOGLE_PROFILE
from tests.api.support import create_test_app
from tests.api.test_hidden_stream_retries import delivered
from tests.api.test_tool_call_buffer_transports import _tools
from tests.providers.support import immediate_admission, make_provider_config
from tests.providers.test_chat_tool_identity import call
from tests.providers.test_history_transports import _harness, _saved_reply
from tests.providers.test_native_tool_arguments import tool_events
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_array,
    object_payload,
    response_object,
    string_payload,
)


def chat_chunk(delta: JsonObject, finish: str | None = None):
    return {
        "id": "chat_identity",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def google_compat_api_response(
    monkeypatch: pytest.MonkeyPatch,
    events: Sequence[Mapping[str, JsonValue]],
    wire: str,
    streaming: bool,
    *,
    max_attempts: int = 2,
):
    sent = []
    upstream = (
        "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        + "data: [DONE]\n\n"
    )

    def reply(request: httpx2.Request):
        sent.append(decode_object(request.content))
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=upstream
        )

    sdk = AsyncOpenAI(
        api_key="fixture",
        base_url="https://fixture.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    )

    def callback(**_: object):
        return sdk

    monkeypatch.setattr(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI", callback
    )
    provider = GoogleOpenAIProvider(
        make_provider_config(api_key="fixture", base_url="https://fixture.invalid/v1"),
        profile=GOOGLE_PROFILE,
        admission=immediate_admission(max_attempts=max_attempts),
    )
    app = create_test_app(
        Settings(MODEL="vertex/test-model", ENABLE_WEB_SERVER_TOOLS=False),
        providers={"vertex": provider},
    )
    schema = {"type": "object", "properties": {"path": {"type": "string"}}}
    if wire == "messages":
        body = {
            "model": "vertex/test-model",
            "max_tokens": 100,
            "stream": streaming,
            "messages": [{"role": "user", "content": "read both"}],
            "tools": [{"name": "read", "input_schema": schema}],
        }
    else:
        body = {
            "model": "vertex/test-model",
            "stream": True,
            "input": "read both",
            "tools": [{"type": "function", "name": "read", "parameters": schema}],
        }
    with TestClient(app) as client:
        response = client.post(f"/v1/{wire}", json=body)
    return response, sent


@pytest.mark.parametrize(
    "deltas,expected_ids",
    [
        (
            [
                [
                    call(first, "call_a", '{"path":"a"}'),
                    call(second, "call_b", '{"path":"b"}'),
                ]
            ],
            ("call_a", "call_b"),
        )
        for first, second in [(0, 1), (0, 0), (None, None), ("missing", "missing")]
    ]
    + [
        (
            [
                [call(None, "call_a", '{"path":"a"}')],
                [call(1, None, '{"path":"b"}')],
                [call(1, "call_b", "", name=None)],
            ],
            ("call_a", "call_b"),
        ),
        (
            [
                [call(0, None, '{"path":"a"}')],
                [call(None, "call_b", '{"path":"b"}')],
                [call(0, "call_a", "", name=None)],
            ],
            ("call_a", "call_b"),
        ),
        (
            [
                [
                    call(0, "call_a", '{"path":'),
                    call(0, None, '"a"}', name=None),
                    call(1, "call_b", '{"path":"b"}'),
                ]
            ],
            ("call_a", "call_b"),
        ),
    ],
    ids=[
        "distinct",
        "reused",
        "null",
        "missing",
        "late_id",
        "late_index",
        "same_chunk",
    ],
)
@pytest.mark.parametrize(
    "wire,streaming", [("messages", True), ("messages", False), ("responses", True)]
)
def test_google_compat_parallel_calls_reach_public_api(
    monkeypatch: pytest.MonkeyPatch,
    deltas: list[list[JsonObject]],
    expected_ids: tuple[str, ...],
    wire: str,
    streaming: bool,
) -> None:
    events = [chat_chunk({"tool_calls": calls}) for calls in deltas]
    events.append(chat_chunk({}, "tool_calls"))
    response, sent = google_compat_api_response(monkeypatch, events, wire, streaming)
    assert response.status_code == 200, response.text
    assert len(sent) == 1

    if not streaming:
        values = [
            (
                object_payload(item)["id"],
                object_payload(item)["name"],
                object_payload(item)["input"],
            )
            for item in array_payload(response_object(response)["content"])
            if object_payload(item)["type"] == "tool_use"
        ]
    elif wire == "messages":
        calls = {}
        events = parse_sse_text(response.text)
        assert events[-1].event == "message_stop"
        for event in events:
            data = event.data
            block = data.get("content_block", {})
            if object_payload(block).get("type") == "tool_use":
                calls[data["index"]] = {
                    "id": object_payload(block)["id"],
                    "name": object_payload(block)["name"],
                    "arguments": "",
                }
            if object_payload(data.get("delta", {})).get("type") == "input_json_delta":
                calls[data["index"]]["arguments"] += string_payload(
                    object_payload(data["delta"])["partial_json"]
                )
        values = [
            (item["id"], item["name"], load_json_value(item["arguments"]))
            for item in calls.values()
        ]
    else:
        events = parse_sse_text(response.text)
        assert events[-1].event == "response.completed"
        values = [
            (
                object_payload(item)["call_id"],
                object_payload(item)["name"],
                load_json_value(string_payload(object_payload(item)["arguments"])),
            )
            for item in array_payload(
                object_payload(events[-1].data["response"])["output"]
            )
            if object_payload(item)["type"] == "function_call"
        ]
    assert [(name, arguments) for _, name, arguments in values] == [
        ("read", {"path": "a"}),
        ("read", {"path": "b"}),
    ]
    assert len({tool_id for tool_id, _, _ in values}) == 2
    for (tool_id, _, _), expected_id in zip(values, expected_ids, strict=True):
        if expected_id is None:
            assert string_payload(tool_id).startswith("tool_")
        else:
            assert tool_id == expected_id


@pytest.mark.parametrize("anonymous", [True, False])
@pytest.mark.parametrize(
    "wire,streaming", [("messages", True), ("messages", False), ("responses", True)]
)
def test_google_compat_unresolvable_calls_cannot_complete(
    monkeypatch: pytest.MonkeyPatch, anonymous: bool, wire: str, streaming: bool
) -> None:
    if anonymous:
        events = [
            chat_chunk(
                {
                    "tool_calls": [
                        call(None, None, '{"path":"a"}'),
                        call(None, None, '{"path":"b"}'),
                    ]
                }
            )
        ]
    else:
        # Either call could own the index-only fragment. Both assignments
        # would produce valid JSON, so argument validation cannot decide.
        events = [
            chat_chunk(
                {
                    "tool_calls": [
                        call(0, "call_a", '{"path":"a'),
                        call(None, "call_b", '{"path":"b'),
                    ]
                }
            ),
            chat_chunk({"tool_calls": [call(0, None, "_part", name=None)]}),
            chat_chunk({"tool_calls": [call(0, "call_b", '"}', name=None)]}),
            chat_chunk({"tool_calls": [call(0, "call_a", '"}', name=None)]}),
        ]
    events.append(chat_chunk({}, "tool_calls"))
    response, sent = google_compat_api_response(
        monkeypatch, events, wire, streaming, max_attempts=1
    )
    assert len(sent) == 1
    if streaming:
        # Lifecycle metadata is immediate, while unfinished calls stay private.
        assert response.status_code == 200
        output = parse_sse_text(response.text)
        assert output[-1].event == (
            "error" if wire == "messages" else "response.failed"
        )
        assert "call_a" not in response.text and "call_b" not in response.text
    else:
        assert response.status_code == 502
        assert isinstance(response_object(response).get("error"), dict)


def completed_arguments(events: list[SSEEvent], wire: str):
    if wire == "messages":
        return "".join(
            string_payload(object_payload(event.data["delta"])["partial_json"])
            for event in events
            if object_payload(event.data.get("delta", {})).get("type")
            == "input_json_delta"
        )
    return "".join(
        string_payload(object_payload(event.data["item"])["arguments"])
        for event in events
        if event.event == "response.output_item.done"
        and object_payload(event.data["item"])["type"] == "function_call"
    )


@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize(
    "metadata", [[], "", False, "placeholder", {"google": {"thought_signature": "sig"}}]
)
def test_optional_metadata_does_not_prevent_tool_completion(
    monkeypatch: pytest.MonkeyPatch, wire: str, metadata: JsonValue
) -> None:
    arguments = '{"path":"out"}'
    tool = call(arguments=arguments)
    tool["extra_content"] = metadata
    response, sent = google_compat_api_response(
        monkeypatch,
        [chat_chunk({"tool_calls": [tool]}), chat_chunk({}, "tool_calls")],
        wire,
        streaming=True,
    )

    assert response.status_code == 200, response.text
    assert len(sent) == 1
    events = parse_sse_text(response.text)
    assert events[-1].event == (
        "message_stop" if wire == "messages" else "response.completed"
    )
    assert completed_arguments(events, wire) == arguments
    if wire == "messages":
        block = next(
            object_payload(event.data["content_block"])
            for event in events
            if event.event == "content_block_start"
            and object_payload(event.data["content_block"])["type"] == "tool_use"
        )
        if isinstance(metadata, dict):
            replay = tool_replay(block)
            assert replay is not None and replay.extra_content == metadata
            assert replay.call_id == block["id"]
            with pytest.raises(HistoryReplayError, match="does not match"):
                tool_replay({**block, "id": "other-tool"})
        else:
            assert "extra_content" not in block


def ambiguous_events(
    stop: str | None, *, incomplete: bool = False, fragment_index: int | None = 0
):
    events = [
        chat_chunk(
            {
                "tool_calls": [
                    call(
                        0,
                        "call_abandoned_a",
                        '{"path":' if incomplete else '{"path":"a"}',
                    ),
                    call(
                        0,
                        "call_abandoned_b",
                        '{"path":' if incomplete else '{"path":"b"}',
                    ),
                ]
            }
        )
    ]
    if stop == "before":
        events.append(chat_chunk({}, "tool_calls"))
    events.append(
        chat_chunk(
            {"tool_calls": [call(fragment_index, None, "uncertain", name=None)]},
            "tool_calls" if stop == "same" else None,
        )
    )
    return events


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize(
    "prefix", [None, "content", "reasoning_content", "reasoning_details"]
)
@pytest.mark.parametrize("stop", [None, "same", "before"])
@pytest.mark.parametrize("max_attempts", [1, 2])
@pytest.mark.parametrize("fragment_index", [0, None])
async def test_public_identity_failure_respects_delivery_stop_and_budget(
    monkeypatch: pytest.MonkeyPatch,
    wire: WireProtocol,
    prefix: str | None,
    stop: str | None,
    max_attempts: int,
    fragment_index: int | None,
) -> None:
    first = ambiguous_events(stop, fragment_index=fragment_index)
    if prefix:
        first.insert(
            0,
            chat_chunk(
                {
                    "reasoning_details": [
                        {
                            "type": "reasoning.text",
                            "text": "already visible",
                            "index": 0,
                        }
                    ]
                }
                if prefix == "reasoning_details"
                else {prefix: "already visible"}
            ),
        )
    async with _harness(
        "chat",
        lambda bodies: (
            200,
            first if len(bodies) == 1 else tool_events("chat", '{"path":"winning"}'),
        ),
        max_attempts=max_attempts,
    ) as (send, bodies, _):
        result = await delivered(
            send(wire, [{"role": "user", "content": "read"}], tools=_tools(wire)), wire
        )

    # Unsigned readable reasoning follows the same continuation policy as text.
    retry = False
    assert len(bodies) == (2 if retry else 1)
    assert ("call_abandoned" in result) == (stop == "before")
    events = parse_sse_text(result)
    visible_prefix = prefix is not None
    assert ("already visible" in result) == visible_prefix
    if retry:
        assert completed_arguments(events, wire) == '{"path":"winning"}'
        assert events[-1].event == (
            "message_stop" if wire == "messages" else "response.completed"
        )
        assert bodies[1]["tools"] == bodies[0]["tools"]
        if visible_prefix:
            assert "already visible" in str(bodies[1])
        else:
            assert bodies[0] == bodies[1]
    else:
        assert events[-1].event == (
            "error" if wire == "messages" else "response.failed"
        )
        assert "winning" not in result
        assert any(
            event.event
            in {"response.function_call_arguments.done", "response.output_item.done"}
            and (
                event.event != "response.output_item.done"
                or object_payload(event.data["item"])["type"] == "function_call"
            )
            for event in events
        ) == (stop == "before" and wire == "responses")


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("incomplete", [False, True])
@pytest.mark.parametrize("fragment_index", [0, None])
@pytest.mark.parametrize(
    "committed,stop,max_attempts",
    [
        (False, None, 2),
        (False, None, 1),
        (True, None, 2),
        (False, "same", 2),
        (False, "before", 2),
        (True, "same", 2),
    ],
)
async def test_private_identity_failure_never_salvages_or_repairs(
    monkeypatch: pytest.MonkeyPatch,
    wire: WireProtocol,
    incomplete: bool,
    committed: bool,
    stop: str | None,
    max_attempts: int,
    fragment_index: int | None,
) -> None:
    first = ambiguous_events(stop, incomplete=incomplete, fragment_index=fragment_index)
    async with _harness("chat", lambda _: (200, first), max_attempts=max_attempts) as (
        send,
        bodies,
        _,
    ):
        with pytest.raises(ExecutionFailure):
            await collect_response(
                send(wire, [{"role": "user", "content": "read"}], tools=_tools(wire)),
                protocol=wire,
            )
        assert len(bodies) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize(
    "indexes,ids",
    [
        ((0, 0), ("call_a", "call_b")),
        ((None, None), ("call_a", "call_b")),
        ((0, 1), ("reused", "reused")),
    ],
)
async def test_google_compat_metadata_replays_under_each_public_id(
    wire: WireProtocol, indexes: tuple[int | None, int | None], ids: tuple[str, ...]
) -> None:
    first = [
        chat_chunk(
            {
                "tool_calls": [
                    call(
                        indexes[0],
                        ids[0],
                        '{"path":"a"}',
                        metadata={"google": {"thought_signature": "sig-a"}},
                    ),
                    call(
                        indexes[1],
                        ids[1],
                        '{"path":"b"}',
                        metadata={"google": {"thought_signature": "sig-b"}},
                    ),
                ]
            }
        ),
        chat_chunk({}, "tool_calls"),
    ]

    def gemini():
        return GoogleOpenAIProvider(
            make_provider_config("fixture", "https://provider.invalid/v1"),
            profile=GOOGLE_PROFILE,
            admission=immediate_admission(max_attempts=2),
        )

    async with _harness(
        "chat",
        lambda bodies: (
            200,
            first if len(bodies) == 1 else [chat_chunk({"content": "done"}, "stop")],
        ),
        chat_provider_factory=gemini,
    ) as (send, bodies, _):
        saved = await _saved_reply(
            send(wire, [{"role": "user", "content": "read both"}], tools=_tools(wire)),
            wire,
        )
        if wire == "messages":
            calls = [
                item
                for item in object_array(saved[0]["content"])
                if item["type"] == "tool_use"
            ]
            public_ids = [item["id"] for item in calls]
            followup = [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": item["id"],
                            "name": item["name"],
                            "input": item["input"],
                        }
                        for item in calls
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": tool_id, "content": "ok"}
                        for tool_id in public_ids
                    ],
                },
            ]
        else:
            calls = [item for item in saved if item["type"] == "function_call"]
            public_ids = [item["call_id"] for item in calls]
            followup = [
                {
                    "type": "function_call",
                    "call_id": item["call_id"],
                    "name": item["name"],
                    "arguments": item["arguments"],
                }
                for item in calls
            ] + [
                {"type": "function_call_output", "call_id": tool_id, "output": "ok"}
                for tool_id in public_ids
            ]
        assert len(set(public_ids)) == 2
        await _saved_reply(send(wire, followup, tools=_tools(wire)), wire)
        replayed = next(
            object_array(row["tool_calls"])
            for row in object_array(bodies[1]["messages"])
            if row.get("tool_calls")
        )
    assert [(item["id"], item["extra_content"]) for item in replayed] == [
        (public_ids[0], {"google": {"thought_signature": "sig-a"}}),
        (public_ids[1], {"google": {"thought_signature": "sig-b"}}),
    ]


@pytest.mark.asyncio
async def test_messages_tool_signature_survives_client_replacement_only_for_issuer() -> (
    None
):
    first = [
        chat_chunk(
            {
                "tool_calls": [
                    call(
                        0,
                        "read_a",
                        '{"path":"a"}',
                        metadata={"google": {"thought_signature": "account-a-only"}},
                    )
                ]
            }
        ),
        chat_chunk({}, "tool_calls"),
    ]
    async with _harness("chat", lambda _: (200, first), key="a") as (send, _, _):
        saved = await _saved_reply(
            send(
                "messages",
                [{"role": "user", "content": "read"}],
                tools=_tools("messages"),
            ),
            "messages",
        )
    history = [
        *saved,
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "read_a",
                    "content": "the-result",
                }
            ],
        },
    ]
    before = json.dumps(history)
    for protocol, key in (("messages", "a"), ("chat", "b"), ("chat", "a")):
        async with _harness(protocol, key=key) as (next_turn, sent, _):
            await _saved_reply(
                next_turn("messages", history, tools=_tools("messages")), "messages"
            )
            assert len(sent) == 1
            wire = json.dumps(sent[0])
            assert ("account-a-only" in wire) == (protocol == "chat" and key == "a")
            assert "fcc:" not in wire and "the-result" in wire
    assert json.dumps(history) == before
