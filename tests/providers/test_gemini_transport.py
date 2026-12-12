"""Direct Gemini ingress through the real upstream transport adapters."""

import json
from collections.abc import AsyncIterable, AsyncIterator
from copy import deepcopy

import httpx
import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.application.response_collection import collected_frames
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.gemini import GeminiRequest
from free_claude_code.core.gemini.replay import decode_bundle
from free_claude_code.core.gemini.response import GeminiResponseAccumulator
from free_claude_code.core.history_replay import readable_reasoning
from free_claude_code.core.json_types import JsonObject, load_json_value
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.anthropic_messages.transport import (
    AnthropicMessagesTransport,
)
from free_claude_code.providers.google_openai.provider import GoogleChatBehavior
from free_claude_code.providers.openai_chat import (
    OpenAIChatProvider,
    OpenAIChatTransport,
)
from free_claude_code.providers.openai_responses.transport import (
    OpenAIResponsesTransport,
)
from free_claude_code.providers.vertex.client import _PROFILE as GOOGLE_PROFILE
from tests.provider_calls import provider_call
from tests.providers.support import immediate_admission
from tests.providers.test_anthropic_messages_transport import (
    Endpoint,
)
from tests.providers.test_anthropic_messages_transport import (
    _events as messages_events,
)
from tests.providers.test_anthropic_messages_transport import (
    _sse as messages_sse,
)
from tests.providers.test_anthropic_messages_transport import (
    _transport as messages_transport,
)
from tests.providers.test_history_transports import _events_for, _harness
from tests.providers.test_native_tool_arguments import tool_events
from tests.providers.test_openai_chat_transport import _transport
from tests.providers.test_openai_responses_transport import (
    _sse as responses_sse,
)
from tests.providers.test_openai_responses_transport import (
    _transport as responses_transport,
)
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_array,
    object_payload,
    string_payload,
)


def gemini_request(**values: object):
    return GeminiRequest.model_validate(
        {"model": "model", "contents": [{"parts": [{"text": "hello"}]}], **values}
    )


def chat_response(
    deltas: list[JsonObject],
    *,
    finish: str | None = "stop",
    usage: JsonObject | None = None,
):
    chunks: list[JsonObject] = [
        {
            "id": "upstream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "model",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        for delta in deltas
    ]
    chunks.append(
        {
            "id": "upstream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            **({"usage": usage} if usage is not None else {}),
        }
    )
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        + "data: [DONE]\n\n",
    )


def gemini_stream(
    transport: AnthropicMessagesTransport
    | OpenAIChatProvider
    | OpenAIResponsesTransport,
    request: GeminiRequest,
    *,
    request_id: str,
) -> AsyncIterator[StreamOutput]:
    reasoning = ReasoningPolicy.provider_default()
    if isinstance(transport, AnthropicMessagesTransport):
        return transport.stream_gemini(
            request,
            provider_call("public", request_id=request_id, reasoning=reasoning),
            endpoint_context=Endpoint(),
        )
    return transport.stream_gemini(
        request,
        provider_call(
            "public", request_id=request_id, reasoning=reasoning, input_tokens=0
        ),
    )


async def collect_frames(stream: AsyncIterable[str | bytes | memoryview]):
    aggregate = GeminiResponseAccumulator()
    chunks: list[str] = []
    async for frame in stream:
        assert isinstance(frame, str)
        chunks.append(frame)
    for event in parse_sse_text("".join(chunks)):
        aggregate.feed(event.data)
    return aggregate.result(), chunks


async def collect(stream: AsyncIterator[StreamOutput]):
    return await collect_frames(collected_frames(stream, protocol="gemini"))


@pytest.mark.asyncio
async def test_chat_gemini_stream_preserves_text_identity_and_reported_usage() -> None:
    sent = []

    def reply(request: httpx2.Request):
        sent.append(decode_object(request.content))
        return chat_response(
            [{"content": "hello "}, {"content": "world"}],
            usage={
                "prompt_tokens": 4,
                "completion_tokens": 8,
                "total_tokens": 12,
                "completion_tokens_details": {"reasoning_tokens": 3},
            },
        )

    async with AsyncOpenAI(
        api_key="synthetic",
        base_url="https://provider.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    ) as client:
        value, chunks = await collect(
            _transport(client).stream_gemini(gemini_request(), provider_call("public"))
        )
    assert value["modelVersion"] == "public"
    assert value["candidates"][0]["content"]["parts"] == [{"text": "hello world"}]
    assert value["usageMetadata"] == {
        "promptTokenCount": 4,
        "candidatesTokenCount": 5,
        "thoughtsTokenCount": 3,
        "totalTokenCount": 12,
    }
    assert sent[0]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]}
    ]
    assert all("event:" not in chunk for chunk in chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ["{", "[]", "null"])
async def test_chat_gemini_never_releases_invalid_executable_arguments(
    arguments: str,
) -> None:
    def reply(request: object):
        return chat_response(
            [
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call-a",
                            "type": "function",
                            "function": {"name": "read", "arguments": arguments},
                        }
                    ]
                }
            ],
            finish="tool_calls",
        )

    async with AsyncOpenAI(
        api_key="synthetic",
        base_url="https://provider.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    ) as client:
        request = gemini_request(tools=[{"functionDeclarations": [{"name": "read"}]}])
        with pytest.raises(ExecutionFailure):
            async for chunk in _transport(client).stream_gemini(
                request, provider_call(request.model)
            ):
                assert "functionCall" not in "".join(chunk.frames)


@pytest.mark.asyncio
async def test_messages_gemini_text_and_native_thinking_replay() -> None:
    sent = []

    def reply(request: httpx.Request):
        sent.append(decode_object(request.content))
        events = messages_events()
        events[1:1] = [
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {"type": "thinking", "thinking": ""},
            },
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {"type": "thinking_delta", "thinking": "private thought"},
            },
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {"type": "signature_delta", "signature": "signed-native"},
            },
            {"type": "content_block_stop", "index": 2},
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=messages_sse(*events),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        value, _ = await collect(
            messages_transport(client).stream_gemini(
                gemini_request(), provider_call("public"), endpoint_context=Endpoint()
            )
        )
    parts = value["candidates"][0]["content"]["parts"]
    assert parts[0] == {"text": "hello"}
    assert not any(part.get("thought") for part in parts)
    bundle = decode_bundle(parts[-1]["thoughtSignature"])
    assert bundle is not None
    assert bundle.records[0].native == {
        "type": "thinking",
        "thinking": "private thought",
        "signature": "signed-native",
    }
    assert bundle.records[0].origin.protocol == "messages"
    assert sent[0]["max_tokens"] == 8192


@pytest.mark.asyncio
async def test_responses_gemini_text_complete_call_and_late_reasoning_replay() -> None:
    sent = []
    reasoning = {
        "id": "rs_one",
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "thought"}],
        "encrypted_content": "opaque",
    }
    message: JsonObject = {
        "id": "msg_one",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "answer", "annotations": []}],
    }
    call = {
        "id": "fc_one",
        "type": "function_call",
        "call_id": "call-one",
        "status": "completed",
        "name": "read",
        "arguments": '{"path":"a"}',
    }

    def reply(request: httpx2.Request):
        sent.append(decode_object(request.content))
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=responses_sse(
                {
                    "type": "response.output_text.delta",
                    "output_index": 1,
                    "content_index": 0,
                    "item_id": "msg_one",
                    "delta": "answer",
                    "sequence_number": 0,
                },
                {
                    "type": "response.output_item.done",
                    "output_index": 2,
                    "item": call,
                    "sequence_number": 1,
                },
                {
                    "type": "response.completed",
                    "response": {
                        "id": "upstream",
                        "status": "completed",
                        "output": [reasoning, message, call],
                        "usage": None,
                    },
                    "sequence_number": 2,
                },
            ),
        )

    async with AsyncOpenAI(
        api_key="synthetic",
        base_url="https://provider.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    ) as client:
        request = gemini_request(tools=[{"functionDeclarations": [{"name": "read"}]}])
        value, _ = await collect(
            responses_transport(client).stream_gemini(
                request,
                provider_call(
                    "public",
                    request_id="test",
                    reasoning=ReasoningPolicy.provider_default(),
                    input_tokens=20,
                ),
            )
        )
    parts = value["candidates"][0]["content"]["parts"]
    assert [part for part in parts if "text" in part] == [{"text": "answer"}]
    assert [part["functionCall"] for part in parts if "functionCall" in part] == [
        {"id": "call-one", "name": "read", "args": {"path": "a"}}
    ]
    bundle = decode_bundle(parts[-1]["thoughtSignature"])
    assert bundle is not None and bundle.records[0].native == reasoning
    assert "usageMetadata" not in value
    assert object_array(sent[0]["input"])[0]["role"] == "user"


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["response.completed", "response.incomplete"])
@pytest.mark.parametrize("visible", [False, True])
@pytest.mark.parametrize("first_only_at_terminal", [False, True])
async def test_responses_gemini_replay_uses_output_order_not_completion_order(
    terminal: str, visible: bool, first_only_at_terminal: bool
) -> None:
    first = {
        "type": "reasoning",
        "id": "rs_first",
        "summary": [{"type": "summary_text", "text": "Alpha"}],
        "encrypted_content": "cipher-first",
    }
    second = {
        "type": "reasoning",
        "id": "rs_second",
        "summary": [{"type": "summary_text", "text": "Beta"}],
        "encrypted_content": "cipher-second",
    }
    ordinary = {
        "type": "reasoning",
        "id": "rs_ordinary",
        "summary": [{"type": "summary_text", "text": "Independent"}],
    }
    response = deepcopy(object_payload(_events_for("responses")[-1]["response"]))
    response.update(output=[first, ordinary, second], usage=None)
    if terminal == "response.incomplete":
        response.update(
            status="incomplete", incomplete_details={"reason": "max_output_tokens"}
        )
    events: list[JsonObject] = [
        {"type": "response.output_item.done", "output_index": 2, "item": second},
        {"type": "response.output_item.done", "output_index": 1, "item": ordinary},
    ]
    if not first_only_at_terminal:
        events.append(
            {"type": "response.output_item.done", "output_index": 0, "item": first}
        )
    events.append({"type": terminal, "response": response})
    async with _harness("responses", lambda _: (200, events)) as (_, bodies, adapter):

        async def send(request: GeminiRequest):
            return await collect(
                adapter.stream_gemini(
                    request,
                    provider_call(
                        "public",
                        request_id="ordered-replay",
                        reasoning=ReasoningPolicy.provider_default(),
                        input_tokens=0,
                    ),
                )
            )

        value, _ = await send(
            gemini_request(
                generationConfig={"thinkingConfig": {"includeThoughts": visible}}
            )
        )
        content = value["candidates"][0]["content"]
        bundle = decode_bundle(content["parts"][-1]["thoughtSignature"])
        assert bundle is not None
        assert [record.native for record in bundle.records] == [first, second]
        if visible:
            assert (
                "".join(p.get("text", "") for p in content["parts"] if p.get("thought"))
                == "BetaIndependentAlpha"
            )
            assert bundle.protected_echo == ((1, 0, 4), (0, 15, 20))
        await send(
            gemini_request(
                contents=[content, {"role": "user", "parts": [{"text": "next"}]}]
            )
        )
    assert len(bodies) == 2
    native = [
        item
        for item in object_array(bodies[-1]["input"])
        if item.get("encrypted_content")
    ]
    # Without visible thoughts the bundle carries no echo positions, so the
    # original record order is the only order available to restore.
    assert native == ([second, first] if visible else [first, second])
    unsigned = [
        item
        for item in object_array(bodies[-1]["input"])
        if item.get("type") == "reasoning" and not item.get("encrypted_content")
    ]
    assert "".join(
        text for item in unsigned for text, _ in readable_reasoning(item)
    ) == ("Independent" if visible else "")
    reasoning = [
        item
        for item in object_array(bodies[-1]["input"])
        if item.get("type") == "reasoning"
    ]
    assert [item.get("encrypted_content") for item in reasoning] == (
        ["cipher-second", None, "cipher-first"]
        if visible
        else ["cipher-first", "cipher-second"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("visible", [False, True])
@pytest.mark.parametrize(
    "kind,breakdown,expected",
    [
        ("none", None, {"candidatesTokenCount": 20}),
        ("unsigned", None, {}),
        ("protected", None, {}),
        ("unsigned", 7, {"candidatesTokenCount": 13, "thoughtsTokenCount": 7}),
        ("protected", 0, {"candidatesTokenCount": 20, "thoughtsTokenCount": 0}),
    ],
)
async def test_responses_gemini_usage_accounts_for_terminal_only_reasoning(
    visible: bool, kind: str, breakdown: int | None, expected: JsonObject
) -> None:
    item = {
        "type": "reasoning",
        "id": "rs_terminal",
        "summary": [{"type": "summary_text", "text": "Think"}],
    }
    if kind == "protected":
        item["encrypted_content"] = "cipher"
    response = deepcopy(object_payload(_events_for("responses")[-1]["response"]))
    response.update(
        output=[] if kind == "none" else [item],
        usage={"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
    )
    if breakdown is not None:
        object_payload(response["usage"])["output_tokens_details"] = {
            "reasoning_tokens": breakdown
        }
    async with _harness(
        "responses",
        lambda _: (200, [{"type": "response.completed", "response": response}]),
    ) as (_, _, adapter):
        value, _ = await collect(
            adapter.stream_gemini(
                gemini_request(
                    generationConfig={"thinkingConfig": {"includeThoughts": visible}}
                ),
                provider_call(
                    "public",
                    request_id="terminal-usage",
                    reasoning=ReasoningPolicy.provider_default(),
                    input_tokens=0,
                ),
            )
        )
    assert value["usageMetadata"] == {
        "promptTokenCount": 10,
        "totalTokenCount": 30,
        **expected,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_call", [False, True])
@pytest.mark.parametrize("same_connection", [False, True])
async def test_google_replay_survives_client_replacement_and_preserves_edited_args(
    tool_call: bool, same_connection: bool
) -> None:
    sent = []
    opaque = {"google": {"thought_signature": "native-signed-bytes"}}

    def reply(request: httpx2.Request):
        sent.append(decode_object(request.content))
        if len(sent) > 1:
            return chat_response([{"content": "continued"}])
        if tool_call:
            return chat_response(
                [
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-original",
                                "type": "function",
                                "extra_content": opaque,
                                "function": {
                                    "name": "read",
                                    "arguments": '{"path":"original"}',
                                },
                            }
                        ]
                    }
                ],
                finish="tool_calls",
            )
        return chat_response([{"content": "answer", "extra_content": opaque}])

    async def execute(request: GeminiRequest, key: str):
        async with AsyncOpenAI(
            api_key=key,
            base_url="https://provider.invalid/v1",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
        ) as client:
            transport = OpenAIChatTransport(
                client=client,
                admission=immediate_admission(),
                behavior=GoogleChatBehavior(GOOGLE_PROFILE),
                read_timeout_s=2,
                log_raw_sse_events=False,
                log_api_error_tracebacks=False,
            )
            return (
                await collect(
                    transport.stream_gemini(request, provider_call(request.model))
                )
            )[0]

    tools = [{"functionDeclarations": [{"name": "read"}]}]
    value = await execute(gemini_request(tools=tools), "first-account")
    parts = value["candidates"][0]["content"]["parts"]
    # Real clients relocate a late signature to an earlier content part.
    signature = parts.pop()["thoughtSignature"]
    parts[0]["thoughtSignature"] = signature
    if tool_call:
        parts[0]["functionCall"]["args"] = {"path": "edited"}
        followup = {
            "role": "model",
            "parts": [
                {
                    "functionResponse": {
                        "id": parts[0]["functionCall"]["id"],
                        "name": "read",
                        "response": {"output": "result"},
                    }
                }
            ],
        }
    else:
        followup = {"role": "user", "parts": [{"text": "continue"}]}
    history = [
        {"role": "user", "parts": [{"text": "hello"}]},
        {"role": "model", "parts": parts},
        followup,
    ]
    await execute(
        gemini_request(tools=tools, contents=history),
        "first-account" if same_connection else "different-account",
    )
    assert any(
        object_payload(item)["role"] == "assistant"
        for item in array_payload(sent[1]["messages"])
    ), sent[1]
    assistant = next(
        item
        for item in array_payload(sent[1]["messages"])
        if object_payload(item)["role"] == "assistant"
    )
    target = (
        array_payload(object_payload(assistant)["tool_calls"])[0]
        if tool_call
        else assistant
    )
    if same_connection:
        assert object_payload(target)["extra_content"] == opaque
    else:
        assert "native-signed-bytes" not in json.dumps(sent[1])
    if tool_call:
        assert load_json_value(
            string_payload(
                object_payload(object_payload(target)["function"])["arguments"]
            )
        ) == {"path": "edited"}
    assert "fcc:history" not in json.dumps(sent[1])


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
@pytest.mark.parametrize(
    "arguments", ['{"path":42,"extra":null}', '{"path":', "[]", "null", '{"path":NaN}']
)
async def test_fragmented_tools_require_object_json_without_schema_coercion(
    protocol: str, arguments: str
) -> None:
    request = gemini_request(
        tools=[
            {
                "functionDeclarations": [
                    {
                        "name": "read",
                        "parametersJsonSchema": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                            "additionalProperties": False,
                        },
                    }
                ]
            }
        ]
    )
    chunks = []
    async with _harness(
        protocol, lambda _: (200, tool_events(protocol, arguments)), max_attempts=1
    ) as (_, bodies, transport):
        stream = gemini_stream(transport, request, request_id="fragmented")
        if arguments.startswith('{"path":42'):
            result, chunks = await collect(stream)
            calls = [
                part["functionCall"]
                for part in result["candidates"][0]["content"]["parts"]
                if "functionCall" in part
            ]
            assert calls == [
                {
                    "id": "call_probe",
                    "name": "read",
                    "args": {"path": 42, "extra": None},
                }
            ]
        else:
            with pytest.raises(ExecutionFailure):
                async for chunk in stream:
                    chunks.extend(chunk.frames)
            assert not any("functionCall" in chunk for chunk in chunks)
        assert len(bodies) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
async def test_unknown_upstream_function_is_rejected(protocol: str) -> None:
    async with _harness(
        protocol, lambda _: (200, tool_events(protocol, "{}")), max_attempts=1
    ) as (_, bodies, transport):
        with pytest.raises(ExecutionFailure, match="undeclared"):
            async for chunk in gemini_stream(
                transport, gemini_request(), request_id="unknown"
            ):
                assert "functionCall" not in "".join(chunk.frames)
        assert len(bodies) == 1
