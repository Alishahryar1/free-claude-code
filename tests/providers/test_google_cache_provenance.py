"""Cached Google metadata is scoped to the credential used by each attempt."""

import asyncio
from dataclasses import replace
from typing import Never

import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.gemini import GeminiRequest
from free_claude_code.core.gemini.replay import decode_bundle
from free_claude_code.core.history_replay import ReplayOrigin
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.endpoint_types import HttpEndpoint
from free_claude_code.providers.google_openai.provider import GoogleChatBehavior
from free_claude_code.providers.google_openai.thought_signatures import (
    GOOGLE_SKIP_THOUGHT_SIGNATURE_VALIDATOR,
)
from free_claude_code.providers.history_replay import replay_origin
from free_claude_code.providers.openai_chat.transport import OpenAIChatTransport
from tests.provider_calls import provider_call
from tests.providers.gemini_support import (
    CALL,
    TOOLS,
    chat_response,
    collect,
    gemini_parts,
    gemini_request,
    transport,
    vertex_behavior,
)
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_array,
    object_payload,
    string_payload,
)


def history_request(
    wire: str, *, model: str = "model", replay: bool = False
) -> GeminiRequest | MessagesRequest | OpenAIResponsesRequest:
    if wire == "gemini":
        contents: list[JsonObject] = [{"role": "user", "parts": [{"text": "hello"}]}]
        if replay:
            contents += [
                {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"id": "call_a", "name": "read", "args": {}}}
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "id": "call_a",
                                "name": "read",
                                "response": {"ok": True},
                            }
                        }
                    ],
                },
            ]
        return gemini_request(model=model, contents=contents, tools=TOOLS)
    if wire == "messages":
        messages: list[JsonObject] = [{"role": "user", "content": "hello"}]
        if replay:
            messages += [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call_a",
                            "name": "read",
                            "input": {},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_a",
                            "content": "ok",
                        }
                    ],
                },
            ]
        return MessagesRequest.model_validate(
            {
                "model": model,
                "max_tokens": 64,
                "messages": messages,
                "tools": [{"name": "read", "input_schema": {"type": "object"}}],
            }
        )
    items = [{"role": "user", "content": "hello"}]
    if replay:
        items += [
            {
                "type": "function_call",
                "call_id": "call_a",
                "name": "read",
                "arguments": "{}",
            },
            {"type": "function_call_output", "call_id": "call_a", "output": "ok"},
        ]
    return OpenAIResponsesRequest.model_validate(
        {
            "model": model,
            "input": items,
            "tools": [
                {"type": "function", "name": "read", "parameters": {"type": "object"}}
            ],
        }
    )


async def consume(
    adapter: OpenAIChatTransport, wire: str, model: str = "model", replay: bool = False
) -> list[StreamOutput]:
    request = history_request(wire, model=model, replay=replay)
    if isinstance(request, MessagesRequest):
        stream = adapter.stream_messages(request, provider_call(request.model))
    elif isinstance(request, GeminiRequest):
        stream = adapter.stream_gemini(request, provider_call(request.model))
    else:
        assert isinstance(request, OpenAIResponsesRequest)
        stream = adapter.stream_responses(request, provider_call(request.model))
    return [event async for event in stream]


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses", "gemini"])
@pytest.mark.parametrize(
    "change", ["none", "model", "credential", "endpoint", "client"]
)
async def test_cache_restoration_uses_actual_connection_for_every_ingress(
    wire: str, change: str
) -> None:
    sent = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent.append(decode_object(request.content))
        return chat_response(
            [
                {
                    "tool_calls": [
                        {
                            **CALL,
                            "extra_content": {
                                "google": {"thought_signature": "source-signature"}
                            },
                        }
                    ]
                }
            ],
            finish="tool_calls",
        )

    async with AsyncOpenAI(
        api_key="source-key",
        base_url="https://source.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    ) as client:
        behavior = vertex_behavior()
        adapter = transport(client, behavior)
        await consume(adapter, wire)
        if change == "credential":
            client.api_key = "different-key"
        elif change == "endpoint":
            client.base_url = "https://different.invalid/v1"
        elif change == "client":
            adapter = transport(client.with_options(), behavior)
        await consume(
            adapter,
            wire,
            replay=True,
            model="changed" if change == "model" else "model",
        )
    call = array_payload(
        object_payload(
            next(
                m
                for m in array_payload(sent[1]["messages"])
                if bool(object_payload(m).get("tool_calls"))
            )
        )["tool_calls"]
    )[0]
    expected = (
        GOOGLE_SKIP_THOUGHT_SIGNATURE_VALIDATOR
        if change in {"credential", "endpoint"}
        else "source-signature"
    )
    assert (
        object_payload(object_payload(object_payload(call)["extra_content"])["google"])[
            "thought_signature"
        ]
        == expected
    )


@pytest.mark.asyncio
async def test_renewable_callback_is_resolved_once_per_attempt_and_pins_provenance() -> (
    None
):
    resolutions = 0
    sent = []

    async def credential() -> str:
        nonlocal resolutions
        resolutions += 1
        return f"synthetic-{resolutions}"

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent.append(request.headers["authorization"])
        return chat_response(
            [
                {
                    "tool_calls": [
                        {
                            **CALL,
                            "extra_content": {
                                "google": {"thought_signature": "signature"}
                            },
                        }
                    ]
                }
            ],
            finish="tool_calls",
        )

    async with AsyncOpenAI(
        api_key=credential,
        base_url="https://source.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    ) as client:
        behavior = vertex_behavior()
        adapter = transport(client, behavior, api_key_provider=credential)
        for index in range(1, 3):
            value, _ = await collect(
                adapter.stream_gemini(
                    gemini_request(tools=TOOLS), provider_call("model")
                )
            )
            bundle = decode_bundle(
                string_payload(gemini_parts(value)[-1]["thoughtSignature"])
            )
            assert bundle is not None
            expected = replay_origin(
                behavior.profile.provider_name,
                "chat",
                "model",
                client=client.with_options(api_key=f"synthetic-{index}"),
            )
            assert bundle.calls[0].origin == expected
            assert resolutions == index
            assert not client.is_closed()
    assert sent == ["Bearer synthetic-1", "Bearer synthetic-2"]


@pytest.mark.asyncio
async def test_endpoint_snapshot_precedes_renewable_callback() -> None:
    class Endpoint:
        async def endpoint(self, *, force_refresh: object = False) -> HttpEndpoint:
            return HttpEndpoint(
                "https://endpoint.invalid/v1", {}, "endpoint-key", "stable-account"
            )

    async def unexpected_callback() -> Never:
        raise AssertionError("explicit endpoint owns credentials")

    requests = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return chat_response([{"content": "answer"}])

    wire = httpx2.MockTransport(reply)
    async with AsyncOpenAI(
        api_key="base-key",
        base_url="https://base.invalid/v1",
        http_client=httpx2.AsyncClient(transport=wire),
    ) as client:
        adapter = transport(
            client,
            vertex_behavior(),
            api_key_provider=unexpected_callback,
            endpoint_transport=wire,
        )
        await collect(
            adapter.stream_gemini(
                gemini_request(), provider_call("model"), endpoint_context=Endpoint()
            )
        )
        assert not client.is_closed()
    assert requests[0].headers["authorization"] == "Bearer endpoint-key"
    assert requests[0].url.host == "endpoint.invalid"


def replay_metadata(
    behavior: GoogleChatBehavior, origin: ReplayOrigin, call_id: str
) -> JsonValue:
    body = behavior.prepare_history_body(
        {
            "messages": [
                {"role": "assistant", "tool_calls": [{"id": call_id}]},
                {"role": "user", "content": "Next turn"},
            ]
        },
        origin,
    )
    message = object_array(body["messages"])[0]
    return object_array(message["tool_calls"])[0].get("extra_content")


def test_global_cache_bound_and_native_metadata_precedence() -> None:
    behavior = vertex_behavior()
    source = ReplayOrigin(
        behavior.profile.provider_name, "chat", "endpoint", "account", "model"
    )
    for index in range(4097):
        behavior.record_tool_call_extra_content(
            str(index),
            {"google": {"thought_signature": str(index)}},
            origin=replace(source, connection=str(index % 2)),
        )
    origin = replace(source, connection="0")
    assert replay_metadata(behavior, origin, "0") is None
    assert replay_metadata(behavior, replace(source, connection="1"), "1") == {
        "google": {"thought_signature": "1"}
    }
    assert replay_metadata(behavior, origin, "4096") == {
        "google": {"thought_signature": "4096"}
    }
    explicit = {
        "id": "4096",
        "extra_content": {"google": {"thought_signature": "explicit"}},
    }
    body: JsonObject = {"messages": [{"role": "assistant", "tool_calls": [explicit]}]}
    _ = behavior.prepare_history_body(body, origin)
    assert explicit["extra_content"]["google"]["thought_signature"] == "explicit"


@pytest.mark.asyncio
async def test_concurrent_attempts_record_their_own_origin() -> None:
    barrier = asyncio.Event()
    arrivals = 0

    async def reply(request: httpx2.Request) -> httpx2.Response:
        nonlocal arrivals
        arrivals += 1
        if arrivals == 2:
            barrier.set()
        await barrier.wait()
        identity = request.headers["authorization"].removeprefix("Bearer ")
        return chat_response(
            [
                {
                    "tool_calls": [
                        {
                            **CALL,
                            "extra_content": {
                                "google": {"thought_signature": identity}
                            },
                        }
                    ]
                }
            ],
            finish="tool_calls",
        )

    behavior = vertex_behavior()
    wire = httpx2.MockTransport(reply)
    async with AsyncOpenAI(
        api_key="one",
        base_url="https://source.invalid/v1",
        http_client=httpx2.AsyncClient(transport=wire),
    ) as client:
        other = client.with_options(api_key="two")
        await asyncio.gather(
            consume(transport(client, behavior), "gemini"),
            consume(transport(other, behavior), "gemini"),
        )
        for selected, identity in ((client, "one"), (other, "two")):
            origin = replay_origin(
                behavior.profile.provider_name, "chat", "model", client=selected
            )
            assert replay_metadata(behavior, origin, "call_a") == {
                "google": {"thought_signature": identity}
            }


@pytest.mark.asyncio
async def test_buffered_recovery_metadata_uses_replacement_credentials() -> None:
    resolutions = 0
    requests = []

    async def credential() -> str:
        nonlocal resolutions
        resolutions += 1
        return f"key-{resolutions}"

    def reply(request: httpx2.Request) -> httpx2.Response:
        requests.append(request.headers["authorization"])
        if len(requests) == 1:
            return chat_response(
                [
                    {"reasoning_content": "original thought"},
                    {"content": "visible " * 10000},
                ],
                finish=None,
            )
        return chat_response(
            [
                {"reasoning_content": "replacement thought"},
                {
                    "tool_calls": [
                        {
                            **CALL,
                            "extra_content": {
                                "google": {"thought_signature": "recovered-signature"}
                            },
                        }
                    ]
                },
            ],
            finish="tool_calls",
        )

    async with AsyncOpenAI(
        api_key=credential,
        base_url="https://source.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    ) as client:
        behavior = vertex_behavior()
        adapter = transport(client, behavior, api_key_provider=credential)
        value, _ = await collect(
            adapter.stream_gemini(gemini_request(tools=TOOLS), provider_call("model"))
        )
        bundle = decode_bundle(
            string_payload(gemini_parts(value)[-1]["thoughtSignature"])
        )
        assert bundle is not None
        source = replay_origin(
            behavior.profile.provider_name,
            "chat",
            "model",
            client=client.with_options(api_key="key-1"),
        )
        replacement = replay_origin(
            behavior.profile.provider_name,
            "chat",
            "model",
            client=client.with_options(api_key="key-2"),
        )
        assert requests == ["Bearer key-1", "Bearer key-2"]
        assert bundle.records == ()
        assert bundle.calls[0].origin == replacement
        call_id = bundle.calls[0].call_id
        assert replay_metadata(behavior, replacement, call_id) == {
            "google": {"thought_signature": "recovered-signature"}
        }
        assert replay_metadata(behavior, source, call_id) is None
