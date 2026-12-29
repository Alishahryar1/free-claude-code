"""All client protocols exercise native Gemini over HTTP, including replay."""

import json
from collections.abc import Callable, Mapping
from copy import deepcopy

import httpx
import pytest

from free_claude_code.config.provider_catalog import GEMINI_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.json_types import DecimalJsonValue, JsonObject, JsonValue
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.gemini import GeminiProvider
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.runtime.discovery import provider_query_failure_reason
from tests.provider_calls import provider_call
from tests.providers.gemini_support import (
    chat_ingress,
    collect_ingress,
    gemini_ingress,
    gemini_sse,
    ingress_request,
    messages_ingress,
)
from tests.providers.support import (
    immediate_admission,
    make_provider_config,
    stream_provider_request,
)
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_array,
    object_payload,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize(
    "encode_count", [int, str, float], ids=["integer", "quoted", "zero-fraction"]
)
async def test_translated_gemini_stream_accepts_compatible_token_counts(
    wire: str, encode_count: Callable[[int], int | str | float]
) -> None:
    counts = {
        "promptTokenCount": 12,
        "candidatesTokenCount": 3,
        "thoughtsTokenCount": 4,
        "cachedContentTokenCount": 2,
        "totalTokenCount": 19,
    }
    usage: JsonObject = {key: encode_count(value) for key, value in counts.items()}
    provider = GeminiProvider(
        make_provider_config(api_key="test-key", base_url=GEMINI_DEFAULT_BASE),
        admission=immediate_admission(max_attempts=1),
        transport=httpx.MockTransport(
            lambda request: gemini_sse([{"text": "answer"}], usage=usage)
        ),
    )
    try:
        stream = stream_provider_request(provider, wire, ingress_request(wire))
        frames = [frame async for chunk in stream for frame in chunk.frames]
    finally:
        await provider.cleanup()

    events = parse_sse_text("".join(frames))
    if wire == "messages":
        assert events[-1].event == "message_stop"
        reported = next(
            object_payload(event.data["usage"])
            for event in events
            if event.event == "message_delta"
        )
    else:
        assert events[-1].event == "response.completed"
        reported = object_payload(object_payload(events[-1].data["response"])["usage"])
        assert reported["input_tokens_details"] == {"cached_tokens": 2}
        assert reported["output_tokens_details"] == {"reasoning_tokens": 4}
        assert reported["total_tokens"] == 19
    assert reported["input_tokens"] == 12
    assert reported["output_tokens"] == 7


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses", "chat", "gemini"])
@pytest.mark.parametrize("interleaved", [False, True])
async def test_all_ingresses_use_native_gemini_and_replay_signed_parts(
    wire: str, interleaved: bool
) -> None:
    bodies = []
    parts = [
        {"text": "typed thought", "thought": True},
        {
            "text": "<thought>literal answer</thought>",
            "thoughtSignature": "c2lnbmF0dXJl",
        },
    ]

    if interleaved:
        parts.extend(
            [{"text": "a later thought", "thought": True}, {"text": "a later answer"}]
        )

    def reply(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1beta/models/test-model:streamGenerateContent"
        assert request.url.params["alt"] == "sse"
        assert request.headers["x-goog-api-key"] == "test-key"
        bodies.append(decode_object(request.content))
        return gemini_sse(parts)

    provider = GeminiProvider(
        make_provider_config(api_key="test-key", base_url=GEMINI_DEFAULT_BASE),
        admission=immediate_admission(),
        transport=httpx.MockTransport(reply),
    )
    try:
        first = await collect_ingress(
            wire,
            stream_provider_request(
                provider, wire, ingress_request(wire), response_model="public"
            ),
        )
        history: list[Mapping[str, DecimalJsonValue]]
        if wire == "messages":
            history = [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": first["content"]},
                {"role": "user", "content": "next"},
            ]
        elif wire == "responses":
            history = [
                {"role": "user", "content": "hello"},
                *object_array(first["output"]),
                {"role": "user", "content": "next"},
            ]
        elif wire == "chat":
            history = [
                {"role": "user", "content": "hello"},
                object_payload(object_array(first["choices"])[0]["message"]),
                {"role": "user", "content": "next"},
            ]
        else:
            history = [
                {"role": "user", "parts": [{"text": "hello"}]},
                object_payload(object_array(first["candidates"])[0]["content"]),
                {"role": "user", "parts": [{"text": "next"}]},
            ]
        original = deepcopy(history)
        await collect_ingress(
            wire,
            stream_provider_request(provider, wire, ingress_request(wire, history)),
        )
        assert history == original
        assert array_payload(bodies[1]["contents"])[1] == {
            "role": "model",
            "parts": parts,
        }
        assert "model" not in bodies[0]
        assert "literal answer" in str(first)
    finally:
        await provider.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses", "chat"])
@pytest.mark.parametrize("native_id", [None, "google-call"])
async def test_native_signed_tool_round_trip_keeps_original_parts_and_ids(
    wire: str, native_id: str | None
) -> None:
    parts = [
        {"text": "inspect the tool", "thought": True},
        {
            "functionCall": {
                "name": "lookup",
                "args": {"x": 7},
                **({"id": native_id} if native_id not in (None, "") else {}),
            },
            "thoughtSignature": "signed-call",
        },
        {"text": "", "thoughtSignature": "late-signature"},
    ]
    bodies = []

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(decode_object(request.content))
        return gemini_sse(parts if len(bodies) == 1 else [{"text": "complete"}])

    schema = {
        "type": "object",
        "properties": {"x": {"type": "integer"}},
        "required": ["x"],
    }
    function = {"name": "lookup", "parameters": schema}
    tools = (
        [{"name": "lookup", "input_schema": schema}]
        if wire == "messages"
        else [
            {"type": "function", "function": function}
            if wire == "chat"
            else {"type": "function", **function}
        ]
    )
    initial = ingress_request(wire)
    request = type(initial).model_validate(
        {**initial.model_dump(mode="json", exclude_unset=True), "tools": tools}
    )
    provider = GeminiProvider(
        make_provider_config(api_key="key", base_url=GEMINI_DEFAULT_BASE),
        admission=immediate_admission(),
        transport=httpx.MockTransport(reply),
    )
    try:
        first = await collect_ingress(
            wire, stream_provider_request(provider, wire, request)
        )
        if wire == "messages":
            call = next(
                block
                for block in object_array(first["content"])
                if block["type"] == "tool_use"
            )
            history = [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": first["content"]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": call["id"],
                            "content": "result",
                        }
                    ],
                },
            ]
        elif wire == "responses":
            call = next(
                item
                for item in object_array(first["output"])
                if item["type"] == "function_call"
            )
            history = [
                {"role": "user", "content": "hello"},
                *object_array(first["output"]),
                {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": "result",
                },
            ]
        else:
            message = object_payload(object_array(first["choices"])[0]["message"])
            call = object_array(message["tool_calls"])[0]
            history = [
                {"role": "user", "content": "hello"},
                message,
                {"role": "tool", "tool_call_id": call["id"], "content": "result"},
            ]
        next_request = type(request).model_validate(
            {
                **request.model_dump(mode="json", exclude_unset=True),
                "input" if wire == "responses" else "messages": history,
            }
        )
        await collect_ingress(
            wire, stream_provider_request(provider, wire, next_request)
        )
        assert array_payload(bodies[-1]["contents"])[1] == {
            "role": "model",
            "parts": parts,
        }
        result = object_array(object_array(bodies[-1]["contents"])[2]["parts"])[0][
            "functionResponse"
        ]
        assert object_payload(result).get("id") == native_id
        assert object_payload(result)["name"] == "lookup"
    finally:
        await provider.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model", ["models/gemini-2.5-pro", "models/gemini-3.5-flash-lite", "unknown-model"]
)
async def test_prefer_off_uses_normal_allowance_without_unavailable_disable_control(
    model: str,
) -> None:
    bodies = []

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(decode_object(request.content))
        return gemini_sse([{"text": "verdict"}])

    provider = GeminiProvider(
        make_provider_config(api_key="key", base_url=GEMINI_DEFAULT_BASE),
        admission=immediate_admission(),
        transport=httpx.MockTransport(reply),
    )
    try:
        await collect_ingress(
            "messages",
            provider.stream_messages(
                MessagesRequest(
                    model=model,
                    messages=[{"role": "user", "content": "classify"}],
                    max_tokens=64,
                ),
                provider_call(model, reasoning=ReasoningPolicy.prefer_off()),
            ),
        )
        assert len(bodies) == 1
        config = bodies[0]["generationConfig"]
        assert "maxOutputTokens" not in object_payload(config)
        assert "thinkingBudget" not in object_payload(
            object_payload(config)["thinkingConfig"]
        )
    finally:
        await provider.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses", "chat"])
async def test_explicit_off_hides_native_thoughts_but_keeps_signed_replay(
    wire: str,
) -> None:
    provider = GeminiProvider(
        make_provider_config(api_key="key", base_url=GEMINI_DEFAULT_BASE),
        admission=immediate_admission(),
        transport=httpx.MockTransport(
            lambda request: gemini_sse(
                [
                    {"text": "hidden thought", "thought": True},
                    {"text": "answer", "thoughtSignature": "sig"},
                ]
            )
        ),
    )
    try:
        result = await collect_ingress(
            wire,
            stream_provider_request(
                provider, wire, ingress_request(wire), reasoning=ReasoningPolicy.off()
            ),
        )
        assert "hidden thought" not in json.dumps(result)
        assert "fcc:history:" in json.dumps(result)
    finally:
        await provider.cleanup()


@pytest.mark.asyncio
async def test_explicit_off_rejection_does_not_relax_caller_control() -> None:
    from free_claude_code.core.failures import ExecutionFailure

    bodies = []

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(decode_object(request.content))
        return httpx.Response(
            400, json={"error": {"message": "Thinking cannot be disabled"}}
        )

    provider = GeminiProvider(
        make_provider_config(api_key="key", base_url=GEMINI_DEFAULT_BASE),
        admission=immediate_admission(),
        transport=httpx.MockTransport(reply),
    )
    try:
        with pytest.raises(ExecutionFailure):
            await collect_ingress(
                "messages",
                provider.stream_messages(
                    messages_ingress(),
                    provider_call("models/test-model", reasoning=ReasoningPolicy.off()),
                ),
            )
        assert len(bodies) == 1
        assert (
            object_payload(
                object_payload(bodies[0]["generationConfig"])["thinkingConfig"]
            )["thinkingBudget"]
            == 0
        )
    finally:
        await provider.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("input_limit", "output_limit", "expected_input", "expected_output"),
    [
        (1000, 100, 1000, 100),
        (1048576.0, 32768.0, 1048576, 32768),
        ("1.048576e6", "32768", 1048576, 32768),
        (1000.5, "100.00000000000000001", None, None),
        (True, "1e100", None, None),
    ],
)
async def test_native_model_discovery_follows_pages_and_keeps_native_names(
    input_limit: JsonValue,
    output_limit: JsonValue,
    expected_input: int | None,
    expected_output: int | None,
) -> None:
    urls = []

    def reply(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        assert request.headers["x-goog-api-key"] == "key"
        if request.url.params.get("pageToken") == "second":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/second",
                            "supportedGenerationMethods": ["generateContent"],
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "models/first",
                        "supportedGenerationMethods": ["generateContent"],
                        "thinking": True,
                        "inputTokenLimit": input_limit,
                        "outputTokenLimit": output_limit,
                    },
                    {
                        "name": "models/embedding",
                        "supportedGenerationMethods": ["embedContent"],
                    },
                ],
                "nextPageToken": "second",
            },
        )

    provider = GeminiProvider(
        make_provider_config(api_key="key", base_url=GEMINI_DEFAULT_BASE),
        admission=immediate_admission(),
        transport=httpx.MockTransport(reply),
    )
    try:
        models = {model.model_id: model for model in await provider.list_model_infos()}
        assert set(models) == {"models/first", "models/second"}
        assert models["models/first"].context_window_tokens == expected_input
        assert models["models/first"].max_output_tokens == expected_output
        assert models["models/second"].context_window_tokens is None
        assert models["models/second"].max_output_tokens is None
        assert len(urls) == 2
    finally:
        await provider.cleanup()


@pytest.mark.asyncio
async def test_native_model_discovery_rejects_an_error_on_a_later_page() -> None:
    requests: list[httpx.Request] = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        first_page = "pageToken" not in request.url.params
        model = {
            "name": "models/first" if first_page else "models/second",
            "supportedGenerationMethods": ["generateContent"],
        }
        if first_page:
            return httpx.Response(
                200, json={"models": [model], "error": None, "nextPageToken": "second"}
            )
        return httpx.Response(
            200, json={"models": [model], "error": {"message": "private details"}}
        )

    provider = GeminiProvider(
        make_provider_config(api_key="key", base_url=GEMINI_DEFAULT_BASE),
        admission=immediate_admission(),
        transport=httpx.MockTransport(reply),
    )
    try:
        with pytest.raises(ModelListResponseError) as caught:
            await provider.list_model_infos()
        assert str(caught.value) == "Gemini model discovery returned an invalid catalog"
        assert (
            provider_query_failure_reason(caught.value)
            == "The provider returned an invalid model list."
        )
        assert len(requests) == 2
        assert requests[1].url.params["pageToken"] == "second"
    finally:
        await provider.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reasoning", "expected"),
    [
        (
            ReasoningPolicy.on(effort=ReasoningEffort.HIGH),
            {"includeThoughts": True, "thinkingBudget": 2048},
        ),
        (
            ReasoningPolicy.on(budget_tokens=777),
            {"includeThoughts": True, "thinkingBudget": 777},
        ),
        (ReasoningPolicy.off(), {"includeThoughts": False, "thinkingBudget": 0}),
    ],
)
async def test_native_reasoning_uses_one_computation_control(
    reasoning: ReasoningPolicy, expected: JsonObject
) -> None:
    bodies: list[JsonObject] = []

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(decode_object(request.content))
        return gemini_sse([{"text": "answer"}])

    provider = GeminiProvider(
        make_provider_config(api_key="key", base_url=GEMINI_DEFAULT_BASE),
        admission=immediate_admission(),
        transport=httpx.MockTransport(reply),
    )
    try:
        await collect_ingress(
            "messages",
            provider.stream_messages(
                messages_ingress(),
                provider_call("models/test-model", reasoning=reasoning),
            ),
        )
        assert (
            object_payload(bodies[0]["generationConfig"])["thinkingConfig"] == expected
        )
    finally:
        await provider.cleanup()


@pytest.mark.asyncio
async def test_native_empty_signed_part_does_not_emit_empty_text_block() -> None:
    provider = GeminiProvider(
        make_provider_config(api_key="key", base_url=GEMINI_DEFAULT_BASE),
        admission=immediate_admission(),
        transport=httpx.MockTransport(
            lambda _: gemini_sse(
                [{"text": "answer"}, {"text": "", "thoughtSignature": "sig"}]
            )
        ),
    )
    try:
        events = parse_sse_text(
            "".join(
                [
                    frame
                    async for chunk in provider.stream_messages(
                        messages_ingress(), provider_call("models/test-model")
                    )
                    for frame in chunk.frames
                ]
            )
        )
    finally:
        await provider.cleanup()
    text_starts = [
        event.data
        for event in events
        if event.data.get("type") == "content_block_start"
        and object_payload(event.data.get("content_block", {})).get("type") == "text"
    ]
    assert len(text_starts) == 1
    stops = [
        event.data["index"]
        for event in events
        if event.data.get("type") == "content_block_stop"
    ]
    assert stops[-1] == text_starts[0]["index"]


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [400, 429, 503])
async def test_native_inband_error_preserves_retry_semantics_without_history_probes(
    code: int,
) -> None:
    from free_claude_code.core.failures import ExecutionFailure

    bodies = []

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(decode_object(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"data: {json.dumps({'error': {'code': code, 'message': 'provider failure'}})}\n\n",
        )

    provider = GeminiProvider(
        make_provider_config(api_key="key", base_url=GEMINI_DEFAULT_BASE),
        admission=immediate_admission(max_attempts=2),
        transport=httpx.MockTransport(reply),
    )
    try:
        with pytest.raises(ExecutionFailure) as caught:
            await collect_ingress(
                "chat",
                provider.stream_chat(
                    chat_ingress(
                        [
                            {
                                "role": "assistant",
                                "content": "old",
                                "reasoning_content": "thinking",
                            },
                            {"role": "user", "content": "next"},
                        ],
                    ),
                    provider_call("models/test-model"),
                ),
            )
        assert caught.value.status_code == code
        assert caught.value.retryable == (code in {429, 503})
        assert len(bodies) == (2 if code in {429, 503} else 1)
        assert all(body == bodies[0] for body in bodies)
    finally:
        await provider.cleanup()


@pytest.mark.asyncio
async def test_native_history_modes_share_attempt_budget_and_restore_source() -> None:
    bodies = []

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(decode_object(request.content))
        if len(bodies) < 3:
            return httpx.Response(
                400, json={"error": {"code": 400, "message": "Unsupported history"}}
            )
        return gemini_sse([{"text": "answer"}])

    provider = GeminiProvider(
        make_provider_config(api_key="key", base_url=GEMINI_DEFAULT_BASE),
        admission=immediate_admission(max_attempts=3),
        transport=httpx.MockTransport(reply),
    )
    history: list[JsonObject] = [
        {
            "role": "model",
            "parts": [{"text": "old thought", "thought": True}, {"text": "old answer"}],
        },
        {"role": "user", "parts": [{"text": "next"}]},
        {
            "role": "model",
            "parts": [
                {"text": "current thought", "thought": True},
                {"text": "current answer"},
            ],
        },
    ]
    original = deepcopy(history)
    try:
        await collect_ingress(
            "gemini",
            provider.stream_gemini(
                gemini_ingress(history), provider_call("models/test-model")
            ),
        )
    finally:
        await provider.cleanup()
    assert history == original
    thoughts = [
        [
            object_payload(part)["text"]
            for content in array_payload(body["contents"])
            for part in array_payload(object_payload(content)["parts"])
            if object_payload(part).get("thought") is True
        ]
        for body in bodies
    ]
    assert thoughts == [["old thought", "current thought"], ["current thought"], []]
