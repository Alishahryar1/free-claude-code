import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from typing import Literal, overload
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from httpx2 import Request, Response, Timeout
from openai.types.chat import ChatCompletionChunk

from free_claude_code.config.constants import (
    ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
    PROVIDER_MAX_ATTEMPTS_DEFAULT,
)
from free_claude_code.config.provider_catalog import NVIDIA_NIM_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.history_replay import (
    ReplayOrigin,
    ReplayRecord,
    encode_replay,
)
from free_claude_code.core.json_types import JsonObject, JsonValue, load_json_value
from free_claude_code.core.openai_responses.models import OpenAIResponsesRequest
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.nvidia_nim import NvidiaNimProvider
from free_claude_code.providers.nvidia_nim.client import (
    _PROFILE as NIM_PROFILE,
)
from free_claude_code.providers.nvidia_nim.client import (
    NvidiaNimChatBehavior,
)
from free_claude_code.providers.nvidia_nim.tool_schema import (
    NIM_TOOL_ARGUMENT_ALIASES_KEY,
)
from tests.provider_calls import provider_call
from tests.providers.request_factory import make_messages_request
from tests.providers.support import (
    REASONING_OFF,
    REASONING_ON,
    SDKStreamDouble,
    immediate_admission,
    make_provider_config,
    reasoning_for,
    sdk_chat_chunk,
)
from tests.providers.test_history_transports import _events_for, _harness, _saved_reply
from tests.providers.test_native_tool_arguments import tool_events
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_array,
    object_payload,
    string_payload,
)


def message(role: str, content: Sequence[Mapping[str, object]] | str):
    return {"role": role, "content": content}


def tool(name: str, description: str, input_schema: Mapping[str, JsonValue]):
    return {"name": name, "description": description, "input_schema": input_schema}


def block(**fields: object):
    return fields


def make_request(model: str = "test-model", **overrides: object):
    overrides.setdefault("stop_sequences", ["STOP"])
    return make_messages_request(model, **overrides)


def _alias_provider():
    return NvidiaNimProvider(
        make_provider_config(api_key="a", base_url="https://provider.invalid/v1"),
        admission=immediate_admission(max_attempts=4),
    )


@overload
def _alias_request(
    wire: Literal["messages"] = "messages", *, reasoning_history: bool = False
) -> MessagesRequest: ...


@overload
def _alias_request(
    wire: Literal["responses"], *, reasoning_history: bool = False
) -> OpenAIResponsesRequest: ...


def _alias_request(
    wire: Literal["messages", "responses"] = "messages",
    *,
    reasoning_history: bool = False,
) -> MessagesRequest | OpenAIResponsesRequest:
    schema = {
        "type": "object",
        "properties": {"pattern": {"type": "string"}, "type": {"type": "string"}},
        "required": ["pattern", "type"],
        "additionalProperties": False,
    }
    history = [{"role": "user", "content": "Search"}]
    if reasoning_history:
        carrier = encode_replay(
            ReplayRecord(
                ReplayOrigin(
                    "source", "chat", "https://source.invalid/v1", "a", "test"
                ),
                {
                    "reasoning_details": [
                        {
                            "type": "reasoning.text",
                            "text": "Need the tool.",
                            "index": 0,
                        }
                    ]
                },
            )
        )
        history = [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "Need the tool.",
                        "signature": carrier,
                    },
                    {
                        "type": "tool_use",
                        "name": "Grep",
                        "id": "prior",
                        "input": {"pattern": "needle", "type": "py"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "prior",
                        "content": "result",
                    },
                ],
            },
        ]
    if wire == "messages":
        return make_request(
            system=None,
            messages=history,
            tools=[tool("Grep", "Search file contents", schema)],
        )
    return OpenAIResponsesRequest.model_validate(
        {
            "model": "test-model",
            "input": history,
            "tools": [{"type": "function", "name": "Grep", "parameters": schema}],
        }
    )


def _alias_events():
    template = _events_for("chat")[0]
    return [
        {
            **template,
            "choices": [
                {"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": finish}
            ],
        }
        for call, finish in [
            (
                {
                    "index": 0,
                    "id": "call_grep",
                    "type": "function",
                    "function": {
                        "name": "Grep",
                        "arguments": '{"pattern":"needle","_fcc_arg_',
                    },
                },
                None,
            ),
            ({"index": 0, "function": {"arguments": 'type":"py"}'}}, "tool_calls"),
        ]
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "wire,correction",
    [
        ("messages", None),
        ("responses", None),
        ("messages", "chat_template"),
        ("messages", "reasoning_content"),
    ],
)
async def test_argument_aliases_survive_request_corrections(
    wire: Literal["messages", "responses"], correction: str | None
) -> None:
    request = _alias_request(wire, reasoning_history=correction == "reasoning_content")
    if correction == "chat_template":
        assert isinstance(request, MessagesRequest)
        request.extra_body = {"chat_template": "custom_template"}
    original = deepcopy(request.model_dump())

    def responder(bodies: list[JsonObject]):
        if len(bodies) == 1 and correction:
            return 400, {"message": f"Unsupported field: {correction}"}
        return 200, _alias_events()

    async with _harness("chat", responder, chat_provider_factory=_alias_provider) as (
        _,
        bodies,
        provider,
    ):
        reasoning = ReasoningPolicy.on(budget_tokens=4096)
        stream = (
            provider.stream_messages(
                request, provider_call(request.model, reasoning=reasoning)
            )
            if isinstance(request, MessagesRequest)
            else provider.stream_responses(
                request, provider_call(request.model, reasoning=reasoning)
            )
        )
        saved = await _saved_reply(stream, wire)
    if wire == "messages":
        call = next(
            block
            for block in object_array(saved[0]["content"])
            if block["type"] == "tool_use"
        )
        assert call["input"] == {"pattern": "needle", "type": "py"}
        assert call["id"] == "call_grep"
    else:
        call = next(item for item in saved if item["type"] == "function_call")
        assert json.loads(string_payload(call["arguments"])) == {
            "pattern": "needle",
            "type": "py",
        }
        assert call["call_id"] == "call_grep"
    assert len(bodies) == (2 if correction else 1)
    assert all(NIM_TOOL_ARGUMENT_ALIASES_KEY not in body for body in bodies)
    if correction == "reasoning_content":
        assert "reasoning_content" not in object_array(bodies[-1]["messages"])[0]
        assert "Need the tool." not in json.dumps(bodies[-1])
    assert request.model_dump() == original


@pytest.mark.asyncio
@pytest.mark.parametrize("early_sse", [False, True])
async def test_argument_aliases_survive_shared_history_correction(
    early_sse: bool,
) -> None:
    # Test adapter exercises the shared history path; native NIM disables details.
    def provider_factory():
        with patch(
            "free_claude_code.providers.nvidia_nim.client._PROFILE",
            replace(NIM_PROFILE, structured_reasoning_details=True),
        ):
            return _alias_provider()

    request = _alias_request()
    request.messages.insert(
        0,
        type(request.messages[0]).model_validate(
            {
                "role": "assistant",
                "content": [
                    {"type": "redacted_thinking", "data": "opaque-original"},
                ],
            }
        ),
    )

    def responder(bodies: list[JsonObject]):
        if len(bodies) == 1:
            error = {
                "code": "invalid_encrypted_content",
                "message": "The encrypted content could not be verified.",
            }
            return (200, [{"error": error}]) if early_sse else (400, error)
        return 200, _alias_events()

    async with _harness("chat", responder, chat_provider_factory=provider_factory) as (
        _,
        bodies,
        provider,
    ):
        saved = await _saved_reply(
            provider.stream_messages(request, provider_call(request.model)), "messages"
        )
    call = next(
        block
        for block in object_array(saved[0]["content"])
        if block["type"] == "tool_use"
    )
    assert call["input"] == {"pattern": "needle", "type": "py"}
    assert len(bodies) == 2
    assert "opaque-original" not in json.dumps(bodies[-1])
    assert all(NIM_TOOL_ARGUMENT_ALIASES_KEY not in body for body in bodies)


def _input_json_deltas(events: list[str]):
    deltas = []
    for event in events:
        if "event: content_block_delta" not in event:
            continue
        for line in event.splitlines():
            if not line.startswith("data: "):
                continue
            payload = decode_object(line[6:])
            delta = payload.get("delta", {})
            if object_payload(delta).get("type") == "input_json_delta":
                deltas.append(object_payload(delta).get("partial_json", ""))
    return deltas


def _tool_call_chunk(
    *,
    name: str | None,
    arguments: str,
    tool_id: str = "call_1",
    index: int = 0,
    finish_reason: str | None = None,
):
    mock_tc = MagicMock()
    mock_tc.index = index
    mock_tc.id = tool_id
    mock_tc.function = SimpleNamespace(name=name, arguments=arguments)

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content=None, reasoning_content="", tool_calls=[mock_tc]),
            finish_reason=finish_reason,
        )
    ]
    mock_chunk.usage = None
    return sdk_chat_chunk(mock_chunk)


def _content_chunk(
    content: str | None,
    *,
    finish_reason: str | None = None,
    reasoning_content: str | None = None,
):
    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content=content,
                reasoning_content=reasoning_content,
                tool_calls=None,
            ),
            finish_reason=finish_reason,
        )
    ]
    mock_chunk.usage = None
    return sdk_chat_chunk(mock_chunk)


def _make_bad_request_error(message: str) -> openai.BadRequestError:
    response = Response(
        status_code=400,
        request=Request("POST", f"{NVIDIA_NIM_DEFAULT_BASE}/chat/completions"),
    )
    body = {"error": {"message": message, "type": "BadRequestError", "code": 400}}
    return openai.BadRequestError(message, response=response, body=body)


def _make_internal_server_error(message: str) -> openai.InternalServerError:
    response = Response(
        status_code=500,
        request=Request("POST", f"{NVIDIA_NIM_DEFAULT_BASE}/chat/completions"),
    )
    body = {
        "error": {
            "message": message,
            "type": "internal_server_error",
            "code": 500,
        }
    }
    return openai.InternalServerError(message, response=response, body=body)


@pytest.mark.asyncio
async def test_init(provider_config: ProviderConfig) -> None:
    """Test provider initialization."""
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI"
    ) as mock_openai:
        provider = NvidiaNimProvider(
            provider_config,
            admission=immediate_admission(),
        )
        assert provider._api_key == "test_key"
        assert provider._base_url == "https://test.api.nvidia.com/v1"
        mock_openai.assert_called_once()


@pytest.mark.asyncio
async def test_init_uses_configurable_timeouts() -> None:
    """Test that provider passes configurable read/write/connect timeouts to client."""

    config = make_provider_config(
        api_key="test_key",
        base_url="https://test.api.nvidia.com/v1",
        http_read_timeout=600.0,
        http_write_timeout=15.0,
        http_connect_timeout=5.0,
    )
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI"
    ) as mock_openai:
        NvidiaNimProvider(config, admission=immediate_admission())
        call_kwargs = mock_openai.call_args.kwargs
        timeout: object = call_kwargs["timeout"]
        assert isinstance(timeout, Timeout)
        assert timeout.read == 600.0
        assert timeout.write == 15.0
        assert timeout.connect == 5.0


@pytest.mark.asyncio
async def test_build_request_body(provider_config: ProviderConfig) -> None:
    """Test request body construction."""
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    req = make_request()
    body = provider._chat._build_request_body(req, reasoning=reasoning_for(req))

    assert body["model"] == "test-model"
    assert body["temperature"] == 0.5
    assert len(array_payload(body["messages"])) == 2  # System + User
    assert object_payload(array_payload(body["messages"])[0])["role"] == "system"
    assert (
        object_payload(array_payload(body["messages"])[0])["content"] == "System prompt"
    )

    assert "extra_body" not in body
    assert body["reasoning_effort"] == "high"


def test_responses_request_uses_nim_chat_policy(
    provider_config: ProviderConfig,
) -> None:
    original_name = "mcp__responses__" + "x" * 80
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    request = OpenAIResponsesRequest.model_validate(
        {
            "model": "test-model",
            "input": "Hello",
            "max_output_tokens": ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS + 1,
            "top_p": 1.0,
            "parallel_tool_calls": False,
            "tools": [
                {
                    "type": "function",
                    "name": original_name,
                    "parameters": {
                        "type": "object",
                        "properties": {"type": {"type": "string"}},
                        "required": ["type"],
                    },
                }
            ],
        }
    )

    translated = provider._chat._build_responses_request_body(
        request, reasoning=REASONING_ON
    )

    body = translated.body
    tools = body["tools"]
    assert isinstance(tools, list)
    function = tools[0]["function"]
    assert isinstance(function, dict)
    wire_name = function["name"]
    assert wire_name == translated.tool_names.encode(original_name)
    assert wire_name != original_name
    assert body["max_tokens"] == ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
    assert body["top_p"] == 1.0
    assert body["parallel_tool_calls"] is False
    assert body[NIM_TOOL_ARGUMENT_ALIASES_KEY] == {
        original_name: {"_fcc_arg_type": "type"}
    }
    parameters = function["parameters"]
    assert isinstance(parameters, dict)
    assert parameters["properties"] == {"_fcc_arg_type": {"type": "string"}}
    assert "extra_body" not in body
    assert body["reasoning_effort"] == "high"


@pytest.mark.parametrize(
    ("requested", "expected"),
    [(None, ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS), (128, 128)],
)
def test_responses_request_omits_sampling_defaults(
    provider_config: ProviderConfig, requested: int | None, expected: int
) -> None:
    provider = NvidiaNimProvider(provider_config, admission=immediate_admission())
    request = OpenAIResponsesRequest(
        model="test-model",
        input="Hello",
        max_output_tokens=requested,
        tools=[
            {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
        ],
    )

    body = provider._chat._build_responses_request_body(
        request, reasoning=ReasoningPolicy.provider_default()
    ).body

    assert body["max_tokens"] == expected
    assert "temperature" not in body
    assert "top_p" not in body
    assert "parallel_tool_calls" not in body
    assert "extra_body" not in body


@pytest.mark.asyncio
async def test_reasoning_rejection_preserves_normal_output_allowance() -> None:
    request = _alias_request()
    request.max_tokens = 64
    original = deepcopy(request.model_dump())

    def responder(bodies: list[JsonObject]):
        if len(bodies) == 1:
            return 400, {"message": "Reasoning is mandatory and cannot be disabled."}
        return 200, _alias_events()

    async with _harness("chat", responder, chat_provider_factory=_alias_provider) as (
        _,
        bodies,
        provider,
    ):
        await _saved_reply(
            provider.stream_messages(
                request,
                provider_call(request.model, reasoning=ReasoningPolicy.prefer_off()),
            ),
            "messages",
        )

    assert len(bodies) == 2
    assert bodies[0]["reasoning_effort"] == "none"
    assert "reasoning_effort" not in bodies[1]
    assert all(
        body["max_tokens"] == ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS for body in bodies
    )
    assert request.model_dump() == original


@pytest.mark.asyncio
async def test_build_request_body_encodes_explicit_reasoning_off(
    provider_config: ProviderConfig,
) -> None:
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    req = make_request()
    body = provider._chat._build_request_body(req, reasoning=REASONING_OFF)

    extra = object_payload(body.get("extra_body", {}))
    assert body["reasoning_effort"] == "none"
    assert "chat_template_kwargs" not in extra
    assert "reasoning_budget" not in extra


@pytest.mark.asyncio
async def test_build_request_body_omits_reasoning_when_request_disables_thinking(
    provider_config: ProviderConfig,
) -> None:
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    req = make_request()
    assert req.thinking is not None
    req.thinking.enabled = False
    body = provider._chat._build_request_body(req)

    extra = object_payload(body.get("extra_body", {}))
    assert "chat_template_kwargs" not in extra
    assert "reasoning_budget" not in extra


def test_startup_and_build_request_issue_206_post_tool_text(
    nim_provider: NvidiaNimProvider,
) -> None:
    """Regression: assistant message with tool_use then text plus tool results (GitHub #206)."""
    tool_id = "toolu_issue_206"
    req = make_request(
        messages=[
            message("user", "Use echo once."),
            message(
                "assistant",
                [
                    block(
                        type="tool_use",
                        id=tool_id,
                        name="echo_smoke",
                        input={"value": "FCC_206"},
                    ),
                    block(
                        type="text",
                        text="Commentary after the tool row.",
                    ),
                ],
            ),
            message(
                "user",
                [
                    block(type="tool_result", tool_use_id=tool_id, content="FCC_206"),
                    block(type="text", text="What was echoed?"),
                ],
            ),
        ],
    )
    nim_provider.stream_messages(req, provider_call(req.model, reasoning=REASONING_OFF))
    body = nim_provider._chat._build_request_body(req, reasoning=REASONING_OFF)
    assert "messages" in body
    assert any(
        object_payload(m).get("role") == "tool" for m in array_payload(body["messages"])
    )


@pytest.mark.asyncio
async def test_stream_messages_text(nim_provider: NvidiaNimProvider) -> None:
    """Test streaming text response."""
    req = make_request()

    # Create mock chunks
    mock_chunk1 = MagicMock()
    mock_chunk1.choices = [
        MagicMock(
            delta=MagicMock(content="Hello", reasoning_content=""), finish_reason=None
        )
    ]
    mock_chunk1.usage = None

    mock_chunk2 = MagicMock()
    mock_chunk2.choices = [
        MagicMock(
            delta=MagicMock(content=" World", reasoning_content=""),
            finish_reason="stop",
        )
    ]
    mock_chunk2.usage = MagicMock(completion_tokens=10)

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk1)
        yield sdk_chat_chunk(mock_chunk2)

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for e in nim_provider.stream_messages(req, provider_call(req.model))
            for frame in e.frames
        ]

        assert len(events) > 0
        assert "event: message_start" in events[0]

        text_content = ""
        for e in events:
            if "event: content_block_delta" in e and '"text_delta"' in e:
                for line in e.splitlines():
                    if line.startswith("data: "):
                        data = decode_object(line[6:])
                        if "delta" in data and "text" in object_payload(data["delta"]):
                            text_content += string_payload(
                                object_payload(data["delta"])["text"]
                            )

        assert "Hello World" in text_content


@pytest.mark.asyncio
async def test_stream_messages_thinking_reasoning_content(
    nim_provider: NvidiaNimProvider,
) -> None:
    """Test streaming with native reasoning_content."""
    req = make_request()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content=None, reasoning_content="Thinking..."),
            finish_reason=None,
        )
    ]
    mock_chunk.usage = None
    stop_chunk = MagicMock()
    stop_chunk.choices = [
        MagicMock(
            delta=MagicMock(content=None, reasoning_content=None, tool_calls=None),
            finish_reason="stop",
        )
    ]
    stop_chunk.usage = None

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)
        yield sdk_chat_chunk(stop_chunk)

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for e in nim_provider.stream_messages(req, provider_call(req.model))
            for frame in e.frames
        ]

        # Check for thinking_delta
        found_thinking = False
        for e in events:
            if (
                "event: content_block_delta" in e
                and '"thinking_delta"' in e
                and "Thinking..." in e
            ):
                found_thinking = True
        assert found_thinking


@pytest.mark.asyncio
async def test_stream_messages_suppresses_thinking_when_disabled(
    provider_config: ProviderConfig,
) -> None:
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    req = make_request()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content="<think>secret</think>Answer", reasoning_content="Thinking..."
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = None

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for e in provider.stream_messages(
                req, provider_call(req.model, reasoning=REASONING_OFF)
            )
            for frame in e.frames
        ]

    event_text = "".join(events)
    assert "thinking_delta" not in event_text
    assert "Thinking..." not in event_text
    assert "secret" not in event_text
    assert "Answer" in event_text


def _make_bad_request_error(message: str) -> openai.BadRequestError:
    response = Response(status_code=400, request=Request("POST", "http://test"))
    body = {"error": {"message": message}}
    return openai.BadRequestError(message, response=response, body=body)


@pytest.mark.asyncio
async def test_stream_messages_retries_without_chat_template(
    provider_config: ProviderConfig,
) -> None:
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    req = make_request(
        model="mistralai/mixtral-8x7b-instruct-v0.1",
        extra_body={"chat_template": "custom_template"},
    )

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="OK", reasoning_content=""),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2)

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)

    first_error = _make_bad_request_error(
        "chat_template is not supported for Mistral tokenizers."
    )

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [first_error, SDKStreamDouble(mock_stream())]

        events = [
            frame
            async for e in provider.stream_messages(
                req, provider_call(req.model, reasoning=REASONING_ON)
            )
            for frame in e.frames
        ]

    assert mock_create.await_count == 2

    first_extra: JsonObject = mock_create.call_args_list[0].kwargs["extra_body"]
    second_extra: JsonObject = mock_create.call_args_list[1].kwargs.get(
        "extra_body", {}
    )

    assert first_extra["chat_template"] == "custom_template"
    assert "chat_template_kwargs" not in first_extra
    assert "reasoning_budget" not in first_extra

    assert "chat_template" not in second_extra
    assert "chat_template_kwargs" not in second_extra
    assert "reasoning_budget" not in second_extra

    event_text = "".join(events)
    assert "event: error" not in event_text
    assert "OK" in event_text


@pytest.mark.asyncio
async def test_stream_messages_retries_without_chat_template_kwargs_issue_993(
    provider_config: ProviderConfig,
) -> None:
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    req = make_request(
        model="mistralai/mistral-small-4-119b-2603",
        extra_body={"chat_template_kwargs": {"custom": "value"}},
    )

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="OK", reasoning_content=""),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2)

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)

    first_error = _make_bad_request_error(
        "chat_template is not supported for Mistral tokenizers."
    )

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [first_error, SDKStreamDouble(mock_stream())]

        events = [
            frame
            async for e in provider.stream_messages(
                req, provider_call(req.model, reasoning=REASONING_ON)
            )
            for frame in e.frames
        ]

    assert mock_create.await_count == 2

    first_extra: JsonObject = mock_create.call_args_list[0].kwargs["extra_body"]
    second_kwargs = mock_create.call_args_list[1].kwargs

    assert "chat_template" not in first_extra
    assert first_extra["chat_template_kwargs"] == {"custom": "value"}
    second_extra = second_kwargs.get("extra_body") or {}
    assert "chat_template" not in second_extra
    assert "chat_template_kwargs" not in second_extra

    event_text = "".join(events)
    assert "event: error" not in event_text
    assert "OK" in event_text


@pytest.mark.parametrize(
    "error_message",
    [
        "Invalid request",
        "reasoning_effort is not supported",
    ],
)
@pytest.mark.asyncio
async def test_stream_messages_retries_without_reasoning_effort_issue_2374(
    provider_config: ProviderConfig,
    error_message: str,
) -> None:
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    req = make_request(
        model="deepseek-ai/deepseek-v4.1-flash",
    )

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="OK", reasoning_content=""),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2)

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)

    first_error = _make_bad_request_error(error_message)

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [first_error, SDKStreamDouble(mock_stream())]

        events = [
            frame
            async for e in provider.stream_messages(
                req, reasoning=ReasoningPolicy(effort=ReasoningEffort.MEDIUM)
            )
            for frame in e.frames
        ]

    assert mock_create.await_count == 2

    first_body = mock_create.call_args_list[0].kwargs
    second_body = mock_create.call_args_list[1].kwargs

    assert first_body["reasoning_effort"] == "medium"
    assert "reasoning_effort" not in second_body

    event_text = "".join(events)
    assert "event: error" not in event_text
    assert "OK" in event_text


@pytest.mark.asyncio
async def test_stream_messages_consecutive_rejections_chat_template_then_reasoning(
    provider_config: ProviderConfig,
) -> None:
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    req = make_request(
        model="deepseek-ai/deepseek-v4.1-flash",
        extra_body={"chat_template": "custom_template"},
    )

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="OK", reasoning_content=""),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2)

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)

    first_error = _make_bad_request_error(
        "chat_template is not supported for Mistral tokenizers."
    )
    second_error = _make_bad_request_error("Invalid request")

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [
            first_error,
            second_error,
            SDKStreamDouble(mock_stream()),
        ]

        events = [
            frame
            async for e in provider.stream_messages(
                req, reasoning=ReasoningPolicy(effort=ReasoningEffort.MEDIUM)
            )
            for frame in e.frames
        ]

    assert mock_create.await_count == 3

    call0 = mock_create.call_args_list[0].kwargs
    call1 = mock_create.call_args_list[1].kwargs
    call2 = mock_create.call_args_list[2].kwargs

    extra0: object = call0.get("extra_body")
    assert isinstance(extra0, dict)
    assert extra0.get("chat_template") == "custom_template"
    assert call0.get("reasoning_effort") == "medium"

    extra1: object = call1.get("extra_body")
    extra1_dict = extra1 if isinstance(extra1, dict) else {}
    assert "chat_template" not in extra1_dict
    assert call1.get("reasoning_effort") == "medium"

    extra2: object = call2.get("extra_body")
    extra2_dict = extra2 if isinstance(extra2, dict) else {}
    assert "chat_template" not in extra2_dict
    assert "reasoning_effort" not in call2

    event_text = "".join(events)
    assert "event: error" not in event_text
    assert "OK" in event_text


@pytest.mark.asyncio
async def test_stream_messages_consecutive_rejections_reasoning_then_chat_template(
    provider_config: ProviderConfig,
) -> None:
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    req = make_request(
        model="deepseek-ai/deepseek-v4.1-flash",
        extra_body={"chat_template": "custom_template"},
    )

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="OK", reasoning_content=""),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2)

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)

    first_error = _make_bad_request_error("Invalid request")
    second_error = _make_bad_request_error(
        "chat_template is not supported for Mistral tokenizers."
    )

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [
            first_error,
            second_error,
            SDKStreamDouble(mock_stream()),
        ]

        events = [
            frame
            async for e in provider.stream_messages(
                req, reasoning=ReasoningPolicy(effort=ReasoningEffort.MEDIUM)
            )
            for frame in e.frames
        ]

    assert mock_create.await_count == 3

    call0 = mock_create.call_args_list[0].kwargs
    call1 = mock_create.call_args_list[1].kwargs
    call2 = mock_create.call_args_list[2].kwargs

    extra0: object = call0.get("extra_body")
    assert isinstance(extra0, dict)
    assert extra0.get("chat_template") == "custom_template"
    assert call0.get("reasoning_effort") == "medium"

    extra1: object = call1.get("extra_body")
    assert isinstance(extra1, dict)
    assert extra1.get("chat_template") == "custom_template"
    assert "reasoning_effort" not in call1

    extra2: object = call2.get("extra_body")
    extra2_dict = extra2 if isinstance(extra2, dict) else {}
    assert "chat_template" not in extra2_dict
    assert "reasoning_effort" not in call2

    event_text = "".join(events)
    assert "event: error" not in event_text
    assert "OK" in event_text


@pytest.mark.asyncio
async def test_stream_messages_strict_off_does_not_retry_when_none_rejected(
    provider_config: ProviderConfig,
) -> None:
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    req = make_request(model="deepseek-ai/deepseek-v4.1-flash")

    first_error = _make_bad_request_error("Invalid request")

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = first_error

        with pytest.raises(ExecutionFailure) as exc_info:
            [
                frame
                async for e in provider.stream_messages(
                    req, reasoning=ReasoningPolicy.off()
                )
                for frame in e.frames
            ]

    assert mock_create.await_count == 1
    assert "Invalid request sent to provider" in exc_info.value.message


@pytest.mark.asyncio
async def test_stream_messages_prefer_off_retries_when_none_rejected(
    provider_config: ProviderConfig,
) -> None:
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    req = make_request(model="deepseek-ai/deepseek-v4.1-flash")

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="OK", reasoning_content=""),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2)

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)

    first_error = _make_bad_request_error("Invalid request")

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [first_error, SDKStreamDouble(mock_stream())]

        events = [
            frame
            async for e in provider.stream_messages(
                req, reasoning=ReasoningPolicy.prefer_off()
            )
            for frame in e.frames
        ]

    assert mock_create.await_count == 2
    assert mock_create.call_args_list[0].kwargs["reasoning_effort"] == "none"
    assert "reasoning_effort" not in mock_create.call_args_list[1].kwargs

    event_text = "".join(events)
    assert "event: error" not in event_text
    assert "OK" in event_text


def test_reasoning_disable_rejected_requires_bad_request() -> None:
    behavior = NvidiaNimChatBehavior()
    bad_req = _make_bad_request_error("reasoning_effort is not supported")
    internal_err = _make_internal_server_error("reasoning_effort error")

    assert behavior.reasoning_disable_rejected(bad_req) is True
    assert behavior.reasoning_disable_rejected(internal_err) is False


def test_reasoning_disable_rejected_excludes_other_rejected_fields() -> None:
    behavior = NvidiaNimChatBehavior()
    template_err = _make_bad_request_error(
        "chat_template is not supported for Mistral tokenizers."
    )
    resp = Response(
        status_code=400,
        request=Request("POST", f"{NVIDIA_NIM_DEFAULT_BASE}/chat/completions"),
    )
    param_err = openai.BadRequestError(
        "Invalid parameter",
        response=resp,
        body={"error": {"message": "Invalid parameter", "param": "tools", "code": 400}},
    )
    opaque_err = _make_bad_request_error("Invalid request")

    assert behavior.reasoning_disable_rejected(template_err) is False
    assert behavior.reasoning_disable_rejected(param_err) is False
    assert behavior.reasoning_disable_rejected(opaque_err) is True


@pytest.mark.asyncio
async def test_stream_messages_prefer_off_does_not_strip_reasoning_on_chat_template_error(
    provider_config: ProviderConfig,
) -> None:
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    req = make_request(
        model="deepseek-ai/deepseek-v4.1-flash",
        extra_body={"chat_template": "custom_template"},
    )

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="OK", reasoning_content=""),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2)

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)

    template_error = _make_bad_request_error(
        "chat_template is not supported for Mistral tokenizers."
    )

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [template_error, SDKStreamDouble(mock_stream())]

        events = [
            frame
            async for e in provider.stream_messages(
                req, reasoning=ReasoningPolicy.prefer_off()
            )
            for frame in e.frames
        ]

    assert mock_create.await_count == 2
    assert mock_create.call_args_list[0].kwargs["reasoning_effort"] == "none"
    call0_extra: object = mock_create.call_args_list[0].kwargs.get("extra_body")
    assert isinstance(call0_extra, dict)
    assert call0_extra.get("chat_template") == "custom_template"

    assert mock_create.call_args_list[1].kwargs["reasoning_effort"] == "none"
    call1_extra: object = mock_create.call_args_list[1].kwargs.get("extra_body")
    call1_extra_dict = call1_extra if isinstance(call1_extra, dict) else {}
    assert "chat_template" not in call1_extra_dict

    event_text = "".join(events)
    assert "event: error" not in event_text
    assert "OK" in event_text


@pytest.mark.asyncio
async def test_stream_messages_prefer_off_does_not_strip_reasoning_on_server_error(
    provider_config: ProviderConfig,
) -> None:
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    req = make_request(model="deepseek-ai/deepseek-v4.1-flash")

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="OK", reasoning_content=""),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2)

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)

    server_error = _make_internal_server_error(
        "Internal server error regarding reasoning_effort"
    )

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [server_error, SDKStreamDouble(mock_stream())]

        events = [
            frame
            async for e in provider.stream_messages(
                req, reasoning=ReasoningPolicy.prefer_off()
            )
            for frame in e.frames
        ]

    assert mock_create.await_count == 2
    assert mock_create.call_args_list[0].kwargs["reasoning_effort"] == "none"
    assert mock_create.call_args_list[1].kwargs["reasoning_effort"] == "none"

    event_text = "".join(events)
    assert "event: error" not in event_text
    assert "OK" in event_text


@pytest.mark.asyncio
async def test_stream_messages_does_not_retry_unrelated_bad_request(
    provider_config: ProviderConfig,
) -> None:
    provider = NvidiaNimProvider(
        provider_config,
        admission=immediate_admission(),
    )
    req = make_request(model="mistralai/mixtral-8x7b-instruct-v0.1")

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = _make_bad_request_error("unrelated bad request")

        with pytest.raises(ExecutionFailure) as exc_info:
            [
                frame
                async for e in provider.stream_messages(req, provider_call(req.model))
                for frame in e.frames
            ]

    assert mock_create.await_count == 1
    assert "Invalid request sent to provider" in exc_info.value.message


@pytest.mark.asyncio
async def test_tool_call_stream(nim_provider: NvidiaNimProvider) -> None:
    """Test streaming tool calls."""
    req = make_request()

    # Mock tool call delta
    mock_tc = MagicMock()
    mock_tc.index = 0
    mock_tc.id = "call_1"
    mock_tc.function = SimpleNamespace(name="search", arguments='{"q": "test"}')

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content=None, reasoning_content="", tool_calls=[mock_tc]),
            finish_reason=None,
        )
    ]
    mock_chunk.usage = None

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)

        yield _content_chunk(None, finish_reason="tool_calls")

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for e in nim_provider.stream_messages(req, provider_call(req.model))
            for frame in e.frames
        ]

        starts = [
            e for e in events if "event: content_block_start" in e and '"tool_use"' in e
        ]
        assert len(starts) == 1
        assert "search" in starts[0]


def _read_tools(wire: Literal["messages", "responses"]):
    schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    }
    return (
        [{"type": "function", "name": "read", "parameters": schema}]
        if wire == "responses"
        else [tool("read", "Read a file", schema)]
    )


_MINIMAX_MARKUP = (
    ']<]minimax[>[<tool_call>]<]minimax[>[<invoke name="read">'
    "]<]minimax[>[<path>README.md]<]minimax[>[</path>"
    "]<]minimax[>[</invoke>]<]minimax[>[</tool_call>"
)


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize(
    "model,parts,with_tools,field",
    [
        (
            "minimaxai/minimax-m3.1-flash",
            ["Example: " + _MINIMAX_MARKUP],
            True,
            "content",
        ),
        (
            "nvidia/nemotron-3-ultra-550b-a55b",
            [_MINIMAX_MARKUP[:6], _MINIMAX_MARKUP[6:92], _MINIMAX_MARKUP[92:]],
            True,
            "content",
        ),
        (
            "minimaxai/minimax-m3.1-flash",
            ["The namespace is ]<]minimax[>[."],
            False,
            "content",
        ),
        (
            "nvidia/nemotron-3-ultra-550b-a55b",
            ["]<]minimax[>[<tool_call>"],
            False,
            "content",
        ),
        ("minimaxai/minimax-m3.1-flash", [_MINIMAX_MARKUP], True, "reasoning_content"),
    ],
)
async def test_minimax_markup_is_not_a_tool_call(
    wire: Literal["messages", "responses"],
    model: str,
    parts: list[str],
    with_tools: bool,
    field: str,
) -> None:
    template = _events_for("chat")[0]
    upstream = [
        {
            **template,
            "choices": [{"index": 0, "delta": {field: part}, "finish_reason": None}],
        }
        for part in parts
    ]
    upstream.append(
        {
            **template,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "content": "Visible answer." if field != "content" else ""
                    },
                    "finish_reason": "stop",
                }
            ],
        }
    )
    async with _harness(
        "chat", lambda _: (200, upstream), chat_provider_factory=_alias_provider
    ) as (send, bodies, _):
        saved = await _saved_reply(
            send(
                wire,
                [{"role": "user", "content": "Explain this syntax."}],
                model=model,
                tools=_read_tools(wire) if with_tools else None,
            ),
            wire,
        )
    assert len(bodies) == 1
    if wire == "messages":
        blocks = object_array(saved[0]["content"])
        assert not any(object_payload(block)["type"] == "tool_use" for block in blocks)
        reasoning = "".join(
            string_payload(block.get("thinking", "")) for block in blocks
        )
    else:
        assert not any(item["type"] == "function_call" for item in saved)
        blocks = [
            block
            for item in saved
            if item["type"] == "message"
            for block in object_array(item["content"])
        ]
        reasoning = "".join(
            string_payload(block["text"])
            for item in saved
            if item["type"] == "reasoning"
            for block in object_array(item.get("content", []))
        )
    text = "".join(string_payload(block.get("text", "")) for block in blocks)
    assert text == ("".join(parts) if field == "content" else "Visible answer.")
    if field == "reasoning_content":
        assert reasoning == "".join(parts)


@pytest.mark.asyncio
async def test_nim_normalization_preserves_reasoning_chunks(
    nim_provider: NvidiaNimProvider,
) -> None:
    chunks = [
        _content_chunk(None, reasoning_content=_MINIMAX_MARKUP[:20]),
        _content_chunk(
            None, reasoning_content=_MINIMAX_MARKUP[20:], finish_reason="stop"
        ),
    ]

    async def source():
        for chunk in chunks:
            yield chunk

    normalized = [
        chunk
        async for chunk in nim_provider._behavior.normalize_stream(
            source(), {"model": "minimaxai/minimax-m3.1-flash"}
        )
    ]

    def reasoning_text(chunk: ChatCompletionChunk) -> str:
        extra: dict[str, object] = chunk.choices[0].delta.model_extra or {}
        return string_payload(extra["reasoning_content"])

    assert "".join(reasoning_text(chunk) for chunk in normalized) == _MINIMAX_MARKUP
    assert all(chunk.choices[0].delta.tool_calls is None for chunk in normalized)


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_nim_structured_tool_arguments_are_preserved(
    wire: Literal["messages", "responses"],
) -> None:
    arguments = '{ "path": "README.md", "options": {"count": 2, "enabled": true}, "tags": ["a", "b"] }'
    async with _harness(
        "chat",
        lambda _: (200, tool_events("chat", arguments)),
        chat_provider_factory=_alias_provider,
    ) as (send, bodies, _):
        events = [
            frame
            async for event in send(
                wire,
                [{"role": "user", "content": "Read the file."}],
                model="minimaxai/minimax-m3.1-flash",
                tools=_read_tools(wire),
            )
            for frame in event.frames
        ]
    parsed = parse_sse_text("".join(events))
    assert len(bodies) == 1
    if wire == "messages":
        assert parsed[-1].event == "message_stop"
        assert "".join(_input_json_deltas(events)) == arguments
        call = next(
            event.data["content_block"]
            for event in parsed
            if object_payload(event.data.get("content_block", {})).get("type")
            == "tool_use"
        )
        assert (
            object_payload(call)["id"] == "call_probe"
            and object_payload(call)["name"] == "read"
        )
    else:
        assert parsed[-1].event == "response.completed"
        call = array_payload(object_payload(parsed[-1].data["response"])["output"])[0]
        assert (
            object_payload(call)["call_id"] == "call_probe"
            and object_payload(call)["name"] == "read"
        )
        assert object_payload(call)["arguments"] == arguments


@pytest.mark.asyncio
async def test_stream_messages_restores_aliased_tool_arguments(
    nim_provider: NvidiaNimProvider,
) -> None:
    """NIM-safe argument aliases are restored before Anthropic SSE emission."""
    req = make_request(
        tools=[
            tool(
                "Grep",
                "Search file contents",
                {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "-A": {"type": "number"},
                        "type": {"type": "string"},
                    },
                    "required": ["pattern"],
                },
            )
        ]
    )
    mock_chunk = _tool_call_chunk(
        name="Grep",
        arguments=json.dumps({"pattern": "needle", "-A": 2, "_fcc_arg_type": "py"}),
    )

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)

        yield _content_chunk(None, finish_reason="tool_calls")

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for e in nim_provider.stream_messages(req, provider_call(req.model))
            for frame in e.frames
        ]

    await_args = mock_create.await_args
    assert await_args is not None
    create_kwargs = await_args.kwargs
    assert NIM_TOOL_ARGUMENT_ALIASES_KEY not in create_kwargs
    tools: list[JsonObject] = create_kwargs["tools"]
    function = object_payload(tools[0]["function"])
    properties = object_payload(object_payload(function["parameters"])["properties"])
    assert "-A" in properties
    assert "type" not in properties
    assert "_fcc_arg_A" not in properties
    assert "_fcc_arg_type" in properties

    deltas = _input_json_deltas(events)
    assert len(deltas) == 1
    assert load_json_value(deltas[0]) == {"pattern": "needle", "-A": 2, "type": "py"}
    assert "_fcc_arg_type" not in deltas[0]


@pytest.mark.asyncio
async def test_stream_messages_buffers_chunked_aliased_tool_arguments(
    nim_provider: NvidiaNimProvider,
) -> None:
    """Chunked aliased args are emitted once as restored Claude Code args."""
    req = make_request(
        tools=[
            tool(
                "Grep",
                "Search file contents",
                {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "type": {"type": "string"},
                    },
                    "required": ["pattern"],
                },
            )
        ]
    )
    first_chunk = _tool_call_chunk(
        name="Grep",
        arguments='{"pattern": "needle", ',
        tool_id="call_chunked",
    )
    second_chunk = _tool_call_chunk(
        name=None,
        arguments='"_fcc_arg_type": "py"}',
        tool_id="call_chunked",
    )

    async def mock_stream():
        yield first_chunk
        yield second_chunk

        yield _content_chunk(None, finish_reason="tool_calls")

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for e in nim_provider.stream_messages(req, provider_call(req.model))
            for frame in e.frames
        ]

    deltas = _input_json_deltas(events)
    assert len(deltas) == 1
    assert load_json_value(deltas[0]) == {"pattern": "needle", "type": "py"}


@pytest.mark.asyncio
async def test_stream_messages_restores_nested_aliased_tool_arguments(
    nim_provider: NvidiaNimProvider,
) -> None:
    req = make_request(
        tools=[
            tool(
                "NotionLike",
                "Nested type schema",
                {
                    "type": "object",
                    "properties": {
                        "parent": {
                            "type": "object",
                            "properties": {
                                "type": {"type": "string"},
                                "id": {"type": "string"},
                            },
                            "required": ["type", "id"],
                        }
                    },
                    "required": ["parent"],
                },
            )
        ]
    )
    mock_chunk = _tool_call_chunk(
        name="NotionLike",
        arguments=json.dumps(
            {"parent": {"_fcc_arg_type": "page_id", "id": "page_123"}}
        ),
    )

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)

        yield _content_chunk(None, finish_reason="tool_calls")

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for e in nim_provider.stream_messages(req, provider_call(req.model))
            for frame in e.frames
        ]

    deltas = _input_json_deltas(events)
    assert len(deltas) == 1
    assert load_json_value(deltas[0]) == {
        "parent": {"type": "page_id", "id": "page_123"}
    }


@pytest.mark.asyncio
async def test_stream_messages_task_tool_preserves_background_true(
    nim_provider: NvidiaNimProvider,
) -> None:
    req = make_request(
        tools=[
            tool(
                "Task",
                "Run a subagent",
                {
                    "type": "object",
                    "properties": {
                        "description": {"type": "string"},
                        "prompt": {"type": "string"},
                        "run_in_background": {"type": "boolean"},
                    },
                    "required": ["description", "prompt"],
                },
            )
        ]
    )
    mock_chunk = _tool_call_chunk(
        name="Task",
        arguments=json.dumps(
            {
                "description": "Inspect",
                "prompt": "Read the marker",
                "run_in_background": True,
            }
        ),
        tool_id="call_task",
    )

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)

        yield _content_chunk(None, finish_reason="tool_calls")

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for e in nim_provider.stream_messages(req, provider_call(req.model))
            for frame in e.frames
        ]

    deltas = _input_json_deltas(events)
    assert len(deltas) == 1
    assert decode_object(deltas[0])["run_in_background"] is True


@pytest.mark.asyncio
async def test_stream_messages_retries_without_reasoning_content(
    nim_provider: NvidiaNimProvider,
) -> None:
    req = make_request(
        system=None,
        messages=[
            message(
                "assistant",
                [
                    block(type="thinking", thinking="Need the tool."),
                    block(
                        type="tool_use",
                        id="toolu_reasoning",
                        name="echo_smoke",
                        input={"value": "FCC_TOOL"},
                    ),
                ],
            ),
            message(
                "user",
                [
                    block(
                        type="tool_result",
                        tool_use_id="toolu_reasoning",
                        content="result",
                    )
                ],
            ),
        ],
    )

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="Recovered", reasoning_content=""),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5)

    async def mock_stream():
        yield sdk_chat_chunk(mock_chunk)

    error = _make_bad_request_error("Unsupported field: reasoning_content")

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [error, SDKStreamDouble(mock_stream())]

        events = [
            frame
            async for e in nim_provider.stream_messages(req, provider_call(req.model))
            for frame in e.frames
        ]

    assert mock_create.await_count == 2
    first_call = mock_create.await_args_list[0].kwargs
    second_call = mock_create.await_args_list[1].kwargs
    assert first_call["messages"][0]["reasoning_content"] == "Need the tool."
    assert "reasoning_content" not in second_call["messages"][0]
    assert "Need the tool." not in json.dumps(second_call)
    assert second_call["messages"][0]["tool_calls"][0]["id"] == "toolu_reasoning"
    assert any("Recovered" in event for event in events)
    assert any("message_stop" in event for event in events)


@pytest.mark.asyncio
async def test_stream_messages_bad_request_without_reasoning_budget_does_not_retry(
    nim_provider: NvidiaNimProvider,
) -> None:
    req = make_request()
    error = _make_bad_request_error("Unsupported field: top_k")

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = error

        with pytest.raises(ExecutionFailure) as exc_info:
            [
                frame
                async for e in nim_provider.stream_messages(
                    req, provider_call(req.model)
                )
                for frame in e.frames
            ]

    assert mock_create.await_count == 1
    assert "Invalid request sent to provider" in exc_info.value.message


@pytest.mark.asyncio
async def test_stream_messages_unrelated_internal_error_does_not_downgrade(
    nim_provider: NvidiaNimProvider,
) -> None:
    req = make_request()
    error = _make_internal_server_error("unrelated internal provider failure")

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = error

        with pytest.raises(ExecutionFailure) as exc_info:
            [
                frame
                async for e in nim_provider.stream_messages(
                    req, provider_call(req.model)
                )
                for frame in e.frames
            ]

    assert mock_create.await_count == PROVIDER_MAX_ATTEMPTS_DEFAULT
    assert all(
        call.kwargs == mock_create.await_args_list[0].kwargs
        for call in mock_create.await_args_list
    )
    assert "Provider API request failed" in exc_info.value.message


@pytest.mark.asyncio
async def test_stream_messages_internal_reasoning_content_error_does_not_downgrade(
    nim_provider: NvidiaNimProvider,
) -> None:
    req = make_request()
    error = _make_internal_server_error(
        "reasoning_content could not be processed by the upstream model"
    )

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = error

        with pytest.raises(ExecutionFailure) as exc_info:
            [
                frame
                async for e in nim_provider.stream_messages(
                    req, provider_call(req.model)
                )
                for frame in e.frames
            ]

    assert mock_create.await_count == PROVIDER_MAX_ATTEMPTS_DEFAULT
    assert all(
        call.kwargs == mock_create.await_args_list[0].kwargs
        for call in mock_create.await_args_list
    )
    assert "Provider API request failed" in exc_info.value.message
