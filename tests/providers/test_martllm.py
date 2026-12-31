"""Tests for the MartLLM OpenAI-chat gateway profile and catalog."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import MARTLLM_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.support import (
    REASONING_DEFAULT,
    REASONING_OFF,
    REASONING_ON,
    immediate_admission,
    make_provider_config,
    profiled_provider,
    reasoning_for,
)
from tests.wire_payload import array_payload, object_payload

_MODEL = "deepseek/deepseek-v4.1-flash"


@pytest.fixture
def martllm_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "martllm",
        make_provider_config(
            api_key="test-martllm-key",
            base_url=MARTLLM_DEFAULT_BASE,
        ),
        admission=immediate_admission(provider_name="martllm", max_attempts=1),
    )


def _request(**overrides: JsonValue) -> MessagesRequest:
    payload: JsonObject = {
        "model": _MODEL,
        "messages": [{"role": "user", "content": "Inspect the file."}],
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ],
    }
    payload.update(overrides)
    return MessagesRequest.model_validate(payload)


def test_constructs_standard_openai_chat_provider(
    martllm_provider: OpenAIChatProvider,
) -> None:
    assert isinstance(martllm_provider, OpenAIChatProvider)
    assert martllm_provider._provider_name == "MARTLLM"
    assert martllm_provider._api_key == "test-martllm-key"
    assert martllm_provider._base_url == MARTLLM_DEFAULT_BASE


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    [
        (REASONING_DEFAULT, None),
        (REASONING_OFF, None),
        (REASONING_ON, "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MINIMAL), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.LOW), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MEDIUM), "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.HIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.XHIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MAX), "high"),
    ],
)
def test_encodes_only_documented_reasoning_efforts(
    martllm_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: str | None,
) -> None:
    body = martllm_provider._chat._build_request_body(
        _request(),
        reasoning=reasoning,
    )

    assert body.get("reasoning_effort") == expected
    assert body["max_tokens"] == ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
    assert body["model"] == _MODEL
    assert (
        object_payload(object_payload(array_payload(body["tools"])[0])["function"])[
            "name"
        ]
        == "read_file"
    )
    assert "thinking" not in body
    assert "extra_body" not in body


def test_replays_reasoning_content_with_tool_history(
    martllm_provider: OpenAIChatProvider,
) -> None:
    request = _request(
        messages=[
            {"role": "user", "content": "Inspect the file."},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Read it first."},
                    {"type": "text", "text": "I will inspect it."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "read_file",
                        "input": {"path": "example.py"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": "print('hello')",
                    }
                ],
            },
        ]
    )

    body = martllm_provider._chat._build_request_body(
        request,
        reasoning=reasoning_for(request),
    )

    assert array_payload(body["messages"])[1] == {
        "role": "assistant",
        "content": "I will inspect it.",
        "reasoning_content": "Read it first.",
        "tool_calls": [
            {
                "id": "toolu_1",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": '{"path": "example.py"}',
                },
            }
        ],
    }
    assert array_payload(body["messages"])[2] == {
        "role": "tool",
        "tool_call_id": "toolu_1",
        "content": "print('hello')",
    }
    assert (
        martllm_provider._profile.native_reasoning_delta(
            SimpleNamespace(reasoning_content="next thought")
        )[1]
        == "next thought"
    )


@pytest.mark.asyncio
async def test_model_catalog_reads_limits_modalities_and_reasoning(
    monkeypatch: pytest.MonkeyPatch,
    martllm_provider: OpenAIChatProvider,
) -> None:
    mock_get = AsyncMock(
        return_value={
            "object": "list",
            "data": [
                {
                    "id": _MODEL,
                    "object": "model",
                    "type": "chat",
                    "endpoints": [
                        "/v1/chat/completions",
                        "/v1/messages",
                        "/v1/responses",
                    ],
                    "input_modalities": ["text", "image"],
                    "context_length": 1048576,
                    "max_output_tokens": 384000,
                    "supports_reasoning": True,
                    "available": True,
                },
                {
                    "id": "venice/uncensored",
                    "object": "model",
                    "type": "chat",
                    "endpoints": ["/v1/chat/completions"],
                    "input_modalities": ["text"],
                    "context_length": 32768,
                    "supports_reasoning": False,
                    "available": True,
                },
                {"id": "z-ai/glm-5.3-flash", "object": "model", "available": True},
            ],
        }
    )
    monkeypatch.setattr(martllm_provider._client, "get", mock_get)

    model_infos = await martllm_provider.list_model_infos()

    by_id = {info.model_id: info for info in model_infos}
    assert set(by_id) == {_MODEL, "venice/uncensored", "z-ai/glm-5.3-flash"}
    flash = by_id[_MODEL]
    assert flash.supports_thinking is True
    assert flash.input_modalities == frozenset(
        {ModelInputModality.TEXT, ModelInputModality.IMAGE}
    )
    assert flash.context_window_tokens == 1048576
    assert flash.max_output_tokens == 384000
    plain = by_id["venice/uncensored"]
    assert plain.supports_thinking is False
    assert plain.input_modalities == frozenset({ModelInputModality.TEXT})
    assert plain.context_window_tokens == 32768
    assert plain.max_output_tokens is None
    mock_get.assert_awaited_once_with(
        "/models",
        cast_to=object,
    )


@pytest.mark.asyncio
async def test_lists_only_available_chat_completions_models(
    monkeypatch: pytest.MonkeyPatch,
    martllm_provider: OpenAIChatProvider,
) -> None:
    monkeypatch.setattr(
        martllm_provider._client,
        "get",
        AsyncMock(
            return_value={
                "data": [
                    {
                        "id": _MODEL,
                        "endpoints": ["/v1/chat/completions"],
                        "available": True,
                    },
                    {
                        "id": "openai/whisper-1",
                        "endpoints": ["/v1/audio/transcriptions"],
                        "available": True,
                    },
                    {"id": "kimi/kimi-k2.6", "available": True},
                    {
                        "id": "quiverai/arrow-2",
                        "endpoints": ["/v1/chat/completions"],
                        "available": False,
                    },
                ]
            }
        ),
    )

    model_infos = await martllm_provider.list_model_infos()

    assert {info.model_id for info in model_infos} == {_MODEL, "kimi/kimi-k2.6"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"models": []}, "expected top-level data array"),
        ({"data": [{}]}, "include id"),
        ({"data": []}, "did not include any model ids"),
    ],
)
async def test_rejects_malformed_or_empty_catalog_atomically(
    monkeypatch: pytest.MonkeyPatch,
    martllm_provider: OpenAIChatProvider,
    payload: object,
    message: str,
) -> None:
    monkeypatch.setattr(
        martllm_provider._client, "get", AsyncMock(return_value=payload)
    )

    with pytest.raises(ModelListResponseError, match=message):
        await martllm_provider.list_model_infos()


@pytest.mark.asyncio
async def test_model_catalog_uses_documented_url_and_bearer_auth(
    martllm_provider: OpenAIChatProvider,
) -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json={"data": [{"id": _MODEL, "available": True}]})

    await martllm_provider._client.close()
    martllm_provider._client = AsyncOpenAI(
        api_key="wire-martllm-key",
        base_url=MARTLLM_DEFAULT_BASE,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    try:
        model_infos = await martllm_provider.list_model_infos()
    finally:
        await martllm_provider.cleanup()

    assert model_infos == frozenset({ProviderModelInfo(_MODEL)})
    assert len(requests) == 1
    assert str(requests[0].url) == "https://api.martllm.com/v1/models"
    assert requests[0].headers["authorization"] == "Bearer wire-martllm-key"


def test_reads_reasoning_delta_from_either_field(
    martllm_provider: OpenAIChatProvider,
) -> None:
    profile = martllm_provider._profile
    assert profile.native_reasoning_delta(
        SimpleNamespace(reasoning_content="from content", reasoning=None)
    ) == ("reasoning_content", "from content")
    assert profile.native_reasoning_delta(
        SimpleNamespace(reasoning_content=None, reasoning="from reasoning")
    ) == ("reasoning", "from reasoning")
