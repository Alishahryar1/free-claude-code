"""Tests for the Nodecode OpenAI-chat provider profile and catalog."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import NODECODE_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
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

_MODEL = "nodecode-cyber-v1"


@pytest.fixture
def nodecode_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "nodecode",
        make_provider_config(
            api_key="sk-nc-test-key",
            base_url=NODECODE_DEFAULT_BASE,
        ),
        admission=immediate_admission(provider_name="nodecode", max_attempts=1),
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
    nodecode_provider: OpenAIChatProvider,
) -> None:
    assert isinstance(nodecode_provider, OpenAIChatProvider)
    assert nodecode_provider._provider_name == "NODECODE"
    assert nodecode_provider._api_key == "sk-nc-test-key"
    assert nodecode_provider._base_url == NODECODE_DEFAULT_BASE


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    [
        (REASONING_DEFAULT, None),
        (REASONING_OFF, "none"),
        (REASONING_ON, "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MINIMAL), "minimal"),
        (ReasoningPolicy.on(effort=ReasoningEffort.LOW), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MEDIUM), "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.HIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.XHIGH), "xhigh"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MAX), "max"),
    ],
)
def test_encodes_documented_reasoning_efforts(
    nodecode_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: str | None,
) -> None:
    body = nodecode_provider._chat._build_request_body(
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


def test_replays_reasoning_with_tool_history_and_reads_reasoning_deltas(
    nodecode_provider: OpenAIChatProvider,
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

    body = nodecode_provider._chat._build_request_body(
        request,
        reasoning=reasoning_for(request),
    )

    assert array_payload(body["messages"])[1] == {
        "role": "assistant",
        "content": "I will inspect it.",
        "reasoning": "Read it first.",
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
    assert nodecode_provider._profile.native_reasoning_delta(
        SimpleNamespace(reasoning="next thought")
    ) == ("reasoning", "next thought")
    assert nodecode_provider._profile.native_reasoning_delta(
        SimpleNamespace(reasoning_content="fallback thought")
    ) == ("reasoning_content", "fallback thought")


@pytest.mark.asyncio
async def test_model_catalog_filters_to_chat_models_and_extracts_token_limits(
    monkeypatch: pytest.MonkeyPatch,
    nodecode_provider: OpenAIChatProvider,
) -> None:
    mock_get = AsyncMock(
        return_value={
            "object": "list",
            "data": [
                {
                    "id": _MODEL,
                    "kind": "chat",
                    "context_length": 1_048_576,
                    "max_output_tokens": 131_072,
                },
                {
                    "id": "nodecode-decide-v1",
                    "kind": "chat",
                    "context_length": 32_768,
                    "max_output_tokens": 8_192,
                },
                {
                    "id": "nodecode-image-v1",
                    "kind": "image",
                    "context_length": None,
                    "max_output_tokens": None,
                },
            ],
        }
    )
    monkeypatch.setattr(nodecode_provider._client, "get", mock_get)

    model_infos = await nodecode_provider.list_model_infos()

    assert model_infos == frozenset(
        {
            ProviderModelInfo(
                _MODEL,
                context_window_tokens=1_048_576,
                max_output_tokens=131_072,
            ),
            ProviderModelInfo(
                "nodecode-decide-v1",
                context_window_tokens=32_768,
                max_output_tokens=8_192,
            ),
        }
    )
    mock_get.assert_awaited_once_with(
        "/models",
        cast_to=object,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"models": []}, "expected top-level data array"),
        ({"data": [{}]}, "include id"),
        ({"data": [{"id": _MODEL}]}, "include kind as str"),
        (
            {"data": [{"id": "nodecode-image-v1", "kind": "image"}]},
            "did not include any model ids",
        ),
        ({"data": []}, "did not include any model ids"),
    ],
)
async def test_rejects_malformed_or_empty_catalog_atomically(
    monkeypatch: pytest.MonkeyPatch,
    nodecode_provider: OpenAIChatProvider,
    payload: object,
    message: str,
) -> None:
    monkeypatch.setattr(
        nodecode_provider._client, "get", AsyncMock(return_value=payload)
    )

    with pytest.raises(ModelListResponseError, match=message):
        await nodecode_provider.list_model_infos()


@pytest.mark.asyncio
async def test_model_catalog_uses_documented_url_and_bearer_auth(
    nodecode_provider: OpenAIChatProvider,
) -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "id": _MODEL,
                        "kind": "chat",
                        "context_length": 1_048_576,
                        "max_output_tokens": 131_072,
                    }
                ],
            },
        )

    await nodecode_provider._client.close()
    nodecode_provider._client = AsyncOpenAI(
        api_key="sk-nc-wire-key",
        base_url=NODECODE_DEFAULT_BASE,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    try:
        model_infos = await nodecode_provider.list_model_infos()
    finally:
        await nodecode_provider.cleanup()

    assert model_infos == frozenset(
        {
            ProviderModelInfo(
                _MODEL,
                context_window_tokens=1_048_576,
                max_output_tokens=131_072,
            )
        }
    )
    assert len(requests) == 1
    assert str(requests[0].url) == "https://api.nodecode.ai/v1/models"
    assert requests[0].headers["authorization"] == "Bearer sk-nc-wire-key"
