"""Tests for the OrcaRouter OpenAI-chat gateway profile and catalog."""

from types import SimpleNamespace

import httpx2
import pytest

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import ORCAROUTER_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.support import (
    REASONING_DEFAULT,
    REASONING_OFF,
    REASONING_ON,
    assert_chat_client,
    immediate_admission,
    list_models_with_responses,
    list_standard_models,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
)
from tests.wire_payload import array_payload, object_payload

_MODEL = "deepseek/deepseek-v4-flash-free"


@pytest.fixture
def orcarouter_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "orcarouter",
        make_provider_config(
            api_key="test-orcarouter-key",
            base_url=ORCAROUTER_DEFAULT_BASE,
        ),
        admission=immediate_admission(provider_name="orcarouter", max_attempts=1),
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
    orcarouter_provider: OpenAIChatProvider,
) -> None:
    assert isinstance(orcarouter_provider, OpenAIChatProvider)
    assert orcarouter_provider.profile.provider_name == "ORCAROUTER"
    assert_chat_client(
        orcarouter_provider,
        api_key="test-orcarouter-key",
        base_url=ORCAROUTER_DEFAULT_BASE,
    )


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
    orcarouter_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: str | None,
) -> None:
    body = messages_chat_body(orcarouter_provider, _request(), reasoning=reasoning)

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
    orcarouter_provider: OpenAIChatProvider,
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

    body = messages_chat_body(orcarouter_provider, request)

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
        orcarouter_provider.profile.native_reasoning_delta(
            SimpleNamespace(reasoning_content="next thought")
        )[1]
        == "next thought"
    )


@pytest.mark.asyncio
async def test_model_catalog_extracts_bare_model_ids(
    orcarouter_provider: OpenAIChatProvider,
) -> None:
    model_infos = await list_standard_models(
        orcarouter_provider, {"data": [{"id": _MODEL}, {"id": "orcarouter/free"}]}
    )

    assert model_infos == frozenset(
        {ProviderModelInfo(_MODEL), ProviderModelInfo("orcarouter/free")}
    )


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
    orcarouter_provider: OpenAIChatProvider,
    payload: JsonObject,
    message: str,
) -> None:
    with pytest.raises(ModelListResponseError, match=message):
        await list_standard_models(orcarouter_provider, payload)


@pytest.mark.asyncio
async def test_model_catalog_uses_documented_url_and_bearer_auth() -> None:
    provider = profiled_provider(
        "orcarouter",
        make_provider_config(
            api_key="wire-orcarouter-key", base_url=ORCAROUTER_DEFAULT_BASE
        ),
    )
    response = httpx2.Response(200, json={"data": [{"id": _MODEL}]})

    model_infos = await list_models_with_responses(provider, response)

    assert model_infos == frozenset({ProviderModelInfo(_MODEL)})
    assert str(response.request.url) == "https://api.orcarouter.ai/v1/models"
    assert response.request.headers["authorization"] == "Bearer wire-orcarouter-key"


@pytest.mark.asyncio
async def test_lists_only_chat_completions_capable_models(
    orcarouter_provider: OpenAIChatProvider,
) -> None:
    model_infos = await list_standard_models(
        orcarouter_provider,
        {
            "data": [
                {
                    "id": "chat-model",
                    "supported_endpoint_types": ["openai", "anthropic"],
                },
                {"id": _MODEL, "supported_endpoint_types": None},
                {
                    "id": "google/gemini-embedding-001",
                    "supported_endpoint_types": ["embeddings"],
                },
                {
                    "id": "google/gemini-3-pro-image-preview",
                    "supported_endpoint_types": ["gemini"],
                },
                {
                    "id": "openai/gpt-4o-mini",
                    "supported_endpoint_types": ["openai"],
                },
            ]
        },
    )

    assert model_infos == frozenset(
        {
            ProviderModelInfo("chat-model"),
            ProviderModelInfo(_MODEL),
            ProviderModelInfo("openai/gpt-4o-mini"),
        }
    )
