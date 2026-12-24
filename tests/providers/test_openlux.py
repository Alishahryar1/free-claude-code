"""Tests for the OpenLux OpenAI-chat provider profile."""

import httpx2
import pytest

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import OPENLUX_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.support import (
    assert_chat_client,
    immediate_admission,
    list_models_with_responses,
    list_standard_models,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
)
from tests.wire_payload import array_payload, object_payload

_MODEL = "deepseek-v4.1-flash"


@pytest.fixture
def openlux_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "openlux",
        make_provider_config(
            api_key="test-openlux-key",
            base_url=OPENLUX_DEFAULT_BASE,
        ),
        admission=immediate_admission(provider_name="openlux", max_attempts=1),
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
    openlux_provider: OpenAIChatProvider,
) -> None:
    assert isinstance(openlux_provider, OpenAIChatProvider)
    assert openlux_provider.profile.provider_name == "OPENLUX"
    assert_chat_client(
        openlux_provider, api_key="test-openlux-key", base_url=OPENLUX_DEFAULT_BASE
    )


def test_default_reasoning_omits_effort_and_keeps_standard_fields(
    openlux_provider: OpenAIChatProvider,
) -> None:
    body = messages_chat_body(
        openlux_provider, _request(), reasoning=ReasoningPolicy.provider_default()
    )

    assert body["max_tokens"] == ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
    assert body["model"] == _MODEL
    assert (
        object_payload(object_payload(array_payload(body["tools"])[0])["function"])[
            "name"
        ]
        == "read_file"
    )
    assert "reasoning" not in body
    assert "reasoning_effort" not in body
    assert "thinking" not in body
    assert "extra_body" not in body


def test_off_reasoning_sends_none_effort(
    openlux_provider: OpenAIChatProvider,
) -> None:
    body = messages_chat_body(
        openlux_provider, _request(), reasoning=ReasoningPolicy.off()
    )

    assert body["reasoning_effort"] == "none"
    assert "reasoning" not in body
    assert "thinking" not in body
    assert "extra_body" not in body


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    (
        (ReasoningPolicy.on(), "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MINIMAL), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.LOW), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MEDIUM), "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.HIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.XHIGH), "xhigh"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MAX), "xhigh"),
    ),
)
def test_reasoning_maps_efforts_onto_documented_vocabulary(
    openlux_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: str,
) -> None:
    body = messages_chat_body(openlux_provider, _request(), reasoning=reasoning)

    assert body["reasoning_effort"] == expected


def test_replays_reasoning_content_with_tool_history(
    openlux_provider: OpenAIChatProvider,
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

    body = messages_chat_body(openlux_provider, request)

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


@pytest.mark.asyncio
async def test_model_catalog_returns_pool_ids(
    openlux_provider: OpenAIChatProvider,
) -> None:
    assert await list_standard_models(
        openlux_provider,
        {
            "data": [
                {
                    "id": "claude-sonnet-5-6",
                    "supported_endpoint_types": ["anthropic", "openai"],
                },
                {"id": _MODEL, "supported_endpoint_types": ["openai"]},
            ]
        },
    ) == frozenset({ProviderModelInfo("claude-sonnet-5-6"), ProviderModelInfo(_MODEL)})


@pytest.mark.asyncio
async def test_model_catalog_lists_only_chat_completions_models(
    openlux_provider: OpenAIChatProvider,
) -> None:
    assert await list_standard_models(
        openlux_provider,
        {
            "data": [
                {"id": _MODEL, "supported_endpoint_types": ["openai"]},
                {
                    "id": "gpt-5.6-sol",
                    "supported_endpoint_types": ["openai", "openai-response"],
                },
                {"id": "gpt-5.4-pro", "supported_endpoint_types": ["openai-response"]},
                {"id": "seedream-5", "supported_endpoint_types": ["image-generation"]},
                {
                    "id": "text-embedding-3-large",
                    "supported_endpoint_types": ["Embedding"],
                },
                {"id": "aigc-video-hailuo", "supported_endpoint_types": ["aigc-video"]},
                {"id": "unlabelled-model"},
            ]
        },
    ) == frozenset({ProviderModelInfo(_MODEL), ProviderModelInfo("gpt-5.6-sol")})


@pytest.mark.asyncio
async def test_model_catalog_omits_models_that_reject_reasoning_effort(
    openlux_provider: OpenAIChatProvider,
) -> None:
    assert await list_standard_models(
        openlux_provider,
        {
            "data": [
                {"id": model_id, "supported_endpoint_types": ["openai"]}
                for model_id in (
                    "gpt-4o",
                    "gpt-4o-mini-2024-07-18",
                    "gpt-4.1-mini",
                    "gpt-3.5-turbo-0125",
                    "gpt-5.1",
                    "llama-3.1-8b",
                )
            ]
        },
    ) == frozenset({ProviderModelInfo("gpt-5.1"), ProviderModelInfo("llama-3.1-8b")})


@pytest.mark.asyncio
async def test_model_catalog_rejects_missing_id(
    openlux_provider: OpenAIChatProvider,
) -> None:
    with pytest.raises(ModelListResponseError, match="include id"):
        await list_standard_models(openlux_provider, {"data": [{}]})


@pytest.mark.asyncio
async def test_model_catalog_rejects_empty_catalog(
    openlux_provider: OpenAIChatProvider,
) -> None:
    with pytest.raises(ModelListResponseError, match="did not include any model ids"):
        await list_standard_models(openlux_provider, {"data": []})


@pytest.mark.asyncio
async def test_model_catalog_uses_documented_url_and_bearer_auth() -> None:
    provider = profiled_provider(
        "openlux",
        make_provider_config(api_key="wire-openlux-key", base_url=OPENLUX_DEFAULT_BASE),
    )
    response = httpx2.Response(
        200, json={"data": [{"id": _MODEL, "supported_endpoint_types": ["openai"]}]}
    )

    model_infos = await list_models_with_responses(provider, response)

    assert model_infos == frozenset({ProviderModelInfo(_MODEL)})
    assert str(response.request.url) == "https://api.openlux.ai/v1/models"
    assert response.request.headers["authorization"] == "Bearer wire-openlux-key"
