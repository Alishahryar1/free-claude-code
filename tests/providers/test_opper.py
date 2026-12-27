"""Tests for the Opper OpenAI-chat provider profile."""

import httpx2
import pytest

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import OPPER_DEFAULT_BASE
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

_MODEL = "claude-sonnet-4-6"


@pytest.fixture
def opper_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "opper",
        make_provider_config(
            api_key="test-opper-key",
            base_url=OPPER_DEFAULT_BASE,
        ),
        admission=immediate_admission(provider_name="opper", max_attempts=1),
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
    opper_provider: OpenAIChatProvider,
) -> None:
    assert isinstance(opper_provider, OpenAIChatProvider)
    assert opper_provider.profile.provider_name == "OPPER"
    assert_chat_client(
        opper_provider, api_key="test-opper-key", base_url=OPPER_DEFAULT_BASE
    )


@pytest.mark.parametrize(
    "reasoning",
    [ReasoningPolicy.provider_default(), ReasoningPolicy.off()],
)
def test_default_and_off_reasoning_omit_effort_and_keep_standard_fields(
    opper_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
) -> None:
    body = messages_chat_body(opper_provider, _request(), reasoning=reasoning)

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


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    (
        (ReasoningPolicy.on(), "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MINIMAL), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.LOW), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MEDIUM), "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.HIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.XHIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MAX), "high"),
    ),
)
def test_reasoning_maps_efforts_onto_documented_vocabulary(
    opper_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: str,
) -> None:
    body = messages_chat_body(opper_provider, _request(), reasoning=reasoning)

    assert body["reasoning_effort"] == expected


def test_replays_reasoning_content_with_tool_history(
    opper_provider: OpenAIChatProvider,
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

    body = messages_chat_body(opper_provider, request)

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
    opper_provider: OpenAIChatProvider,
) -> None:
    assert await list_standard_models(
        opper_provider, {"data": [{"id": "gpt-5.5"}, {"id": _MODEL}]}
    ) == frozenset({ProviderModelInfo("gpt-5.5"), ProviderModelInfo(_MODEL)})


@pytest.mark.asyncio
async def test_model_catalog_returns_route_pinned_ids(
    opper_provider: OpenAIChatProvider,
) -> None:
    assert await list_standard_models(
        opper_provider, {"data": [{"id": "azure/gpt-5.5"}, {"id": _MODEL}]}
    ) == frozenset({ProviderModelInfo("azure/gpt-5.5"), ProviderModelInfo(_MODEL)})


@pytest.mark.asyncio
async def test_model_catalog_rejects_missing_id(
    opper_provider: OpenAIChatProvider,
) -> None:
    with pytest.raises(ModelListResponseError, match="include id"):
        await list_standard_models(opper_provider, {"data": [{}]})


@pytest.mark.asyncio
async def test_model_catalog_rejects_empty_catalog(
    opper_provider: OpenAIChatProvider,
) -> None:
    with pytest.raises(ModelListResponseError, match="did not include any model ids"):
        await list_standard_models(opper_provider, {"data": []})


@pytest.mark.asyncio
async def test_model_catalog_uses_documented_url_and_bearer_auth() -> None:
    provider = profiled_provider(
        "opper",
        make_provider_config(api_key="wire-opper-key", base_url=OPPER_DEFAULT_BASE),
    )
    response = httpx2.Response(200, json={"data": [{"id": _MODEL}]})

    model_infos = await list_models_with_responses(provider, response)

    assert model_infos == frozenset({ProviderModelInfo(_MODEL)})
    assert str(response.request.url) == "https://api.opper.ai/v3/compat/models"
    assert response.request.headers["authorization"] == "Bearer wire-opper-key"
