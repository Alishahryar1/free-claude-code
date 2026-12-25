"""Tests for the Chutes OpenAI-chat profile and semantic model catalog."""

import httpx2
import pytest

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.provider_catalog import CHUTES_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.support import (
    REASONING_OFF,
    REASONING_ON,
    immediate_admission,
    list_models_with_responses,
    list_standard_models,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
)
from tests.wire_payload import array_payload, object_payload

_MODEL = "Qwen/Qwen3-32B-TEE"


@pytest.fixture
def chutes_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "chutes",
        make_provider_config(
            api_key="test-chutes-key",
            base_url=CHUTES_DEFAULT_BASE,
        ),
        admission=immediate_admission(provider_name="chutes"),
    )


def _catalog_model(
    model_id: str = _MODEL,
    *,
    input_modalities: JsonValue = ("text",),
    output_modalities: JsonValue = ("text",),
    supported_features: JsonValue = ("tools", "reasoning"),
) -> JsonObject:
    return {
        "id": model_id,
        "input_modalities": input_modalities,
        "output_modalities": output_modalities,
        "supported_features": supported_features,
    }


@pytest.mark.parametrize("reasoning", [REASONING_OFF, REASONING_ON])
def test_preserves_upstream_reasoning_default(
    chutes_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": _MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )

    body = messages_chat_body(chutes_provider, request, reasoning=reasoning)

    assert "reasoning_effort" not in body
    assert "reasoning" not in body
    assert "extra_body" not in body


def test_keeps_reasoning_separate_and_preserves_tool_history(
    chutes_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": _MODEL,
            "messages": [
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
            ],
        }
    )

    body = messages_chat_body(chutes_provider, request)

    assistant = array_payload(body["messages"])[1]
    assert object_payload(assistant)["content"] == "I will inspect it."
    assert (
        object_payload(array_payload(object_payload(assistant)["tool_calls"])[0])["id"]
        == "toolu_1"
    )
    assert object_payload(assistant)["reasoning_content"] == "Read it first."
    assert "reasoning" not in object_payload(assistant)
    assert array_payload(body["messages"])[2] == {
        "role": "tool",
        "tool_call_id": "toolu_1",
        "content": "print('hello')",
    }


@pytest.mark.asyncio
async def test_lists_only_semantically_agent_capable_models(
    chutes_provider: OpenAIChatProvider,
) -> None:
    model_infos = await list_standard_models(
        chutes_provider,
        {
            "data": [
                _catalog_model(input_modalities=("text", "image")),
                _catalog_model(
                    "plain-agent",
                    supported_features=("tools",),
                ),
                _catalog_model(
                    "image-generator",
                    output_modalities=("image",),
                ),
                _catalog_model(
                    "chat-without-tools",
                    supported_features=("reasoning",),
                ),
                {"id": "legacy-without-capability-metadata"},
            ]
        },
    )

    assert model_infos == frozenset(
        {
            ProviderModelInfo(
                _MODEL,
                supports_thinking=True,
                input_modalities=frozenset(
                    {ModelInputModality.TEXT, ModelInputModality.IMAGE}
                ),
            ),
            ProviderModelInfo(
                "plain-agent",
                input_modalities=frozenset({ModelInputModality.TEXT}),
            ),
        }
    )


@pytest.mark.parametrize(
    ("item", "message"),
    [
        (_catalog_model(input_modalities="text"), "input_modalities string array"),
        (
            _catalog_model(output_modalities=("text", 7)),
            "output_modalities string array",
        ),
        (
            _catalog_model(supported_features=("tools", "")),
            "supported_features string array",
        ),
        (_catalog_model(""), "include id"),
        ({"id": "legacy-without-capability-metadata"}, "did not include any model ids"),
        (
            _catalog_model("image-only", output_modalities=("image",)),
            "did not include any model ids",
        ),
    ],
)
@pytest.mark.asyncio
async def test_rejects_malformed_or_unusable_catalog_atomically(
    chutes_provider: OpenAIChatProvider,
    item: JsonObject,
    message: str,
) -> None:
    with pytest.raises(ModelListResponseError, match=message):
        await list_standard_models(chutes_provider, {"data": [item]})


@pytest.mark.parametrize(
    "supported_features",
    [("tools", 7), "tools"],
)
@pytest.mark.asyncio
async def test_incomplete_record_cannot_bypass_later_metadata_validation(
    chutes_provider: OpenAIChatProvider,
    supported_features: JsonValue,
) -> None:
    with pytest.raises(
        ModelListResponseError,
        match="supported_features string array",
    ):
        await list_standard_models(
            chutes_provider,
            {
                "data": [
                    _catalog_model(),
                    {
                        "id": "incomplete-malformed-model",
                        "output_modalities": ["text"],
                        "supported_features": supported_features,
                    },
                ]
            },
        )


@pytest.mark.asyncio
async def test_model_catalog_uses_documented_url_and_bearer_auth() -> None:
    provider = profiled_provider(
        "chutes",
        make_provider_config(api_key="wire-chutes-key", base_url=CHUTES_DEFAULT_BASE),
    )
    response = httpx2.Response(200, json={"data": [_catalog_model()]})

    model_infos = await list_models_with_responses(provider, response)

    assert model_infos == frozenset(
        {
            ProviderModelInfo(
                _MODEL,
                supports_thinking=True,
                input_modalities=frozenset({ModelInputModality.TEXT}),
            )
        }
    )
    assert str(response.request.url) == "https://llm.chutes.ai/v1/models"
    assert response.request.headers["authorization"] == "Bearer wire-chutes-key"
