"""Tests for the xAI OpenAI-chat provider profile and model catalog."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx2
import pytest

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import XAI_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.support import (
    REASONING_OFF,
    REASONING_ON,
    assert_chat_client,
    immediate_admission,
    list_models_with_responses,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
    provider_client,
)
from tests.wire_payload import array_payload, object_payload


def _make_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "xai",
        make_provider_config(
            api_key="test-xai-key",
            base_url=XAI_DEFAULT_BASE,
        ),
        admission=immediate_admission(provider_name="xai"),
    )


@pytest.fixture
def xai_provider() -> OpenAIChatProvider:
    return _make_provider()


def test_init_uses_openai_chat_provider(xai_provider: OpenAIChatProvider) -> None:
    assert_chat_client(
        xai_provider, api_key="test-xai-key", base_url="https://api.x.ai/v1"
    )
    assert xai_provider.profile.provider_name == "XAI"


def test_build_request_body_preserves_common_chat_tools_and_images(
    xai_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "grok-4.5",
            "system": "Be concise.",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect this image."},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "aW1hZ2U=",
                            },
                        },
                    ],
                }
            ],
            "tools": [
                {
                    "name": "inspect_image",
                    "description": "Inspect an image",
                    "input_schema": {
                        "type": "object",
                        "properties": {"detail": {"type": "string"}},
                    },
                }
            ],
        }
    )

    body = messages_chat_body(xai_provider, request)

    assert body["model"] == "grok-4.5"
    assert body["max_tokens"] == ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
    assert array_payload(body["messages"])[0] == {
        "role": "system",
        "content": "Be concise.",
    }
    user_content = object_payload(array_payload(body["messages"])[1])["content"]
    assert array_payload(user_content)[0] == {
        "type": "text",
        "text": "Inspect this image.",
    }
    assert array_payload(user_content)[1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,aW1hZ2U="},
    }
    assert (
        object_payload(object_payload(array_payload(body["tools"])[0])["function"])[
            "name"
        ]
        == "inspect_image"
    )


@pytest.mark.parametrize("reasoning", [REASONING_OFF, REASONING_ON])
def test_build_request_body_does_not_invent_catalog_wide_reasoning_control(
    xai_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "grok-4.5",
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )

    body = messages_chat_body(xai_provider, request, reasoning=reasoning)

    assert "reasoning_effort" not in body
    assert "reasoning" not in object_payload(body.get("extra_body", {}))


def test_build_request_body_replays_prior_reasoning_content(
    xai_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "grok-4.5",
            "messages": [
                {"role": "user", "content": "Solve it."},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Work through it."},
                        {"type": "text", "text": "The answer is 42."},
                    ],
                },
                {"role": "user", "content": "Continue."},
            ],
        }
    )

    body = messages_chat_body(xai_provider, request)

    assert array_payload(body["messages"])[1] == {
        "role": "assistant",
        "content": "The answer is 42.",
        "reasoning_content": "Work through it.",
    }
    assert (
        xai_provider.profile.native_reasoning_delta(
            SimpleNamespace(reasoning_content="next thought")
        )[1]
        == "next thought"
    )


@pytest.mark.asyncio
async def test_lists_language_models_and_routable_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_get = AsyncMock(
        return_value={
            "models": [
                {
                    "id": "latest",
                    "aliases": ["grok-4.5", "grok-latest"],
                    "input_modalities": ["text", "image"],
                },
                {
                    "id": "grok-4.5",
                    "aliases": [],
                    "input_modalities": ["text"],
                },
            ]
        }
    )
    async with provider_client(_make_provider) as (xai_provider, sdk):
        monkeypatch.setattr(sdk, "get", mock_get)
        mock_list = AsyncMock()
        monkeypatch.setattr(sdk.models, "list", mock_list)

        model_infos = await xai_provider.list_model_infos()

    assert model_infos == frozenset(
        {
            ProviderModelInfo(
                "latest",
                input_modalities=frozenset(
                    {ModelInputModality.TEXT, ModelInputModality.IMAGE}
                ),
            ),
            ProviderModelInfo(
                "grok-4.5",
                input_modalities=frozenset(
                    {ModelInputModality.TEXT, ModelInputModality.IMAGE}
                ),
            ),
            ProviderModelInfo(
                "grok-latest",
                input_modalities=frozenset(
                    {ModelInputModality.TEXT, ModelInputModality.IMAGE}
                ),
            ),
        }
    )
    mock_get.assert_awaited_once_with(
        "/language-models",
        cast_to=object,
    )
    mock_list.assert_not_awaited()


@pytest.mark.asyncio
async def test_language_model_catalog_uses_configured_base_url_and_auth() -> None:
    provider = profiled_provider(
        "xai", make_provider_config(api_key="wire-xai-key", base_url=XAI_DEFAULT_BASE)
    )
    response = httpx2.Response(
        200,
        json={"models": [{"id": "grok-4.5", "aliases": []}]},
    )

    model_infos = await list_models_with_responses(provider, response)

    assert model_infos == frozenset({ProviderModelInfo("grok-4.5")})
    assert str(response.request.url) == "https://api.x.ai/v1/language-models"
    assert response.request.headers["authorization"] == "Bearer wire-xai-key"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"data": []}, "top-level models array"),
        ({"models": [{}]}, "models item to include id"),
        ({"models": [{"id": "grok"}]}, "include aliases array"),
        (
            {"models": [{"id": "grok", "aliases": [""]}]},
            "aliases item to be a model id",
        ),
        ({"models": []}, "did not include any model ids"),
    ],
)
@pytest.mark.asyncio
async def test_rejects_malformed_language_model_catalog_atomically(
    xai_provider: OpenAIChatProvider,
    payload: JsonObject,
    message: str,
) -> None:
    with pytest.raises(ModelListResponseError, match=message):
        await list_models_with_responses(
            xai_provider, httpx2.Response(200, json=payload)
        )


@pytest.mark.asyncio
async def test_language_model_catalog_uses_shared_retry_admission(
    xai_provider: OpenAIChatProvider,
) -> None:
    model_infos = await list_models_with_responses(
        xai_provider,
        httpx2.Response(429, json={"error": {"message": "rate limited"}}),
        httpx2.Response(200, json={"models": [{"id": "grok-4.5", "aliases": []}]}),
    )

    assert model_infos == frozenset({ProviderModelInfo("grok-4.5")})
