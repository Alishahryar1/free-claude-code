"""Tests for the Together AI OpenAI-chat profile and model catalog."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx2
import pytest

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import TOGETHER_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonValue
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
        "together",
        make_provider_config(
            api_key="test-together-key",
            base_url=TOGETHER_DEFAULT_BASE,
        ),
        admission=immediate_admission(provider_name="together"),
    )


@pytest.fixture
def together_provider() -> OpenAIChatProvider:
    return _make_provider()


def test_init_uses_openai_chat_provider(
    together_provider: OpenAIChatProvider,
) -> None:
    assert_chat_client(
        together_provider, api_key="test-together-key", base_url=TOGETHER_DEFAULT_BASE
    )
    assert together_provider.profile.provider_name == "TOGETHER"


def test_build_request_body_preserves_common_chat_tools_and_images(
    together_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "zai-org/GLM-5.2",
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

    body = messages_chat_body(together_provider, request)

    assert body["model"] == "zai-org/GLM-5.2"
    assert body["max_tokens"] == ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
    assert array_payload(body["messages"])[0] == {
        "role": "system",
        "content": "Be concise.",
    }
    assert object_payload(array_payload(body["messages"])[1])["content"] == [
        {"type": "text", "text": "Inspect this image."},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,aW1hZ2U="},
        },
    ]
    assert (
        object_payload(object_payload(array_payload(body["tools"])[0])["function"])[
            "name"
        ]
        == "inspect_image"
    )


@pytest.mark.parametrize("reasoning", [REASONING_OFF, REASONING_ON])
def test_build_request_body_does_not_invent_catalog_wide_reasoning_control(
    together_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "zai-org/GLM-5.2",
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )

    body = messages_chat_body(together_provider, request, reasoning=reasoning)
    extra_body = body.get("extra_body", {})

    for field in ("reasoning", "reasoning_effort", "chat_template_kwargs"):
        assert field not in body
        assert field not in object_payload(extra_body)


def test_build_request_body_replays_documented_reasoning_field(
    together_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "zai-org/GLM-5.2",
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

    body = messages_chat_body(together_provider, request)

    assert array_payload(body["messages"])[1] == {
        "role": "assistant",
        "content": "The answer is 42.",
        "reasoning": "Work through it.",
    }
    assert (
        together_provider.profile.native_reasoning_delta(
            SimpleNamespace(reasoning="next thought")
        )[1]
        == "next thought"
    )


@pytest.mark.asyncio
async def test_lists_only_documented_chat_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_get = AsyncMock(
        return_value=[
            {"id": "zai-org/GLM-5.2", "type": "chat"},
            {"id": "openai/gpt-oss-120b", "type": "chat"},
            {"id": "codellama/CodeLlama-70b", "type": "code"},
            {"id": "black-forest-labs/FLUX.2-dev", "type": "image"},
            {"id": "intfloat/multilingual-e5-large", "type": "embedding"},
            {"id": "meta-llama/Llama-Guard-4-12B", "type": "moderation"},
            {"id": "mixedbread-ai/Mxbai-Rerank-Large-V2", "type": "rerank"},
        ]
    )
    async with provider_client(_make_provider) as (together_provider, sdk):
        monkeypatch.setattr(sdk, "get", mock_get)
        mock_list = AsyncMock()
        monkeypatch.setattr(sdk.models, "list", mock_list)

        model_infos = await together_provider.list_model_infos()

    assert model_infos == frozenset(
        {
            ProviderModelInfo("zai-org/GLM-5.2"),
            ProviderModelInfo("openai/gpt-oss-120b"),
        }
    )
    mock_get.assert_awaited_once_with(
        "/models",
        cast_to=object,
    )
    mock_list.assert_not_awaited()


@pytest.mark.asyncio
async def test_model_catalog_uses_configured_base_url_and_auth() -> None:
    provider = profiled_provider(
        "together",
        make_provider_config(
            api_key="wire-together-key", base_url=TOGETHER_DEFAULT_BASE
        ),
    )
    response = httpx2.Response(
        200,
        json=[
            {
                "id": "zai-org/GLM-5.2",
                "object": "model",
                "created": 0,
                "type": "chat",
            }
        ],
    )

    model_infos = await list_models_with_responses(provider, response)

    assert model_infos == frozenset({ProviderModelInfo("zai-org/GLM-5.2")})
    assert str(response.request.url) == "https://api.together.ai/v1/models"
    assert response.request.headers["authorization"] == "Bearer wire-together-key"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"data": []}, "expected root array"),
        ([{"type": "chat"}], "include id"),
        ([{"id": "model"}], "include type as str"),
        ([{"id": "model", "type": 7}], "include type as str"),
        ([], "did not include any model ids"),
        (
            [{"id": "black-forest-labs/FLUX.2-dev", "type": "image"}],
            "did not include any model ids",
        ),
    ],
)
@pytest.mark.asyncio
async def test_rejects_malformed_or_unusable_catalog_atomically(
    together_provider: OpenAIChatProvider,
    payload: JsonValue,
    message: str,
) -> None:
    with pytest.raises(ModelListResponseError, match=message):
        await list_models_with_responses(
            together_provider, httpx2.Response(200, json=payload)
        )


@pytest.mark.asyncio
async def test_model_catalog_uses_shared_retry_admission(
    together_provider: OpenAIChatProvider,
) -> None:
    model_infos = await list_models_with_responses(
        together_provider,
        httpx2.Response(429, json={"error": {"message": "rate limited"}}),
        httpx2.Response(200, json=[{"id": "zai-org/GLM-5.2", "type": "chat"}]),
    )

    assert model_infos == frozenset({ProviderModelInfo("zai-org/GLM-5.2")})
