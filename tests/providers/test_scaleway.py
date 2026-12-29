"""Tests for the Scaleway Generative APIs OpenAI-chat provider profile."""

import httpx2
import pytest

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import SCALEWAY_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.reasoning import ReasoningPolicy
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
from tests.wire_payload import array_payload

_MODEL = "deepseek/deepseek-v4-flash"


@pytest.fixture
def scaleway_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "scaleway",
        make_provider_config(
            api_key="test-scaleway-key",
            base_url=SCALEWAY_DEFAULT_BASE,
        ),
        admission=immediate_admission(provider_name="scaleway"),
    )


def test_constructs_standard_openai_chat_provider(
    scaleway_provider: OpenAIChatProvider,
) -> None:
    assert isinstance(scaleway_provider, OpenAIChatProvider)
    assert scaleway_provider.profile.provider_name == "SCALEWAY"
    assert_chat_client(
        scaleway_provider, api_key="test-scaleway-key", base_url=SCALEWAY_DEFAULT_BASE
    )


@pytest.mark.parametrize(
    "reasoning",
    [REASONING_DEFAULT, REASONING_ON, REASONING_OFF],
)
def test_preserves_standard_fields_and_omits_reasoning_controls(
    scaleway_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": _MODEL,
            "messages": [{"role": "user", "content": "Summarize the diff."}],
        }
    )

    body = messages_chat_body(scaleway_provider, request, reasoning=reasoning)

    assert body["max_tokens"] == ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
    assert body["model"] == _MODEL
    assert "reasoning" not in body
    assert "reasoning_effort" not in body
    assert "thinking" not in body
    assert "extra_body" not in body


def test_replays_thinking_in_reasoning_content_field(
    scaleway_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": _MODEL,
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

    body = messages_chat_body(scaleway_provider, request)

    assert array_payload(body["messages"])[1] == {
        "role": "assistant",
        "content": "The answer is 42.",
        "reasoning_content": "Work through it.",
    }


@pytest.mark.asyncio
async def test_lists_models_from_models_endpoint(
    scaleway_provider: OpenAIChatProvider,
) -> None:
    model_infos = await list_standard_models(
        scaleway_provider, {"data": [{"id": _MODEL}]}
    )

    assert model_infos == frozenset({ProviderModelInfo(_MODEL)})


@pytest.mark.asyncio
async def test_rejects_empty_model_ids(
    scaleway_provider: OpenAIChatProvider,
) -> None:
    with pytest.raises(ModelListResponseError, match="include id"):
        await list_standard_models(scaleway_provider, {"data": [{"id": ""}]})


@pytest.mark.asyncio
async def test_model_catalog_uses_documented_url_and_bearer_auth() -> None:
    provider = profiled_provider(
        "scaleway",
        make_provider_config(
            api_key="wire-scaleway-key", base_url=SCALEWAY_DEFAULT_BASE
        ),
    )
    response = httpx2.Response(200, json={"data": [{"id": _MODEL}]})

    model_infos = await list_models_with_responses(provider, response)

    assert model_infos == frozenset({ProviderModelInfo(_MODEL)})
    assert str(response.request.url) == "https://api.scaleway.ai/v1/models"
    assert response.request.headers["authorization"] == "Bearer wire-scaleway-key"
