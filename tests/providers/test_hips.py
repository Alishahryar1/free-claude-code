"""Tests for the HIPS OpenAI-chat provider profile."""

import pytest

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.provider_catalog import HIPS_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.support import (
    assert_chat_client,
    immediate_admission,
    list_standard_models,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
)

_MODEL = "deepseek-v4.1-flash"


@pytest.fixture
def hips_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "hips",
        make_provider_config(api_key="test-hips-key", base_url=HIPS_DEFAULT_BASE),
        admission=immediate_admission(provider_name="hips"),
    )


def _request() -> MessagesRequest:
    return MessagesRequest.model_validate(
        {"model": _MODEL, "messages": [{"role": "user", "content": "Hello."}]}
    )


def test_constructs_standard_openai_chat_provider(
    hips_provider: OpenAIChatProvider,
) -> None:
    assert isinstance(hips_provider, OpenAIChatProvider)
    assert hips_provider.profile.provider_name == "HIPS"
    assert_chat_client(
        hips_provider, api_key="test-hips-key", base_url=HIPS_DEFAULT_BASE
    )


def test_leaves_the_output_cap_to_the_model(
    hips_provider: OpenAIChatProvider,
) -> None:
    body = messages_chat_body(hips_provider, _request())

    assert "max_tokens" not in body
    assert "reasoning_effort" not in body


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    (
        (ReasoningPolicy.off(), "none"),
        (ReasoningPolicy.on(), "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MINIMAL), "minimal"),
        (ReasoningPolicy.on(effort=ReasoningEffort.XHIGH), "xhigh"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MAX), "max"),
    ),
)
def test_sends_reasoning_effort(
    hips_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: str,
) -> None:
    body = messages_chat_body(hips_provider, _request(), reasoning=reasoning)

    assert body["reasoning_effort"] == expected


@pytest.mark.asyncio
async def test_model_catalog_keeps_chat_models_and_their_limits(
    hips_provider: OpenAIChatProvider,
) -> None:
    payload: JsonObject = {
        "data": [
            {
                "id": _MODEL,
                "hips": {
                    "task": "chat",
                    "context_length": 1048576,
                    "max_output_tokens": 393216,
                },
            },
            {
                "id": "embedding-model",
                "hips": {
                    "task": "embedding",
                    "context_length": 8192,
                    "max_output_tokens": None,
                },
            },
        ]
    }

    assert await list_standard_models(hips_provider, payload) == frozenset(
        {
            ProviderModelInfo(
                _MODEL,
                context_window_tokens=1048576,
                max_output_tokens=393216,
            )
        }
    )
