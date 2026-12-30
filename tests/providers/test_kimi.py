"""Tests for the Kimi OpenAI-chat provider."""

import pytest

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import KIMI_DEFAULT_BASE
from free_claude_code.core.anthropic.models import Message, MessagesRequest
from free_claude_code.core.json_types import JsonObject
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.support import (
    assert_chat_client,
    assert_cleanup_closes_client,
    immediate_admission,
    list_standard_models,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
)
from tests.wire_payload import object_payload


@pytest.fixture
def kimi_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "kimi",
        make_provider_config(
            api_key="test_kimi_key",
            base_url=KIMI_DEFAULT_BASE,
        ),
        admission=immediate_admission(),
    )


def test_init_uses_openai_chat_provider(kimi_provider: OpenAIChatProvider) -> None:
    assert isinstance(kimi_provider, OpenAIChatProvider)
    assert_chat_client(
        kimi_provider, api_key="test_kimi_key", base_url="https://api.moonshot.ai/v1"
    )


def test_build_request_body_openai_chat(kimi_provider: OpenAIChatProvider) -> None:
    request = MessagesRequest(
        model="kimi-k2.5",
        max_tokens=50,
        messages=[Message(role="user", content="hi")],
    )

    body = messages_chat_body(kimi_provider, request)

    assert body["model"] == "kimi-k2.5"
    assert body["max_tokens"] == 50
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert "extra_body" not in body


def test_build_request_body_default_max_tokens(
    kimi_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest(
        model="m",
        messages=[Message(role="user", content="x")],
    )

    body = messages_chat_body(kimi_provider, request)

    assert body["max_tokens"] == ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS


def test_build_request_body_rejects_caller_extra_body(
    kimi_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "extra_body": {"x": 1},
        }
    )

    with pytest.raises(InvalidRequestError, match="Kimi Chat Completions"):
        _ = messages_chat_body(kimi_provider, request)


def test_build_request_body_disables_kimi_thinking(
    kimi_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "thinking": {"type": "disabled"},
        }
    )

    body = messages_chat_body(kimi_provider, request)

    assert object_payload(body["extra_body"])["thinking"] == {"type": "disabled"}


@pytest.mark.asyncio
async def test_model_list_uses_openai_client_models_endpoint(
    kimi_provider: OpenAIChatProvider,
) -> None:
    payload: JsonObject = {"data": [{"id": "kimi-k2.5"}]}
    assert await list_standard_models(kimi_provider, payload) == frozenset(
        {ProviderModelInfo("kimi-k2.5")}
    )


@pytest.mark.asyncio
async def test_cleanup_closes_openai_client(kimi_provider: OpenAIChatProvider) -> None:
    await assert_cleanup_closes_client(kimi_provider)
