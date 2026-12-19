"""Tests for Vercel AI Gateway provider."""

from collections.abc import AsyncIterator
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.provider_catalog import VERCEL_AI_GATEWAY_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.provider_calls import provider_call
from tests.providers.request_factory import make_messages_request
from tests.providers.support import (
    SDKStreamDouble,
    assert_chat_client_created,
    assert_cleanup_closes_client,
    immediate_admission,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
    scripted_chat,
    sdk_chat_chunk,
)
from tests.wire_payload import array_payload, object_payload


def make_request(**overrides: object) -> MessagesRequest:
    return make_messages_request("openai/gpt-5.5", **overrides)


@pytest.fixture
def vercel_config() -> ProviderConfig:
    return make_provider_config(
        api_key="test_vercel_key",
        base_url=VERCEL_AI_GATEWAY_DEFAULT_BASE,
    )


def _make_provider(vercel_config: ProviderConfig) -> OpenAIChatProvider:
    return profiled_provider(
        "vercel",
        vercel_config,
        admission=immediate_admission(),
    )


@pytest.fixture
def vercel_provider(vercel_config: ProviderConfig) -> OpenAIChatProvider:
    return _make_provider(vercel_config)


def test_default_base_url_constant() -> None:
    assert VERCEL_AI_GATEWAY_DEFAULT_BASE == "https://ai-gateway.vercel.sh/v1"


def test_init_uses_default_base_url_and_api_key(vercel_config: ProviderConfig) -> None:
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI", wraps=AsyncOpenAI
    ) as mock_openai:
        provider = profiled_provider(
            "vercel",
            vercel_config,
            admission=immediate_admission(),
        )

    assert_chat_client_created(
        provider,
        mock_openai,
        api_key="test_vercel_key",
        base_url=VERCEL_AI_GATEWAY_DEFAULT_BASE,
    )


def test_init_strips_trailing_slash(vercel_config: ProviderConfig) -> None:
    config = replace(vercel_config, base_url=f"{VERCEL_AI_GATEWAY_DEFAULT_BASE}/")

    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = profiled_provider(
            "vercel",
            config,
            admission=immediate_admission(),
        )

    assert provider._base_url == VERCEL_AI_GATEWAY_DEFAULT_BASE


@pytest.mark.asyncio
async def test_model_catalog_extracts_modalities_and_exhaustive_reasoning_support(
    monkeypatch: pytest.MonkeyPatch,
    vercel_provider: OpenAIChatProvider,
) -> None:
    monkeypatch.setattr(
        vercel_provider._client.models,
        "list",
        AsyncMock(
            return_value=SimpleNamespace(
                data=[
                    {
                        "id": "vision-reasoning",
                        "modalities": {"input": ["text", "image"]},
                        "supported_parameters": ["tools", "reasoning"],
                    },
                    {
                        "id": "text-only",
                        "modalities": {"input": ["text"]},
                        "supported_parameters": ["tools"],
                    },
                    {
                        "id": "malformed-optional",
                        "modalities": {"input": "text"},
                        "supported_parameters": "reasoning",
                    },
                ]
            )
        ),
    )

    assert await vercel_provider.list_model_infos() == frozenset(
        {
            ProviderModelInfo(
                "vision-reasoning",
                supports_thinking=True,
                input_modalities=frozenset(
                    {ModelInputModality.TEXT, ModelInputModality.IMAGE}
                ),
            ),
            ProviderModelInfo(
                "text-only",
                supports_thinking=False,
                input_modalities=frozenset({ModelInputModality.TEXT}),
            ),
            ProviderModelInfo("malformed-optional"),
        }
    )


def test_build_request_body_keeps_max_tokens(
    vercel_provider: OpenAIChatProvider,
) -> None:
    with patch(
        "free_claude_code.providers.openai_chat.request_policy.build_base_request_body"
    ) as mock_convert:
        mock_convert.return_value = {
            "model": "openai/gpt-5.5",
            "messages": [{"role": "user", "name": "alice", "content": "hi"}],
            "max_tokens": 42,
        }

        body = messages_chat_body(
            vercel_provider, make_request(), reasoning=DEFAULT_REASONING_POLICY
        )

    assert object_payload(array_payload(body["messages"])[0]).get("name") == "alice"
    assert body["max_tokens"] == 42
    assert "max_completion_tokens" not in body


def test_build_request_body_preserves_caller_extra_body(
    vercel_provider: OpenAIChatProvider,
) -> None:
    req = make_request(extra_body={"providerOptions": {"openai": {"reasoning": "low"}}})

    body = messages_chat_body(vercel_provider, req, reasoning=DEFAULT_REASONING_POLICY)

    assert body["extra_body"] == {"providerOptions": {"openai": {"reasoning": "low"}}}


@pytest.mark.asyncio
async def test_stream_messages_text(vercel_config: ProviderConfig) -> None:
    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content="Hello from Vercel",
                reasoning_content=None,
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    async with scripted_chat(_make_provider, vercel_config) as (
        vercel_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in vercel_provider.stream_messages(
                make_request(), provider_call("openai/gpt-5.5")
            )
            for frame in event.frames
        ]

    assert any(
        '"text_delta"' in event and "Hello from Vercel" in event for event in events
    )


@pytest.mark.asyncio
async def test_stream_messages_reasoning_content(
    vercel_config: ProviderConfig,
) -> None:
    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content=None,
                reasoning_content="Thinking via gateway",
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    async with scripted_chat(_make_provider, vercel_config) as (
        vercel_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in vercel_provider.stream_messages(
                make_request(), provider_call("openai/gpt-5.5")
            )
            for frame in event.frames
        ]

    assert any(
        '"thinking_delta"' in event and "Thinking via gateway" in event
        for event in events
    )


@pytest.mark.asyncio
async def test_cleanup(vercel_provider: OpenAIChatProvider) -> None:
    await assert_cleanup_closes_client(vercel_provider)
