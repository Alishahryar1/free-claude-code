"""Tests for Cohere Compatibility API provider."""

from collections.abc import AsyncIterator
from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.config.provider_catalog import COHERE_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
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
    return make_messages_request("command-a-plus-05-2026", **overrides)


@pytest.fixture
def cohere_config() -> ProviderConfig:
    return make_provider_config(
        api_key="test_cohere_key",
        base_url=COHERE_DEFAULT_BASE,
    )


def _make_provider(cohere_config: ProviderConfig) -> OpenAIChatProvider:
    return profiled_provider("cohere", cohere_config, admission=immediate_admission())


@pytest.fixture
def cohere_provider(cohere_config: ProviderConfig) -> OpenAIChatProvider:
    return _make_provider(cohere_config)


def test_default_base_url_constant() -> None:
    assert COHERE_DEFAULT_BASE == "https://api.cohere.ai/compatibility/v1"


def test_init_uses_default_base_url_and_api_key(cohere_config: ProviderConfig) -> None:
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI", wraps=AsyncOpenAI
    ) as mock_openai:
        provider = profiled_provider(
            "cohere", cohere_config, admission=immediate_admission()
        )

    assert_chat_client_created(
        provider, mock_openai, api_key="test_cohere_key", base_url=COHERE_DEFAULT_BASE
    )


def test_init_strips_trailing_slash(cohere_config: ProviderConfig) -> None:
    config = replace(cohere_config, base_url=f"{COHERE_DEFAULT_BASE}/")

    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI") as sdk:
        _ = profiled_provider("cohere", config, admission=immediate_admission())

    assert sdk.call_args.kwargs["base_url"] == COHERE_DEFAULT_BASE


def test_build_request_body_sanitizes_documented_unsupported_fields(
    cohere_provider: OpenAIChatProvider,
) -> None:
    with patch(
        "free_claude_code.providers.openai_chat.request_policy.build_base_request_body"
    ) as mock_convert:
        mock_convert.return_value = {
            "model": "command-a-plus-05-2026",
            "messages": [{"role": "user", "name": "alice", "content": "hi"}],
            "max_tokens": 42,
            "store": True,
            "metadata": {"trace": "abc"},
            "logit_bias": {"1": -100},
            "top_logprobs": 2,
            "n": 4,
            "modalities": ["text"],
            "prediction": {"type": "content", "content": "x"},
            "audio": {"voice": "alloy"},
            "service_tier": "auto",
            "parallel_tool_calls": True,
        }

        body = messages_chat_body(
            cohere_provider, make_request(), reasoning=DEFAULT_REASONING_POLICY
        )

    assert object_payload(array_payload(body["messages"])[0]).get("name") is None
    assert body["max_tokens"] == 42
    assert "max_completion_tokens" not in body
    for key in (
        "audio",
        "logit_bias",
        "metadata",
        "modalities",
        "n",
        "parallel_tool_calls",
        "prediction",
        "service_tier",
        "store",
        "top_logprobs",
    ):
        assert key not in body


def test_build_request_body_maps_reasoning_on_to_high(
    cohere_provider: OpenAIChatProvider,
) -> None:
    request = make_request()
    body = messages_chat_body(cohere_provider, request)

    assert body["reasoning_effort"] == "high"


def test_build_request_body_preserves_replayed_reasoning_content(
    cohere_provider: OpenAIChatProvider,
) -> None:
    with patch(
        "free_claude_code.providers.openai_chat.request_policy.build_base_request_body"
    ) as mock_convert:
        mock_convert.return_value = {
            "model": "command-a-plus-05-2026",
            "messages": [
                {
                    "role": "assistant",
                    "content": "answer",
                    "reasoning_content": "hidden chain",
                }
            ],
        }

        request = make_request()
        body = messages_chat_body(cohere_provider, request)

    assert body["messages"] == [
        {
            "role": "assistant",
            "content": "answer",
            "reasoning_content": "hidden chain",
        }
    ]
    assert body["reasoning_effort"] == "high"


def test_build_request_body_maps_reasoning_off_to_none() -> None:
    provider = profiled_provider(
        "cohere",
        make_provider_config(
            api_key="test_cohere_key",
            base_url=COHERE_DEFAULT_BASE,
        ),
        admission=immediate_admission(),
    )

    request = make_request(thinking={"type": "disabled"})
    body = messages_chat_body(provider, request)

    assert body["reasoning_effort"] == "none"


def test_build_request_body_promotes_allowed_extra_body(
    cohere_provider: OpenAIChatProvider,
) -> None:
    req = make_request(
        extra_body={
            "frequency_penalty": 0.1,
            "presence_penalty": 0.2,
            "response_format": {"type": "json_object"},
            "seed": 123,
        }
    )

    body = messages_chat_body(cohere_provider, req)

    assert body["frequency_penalty"] == 0.1
    assert body["presence_penalty"] == 0.2
    assert body["response_format"] == {"type": "json_object"}
    assert body["seed"] == 123
    assert "extra_body" not in body


def test_build_request_body_rejects_unsupported_extra_body(
    cohere_provider: OpenAIChatProvider,
) -> None:
    req = make_request(extra_body={"documents": [{"text": "x"}]})

    with pytest.raises(InvalidRequestError, match="Unsupported"):
        _ = messages_chat_body(cohere_provider, req)


@pytest.mark.asyncio
async def test_stream_messages_text(cohere_config: ProviderConfig) -> None:
    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content="Hello from Cohere",
                reasoning_content=None,
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    async with scripted_chat(_make_provider, cohere_config) as (
        cohere_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in cohere_provider.stream_messages(
                make_request(), provider_call("command-a-plus-05-2026")
            )
            for frame in event.frames
        ]

    assert any(
        '"text_delta"' in event and "Hello from Cohere" in event for event in events
    )


@pytest.mark.asyncio
async def test_stream_messages_tool_call(cohere_config: ProviderConfig) -> None:
    mock_tc = MagicMock()
    mock_tc.index = 0
    mock_tc.id = "call_1"
    mock_tc.function = MagicMock()
    mock_tc.function.name = "Read"
    mock_tc.function.arguments = '{"file_path":"a.py"}'

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content=None, reasoning_content=None, tool_calls=[mock_tc]),
            finish_reason="tool_calls",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    async with scripted_chat(_make_provider, cohere_config) as (
        cohere_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in cohere_provider.stream_messages(
                make_request(), provider_call("command-a-plus-05-2026")
            )
            for frame in event.frames
        ]

    assert any(
        '"content_block_start"' in event and '"tool_use"' in event for event in events
    )
    assert any(
        '"input_json_delta"' in event and "file_path" in event for event in events
    )


@pytest.mark.asyncio
async def test_stream_messages_reasoning_content(
    cohere_config: ProviderConfig,
) -> None:
    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content=None,
                reasoning_content="Thinking via Cohere",
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    async with scripted_chat(_make_provider, cohere_config) as (
        cohere_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in cohere_provider.stream_messages(
                make_request(), provider_call("command-a-plus-05-2026")
            )
            for frame in event.frames
        ]

    assert any(
        '"thinking_delta"' in event and "Thinking via Cohere" in event
        for event in events
    )


@pytest.mark.asyncio
async def test_cleanup(cohere_provider: OpenAIChatProvider) -> None:
    await assert_cleanup_closes_client(cohere_provider)
