"""Tests for SambaNova Cloud (OpenAI-compatible) provider."""

from collections.abc import AsyncIterator
from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from free_claude_code.config.provider_catalog import SAMBANOVA_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.reasoning import (
    DEFAULT_REASONING_POLICY,
    ReasoningEffort,
    ReasoningPolicy,
)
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
    return make_messages_request("Meta-Llama-3.3-70B-Instruct", **overrides)


@pytest.fixture
def sambanova_config() -> ProviderConfig:
    return make_provider_config(
        api_key="test_sambanova_key",
        base_url=SAMBANOVA_DEFAULT_BASE,
    )


def _make_provider(sambanova_config: ProviderConfig) -> OpenAIChatProvider:
    return profiled_provider(
        "sambanova", sambanova_config, admission=immediate_admission()
    )


@pytest.fixture
def sambanova_provider(sambanova_config: ProviderConfig) -> OpenAIChatProvider:
    return _make_provider(sambanova_config)


def test_default_base_url_constant() -> None:
    assert SAMBANOVA_DEFAULT_BASE == "https://api.sambanova.ai/v1"


def test_init_uses_default_base_url_and_api_key(
    sambanova_config: ProviderConfig,
) -> None:
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI", wraps=AsyncOpenAI
    ) as mock_openai:
        provider = profiled_provider(
            "sambanova", sambanova_config, admission=immediate_admission()
        )

    assert_chat_client_created(
        provider,
        mock_openai,
        api_key="test_sambanova_key",
        base_url=SAMBANOVA_DEFAULT_BASE,
    )


def test_init_strips_trailing_slash(sambanova_config: ProviderConfig) -> None:
    config = replace(sambanova_config, base_url=f"{SAMBANOVA_DEFAULT_BASE}/")

    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = profiled_provider(
            "sambanova", config, admission=immediate_admission()
        )

    assert provider._base_url == SAMBANOVA_DEFAULT_BASE


def test_build_request_body_basic(sambanova_provider: OpenAIChatProvider) -> None:
    """Basic request body conversion attaches system message and keeps max_tokens."""
    body = messages_chat_body(
        sambanova_provider, make_request(), reasoning=DEFAULT_REASONING_POLICY
    )

    assert body["model"] == "Meta-Llama-3.3-70B-Instruct"
    assert object_payload(array_payload(body["messages"])[0])["role"] == "system"
    assert body["max_tokens"] == 100
    assert "max_completion_tokens" not in body


def test_build_request_body_preserves_caller_extra_body(
    sambanova_provider: OpenAIChatProvider,
) -> None:
    req = make_request(extra_body={"metadata": {"user": "u1"}})

    body = messages_chat_body(
        sambanova_provider, req, reasoning=DEFAULT_REASONING_POLICY
    )

    eb = body.get("extra_body")
    assert isinstance(eb, dict)
    assert eb.get("metadata") == {"user": "u1"}


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    (
        (ReasoningPolicy.provider_default(), None),
        (ReasoningPolicy.off(), None),
        (ReasoningPolicy.on(effort=ReasoningEffort.LOW), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.XHIGH), "high"),
        (ReasoningPolicy.on(), "medium"),
    ),
)
def test_build_request_body_uses_only_documented_reasoning_efforts(
    sambanova_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: str | None,
) -> None:
    body = messages_chat_body(sambanova_provider, make_request(), reasoning=reasoning)

    assert body.get("reasoning_effort") == expected


@pytest.mark.asyncio
async def test_stream_messages_text(sambanova_config: ProviderConfig) -> None:
    """Text content deltas are emitted as text blocks."""
    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content="Hello from SambaNova",
                reasoning_content=None,
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    async with scripted_chat(_make_provider, sambanova_config) as (
        sambanova_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in sambanova_provider.stream_messages(
                make_request(), provider_call("Meta-Llama-3.3-70B-Instruct")
            )
            for frame in event.frames
        ]

    assert any(
        '"text_delta"' in event and "Hello from SambaNova" in event for event in events
    )


@pytest.mark.asyncio
async def test_stream_messages_tool_call(
    sambanova_config: ProviderConfig,
) -> None:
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

    async with scripted_chat(_make_provider, sambanova_config) as (
        sambanova_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in sambanova_provider.stream_messages(
                make_request(), provider_call("Meta-Llama-3.3-70B-Instruct")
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
    sambanova_config: ProviderConfig,
) -> None:
    """reasoning_content deltas are emitted as thinking blocks."""
    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content=None,
                reasoning_content="Thinking via SambaNova",
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    async with scripted_chat(_make_provider, sambanova_config) as (
        sambanova_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in sambanova_provider.stream_messages(
                make_request(), provider_call("Meta-Llama-3.3-70B-Instruct")
            )
            for frame in event.frames
        ]

    assert any(
        '"thinking_delta"' in event and "Thinking via SambaNova" in event
        for event in events
    )


@pytest.mark.asyncio
async def test_cleanup(sambanova_provider: OpenAIChatProvider) -> None:
    await assert_cleanup_closes_client(sambanova_provider)
