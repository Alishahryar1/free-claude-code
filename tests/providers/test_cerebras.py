"""Tests for Cerebras Inference (OpenAI-compatible) provider."""

from collections.abc import AsyncIterator
from unittest.mock import MagicMock, patch

import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from free_claude_code.config.provider_catalog import CEREBRAS_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.provider_calls import provider_call
from tests.providers.request_factory import make_messages_request
from tests.providers.support import (
    REASONING_OFF,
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


def make_request(model: str = "llama3.1-8b", **overrides: object) -> MessagesRequest:
    return make_messages_request(model, **overrides)


def make_reasoning_tool_history_request() -> MessagesRequest:
    return make_request(
        "zai-glm-4.7",
        messages=[
            {"role": "user", "content": "Inspect the file."},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "I need to read it first."},
                    {"type": "text", "text": "I will inspect the file."},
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
    )


@pytest.fixture
def cerebras_config() -> ProviderConfig:
    return make_provider_config(
        api_key="test_cerebras_key",
        base_url=CEREBRAS_DEFAULT_BASE,
    )


def _make_provider(cerebras_config: ProviderConfig) -> OpenAIChatProvider:
    return profiled_provider(
        "cerebras", cerebras_config, admission=immediate_admission()
    )


@pytest.fixture
def cerebras_provider(cerebras_config: ProviderConfig) -> OpenAIChatProvider:
    return _make_provider(cerebras_config)


def test_init(cerebras_config: ProviderConfig) -> None:
    """Test provider initialization."""
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI", wraps=AsyncOpenAI
    ) as mock_openai:
        provider = profiled_provider(
            "cerebras", cerebras_config, admission=immediate_admission()
        )
        assert_chat_client_created(
            provider,
            mock_openai,
            api_key="test_cerebras_key",
            base_url=CEREBRAS_DEFAULT_BASE,
        )


def test_default_base_url_constant() -> None:
    assert CEREBRAS_DEFAULT_BASE == "https://api.cerebras.ai/v1"


def test_build_request_body_basic(cerebras_provider: OpenAIChatProvider) -> None:
    """Basic request body conversion attaches system message from Claude request."""
    req = make_request()
    body = messages_chat_body(cerebras_provider, req)

    assert body["model"] == "llama3.1-8b"
    assert object_payload(array_payload(body["messages"])[0])["role"] == "system"
    assert "max_completion_tokens" in body


def test_build_request_body_replays_reasoning_in_native_field(
    cerebras_provider: OpenAIChatProvider,
) -> None:
    body = messages_chat_body(
        cerebras_provider,
        make_reasoning_tool_history_request(),
        reasoning=DEFAULT_REASONING_POLICY,
    )

    assistant = next(
        message
        for message in array_payload(body["messages"])
        if object_payload(message)["role"] == "assistant"
    )
    assert object_payload(assistant)["content"] == "I will inspect the file."
    assert object_payload(assistant)["reasoning"] == "I need to read it first."
    assert (
        object_payload(array_payload(object_payload(assistant)["tool_calls"])[0])["id"]
        == "toolu_1"
    )
    assert array_payload(body["messages"])[-1] == {
        "role": "tool",
        "tool_call_id": "toolu_1",
        "content": "print('hello')",
    }
    assert all(
        "reasoning" not in object_payload(message)
        for message in array_payload(body["messages"])
        if object_payload(message)["role"] != "assistant"
    )


def test_replay_is_independent_of_current_turn_reasoning_control() -> None:
    provider = profiled_provider(
        "cerebras",
        make_provider_config(
            api_key="test_cerebras_key",
            base_url=CEREBRAS_DEFAULT_BASE,
        ),
        admission=immediate_admission(),
    )
    body = messages_chat_body(
        provider, make_reasoning_tool_history_request(), reasoning=REASONING_OFF
    )

    assistant = next(
        message
        for message in array_payload(body["messages"])
        if object_payload(message)["role"] == "assistant"
    )
    assert object_payload(assistant)["content"] == "I will inspect the file."
    assert object_payload(assistant)["reasoning"] == "I need to read it first."
    assert (
        object_payload(array_payload(object_payload(assistant)["tool_calls"])[0])["id"]
        == "toolu_1"
    )
    assert body["reasoning_effort"] == "none"


def test_build_request_body_remaps_max_tokens_preserves_message_name(
    cerebras_provider: OpenAIChatProvider,
) -> None:
    """Cerebras does not strip message ``name``; ``max_tokens`` maps to completion field."""
    with patch(
        "free_claude_code.providers.openai_chat.request_policy.build_base_request_body"
    ) as mock_convert:
        mock_convert.return_value = {
            "model": "llama3.1-8b",
            "messages": [{"role": "user", "name": "alice", "content": "hi"}],
            "max_tokens": 42,
        }
        req = make_request()
        body = messages_chat_body(cerebras_provider, req)

    assert object_payload(array_payload(body["messages"])[0]).get("name") == "alice"
    assert body.get("max_tokens") is None
    assert body["max_completion_tokens"] == 42


def test_build_request_body_prefers_existing_max_completion_tokens(
    cerebras_provider: OpenAIChatProvider,
) -> None:
    with patch(
        "free_claude_code.providers.openai_chat.request_policy.build_base_request_body"
    ) as mock_convert:
        mock_convert.return_value = {
            "model": "llama3.1-8b",
            "messages": [{"role": "user", "content": "x"}],
            "max_completion_tokens": 77,
            "max_tokens": 999,
        }
        body = messages_chat_body(
            cerebras_provider, make_request(), reasoning=DEFAULT_REASONING_POLICY
        )

    assert body["max_completion_tokens"] == 77
    assert "max_tokens" not in body


def test_build_request_body_preserves_caller_extra_body(
    cerebras_provider: OpenAIChatProvider,
) -> None:
    req = make_request(extra_body={"clear_thinking": False})

    body = messages_chat_body(cerebras_provider, req)

    eb = body.get("extra_body")
    assert isinstance(eb, dict)
    assert eb.get("clear_thinking") is False


@pytest.mark.asyncio
async def test_stream_messages_text(cerebras_config: ProviderConfig) -> None:
    """Text content deltas are emitted as text blocks."""
    req = make_request()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content="Hello back!",
                reasoning_content=None,
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    async with scripted_chat(_make_provider, cerebras_config) as (
        cerebras_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in cerebras_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in event.frames
        ]

        assert any(
            '"text_delta"' in event and "Hello back!" in event for event in events
        )


@pytest.mark.asyncio
async def test_stream_messages_reasoning(cerebras_config: ProviderConfig) -> None:
    """Cerebras reasoning deltas are emitted as thinking blocks."""
    req = make_request()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content=None,
                reasoning="Thinking...",
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    async with scripted_chat(_make_provider, cerebras_config) as (
        cerebras_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in cerebras_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in event.frames
        ]

        assert any(
            '"thinking_delta"' in event and "Thinking..." in event for event in events
        )


@pytest.mark.asyncio
async def test_cleanup(cerebras_provider: OpenAIChatProvider) -> None:
    await assert_cleanup_closes_client(cerebras_provider)
