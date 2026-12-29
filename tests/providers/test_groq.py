"""Tests for Groq (OpenAI-compatible) provider."""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.provider_catalog import GROQ_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.groq import GroqProvider
from tests.provider_calls import provider_call
from tests.providers.request_factory import make_messages_request
from tests.providers.support import (
    SDKStreamDouble,
    assert_chat_client_created,
    assert_cleanup_closes_client,
    immediate_admission,
    make_provider_config,
    messages_chat_body,
    scripted_chat,
    sdk_chat_chunk,
)
from tests.wire_payload import array_payload, object_payload


def make_request(**overrides: object) -> MessagesRequest:
    return make_messages_request("llama-3.3-70b-versatile", **overrides)


@pytest.fixture
def groq_config() -> ProviderConfig:
    return make_provider_config(
        api_key="test_groq_key",
        base_url=GROQ_DEFAULT_BASE,
    )


def _make_provider(groq_config: ProviderConfig) -> GroqProvider:
    return GroqProvider(groq_config, admission=immediate_admission())


@pytest.fixture
def groq_provider(groq_config: ProviderConfig) -> GroqProvider:
    return _make_provider(groq_config)


def test_init(groq_config: ProviderConfig) -> None:
    """Test provider initialization."""
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI", wraps=AsyncOpenAI
    ) as mock_openai:
        provider = GroqProvider(groq_config, admission=immediate_admission())
        assert_chat_client_created(
            provider, mock_openai, api_key="test_groq_key", base_url=GROQ_DEFAULT_BASE
        )


def test_default_base_url_constant() -> None:
    assert GROQ_DEFAULT_BASE == "https://api.groq.com/openai/v1"


@pytest.mark.asyncio
async def test_model_catalog_extracts_documented_token_limits(
    groq_provider: GroqProvider,
) -> None:
    with patch.object(
        groq_provider,
        "_list_models_payload",
        new=AsyncMock(
            return_value={
                "data": [
                    {
                        "id": "model",
                        "context_window": 131072,
                        "max_completion_tokens": 8192,
                    }
                ]
            }
        ),
    ):
        infos = await groq_provider.list_model_infos()

    assert infos == frozenset(
        {
            ProviderModelInfo(
                "model",
                context_window_tokens=131072,
                max_output_tokens=8192,
            )
        }
    )


def test_build_request_body_basic(groq_provider: GroqProvider) -> None:
    """Basic request body conversion attaches system message from Claude request."""
    req = make_request()
    body = messages_chat_body(groq_provider, req, reasoning=DEFAULT_REASONING_POLICY)

    assert body["model"] == "llama-3.3-70b-versatile"
    assert object_payload(array_payload(body["messages"])[0])["role"] == "system"
    assert "max_completion_tokens" in body


def test_build_request_body_replays_reasoning_in_native_field(
    groq_provider: GroqProvider,
) -> None:
    request = make_request(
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
        ]
    )

    body = messages_chat_body(
        groq_provider, request, reasoning=DEFAULT_REASONING_POLICY
    )

    assistant = next(
        message
        for message in array_payload(body["messages"])
        if object_payload(message)["role"] == "assistant"
    )
    assert object_payload(assistant)["content"] == "I will inspect the file."
    assert object_payload(assistant)["reasoning_content"] == "I need to read it first."
    assert (
        object_payload(array_payload(object_payload(assistant)["tool_calls"])[0])["id"]
        == "toolu_1"
    )
    assert array_payload(body["messages"])[-1] == {
        "role": "tool",
        "tool_call_id": "toolu_1",
        "content": "print('hello')",
    }
    assert object_payload(assistant)["reasoning_content"] == "I need to read it first."
    assert all(
        "reasoning_content" not in object_payload(message)
        for message in array_payload(body["messages"])
        if object_payload(message)["role"] != "assistant"
    )


def test_build_request_body_global_disable_blocks_reasoning_mapping() -> None:
    provider = GroqProvider(
        make_provider_config(
            api_key="test_groq_key",
            base_url=GROQ_DEFAULT_BASE,
        ),
        admission=immediate_admission(),
    )
    req = make_request()
    body = messages_chat_body(provider, req, reasoning=DEFAULT_REASONING_POLICY)

    roles = [
        object_payload(m).get("role") for m in array_payload(body.get("messages", []))
    ]
    assert "assistant_reasoning_content" not in roles


def test_build_request_body_sanitizes_and_remaps_via_mock_converter(
    groq_provider: GroqProvider,
) -> None:
    with patch(
        "free_claude_code.providers.openai_chat.request_policy.build_base_request_body"
    ) as mock_convert:
        converted: JsonObject = {
            "model": "llama-3.3-70b-versatile",
            "messages": [
                {"role": "user", "name": "bad", "content": "hello"},
                {
                    "role": "assistant",
                    "tool_calls": [],
                    "name": "nope",
                    "content": "ok",
                },
            ],
            "logprobs": True,
            "logit_bias": {"1": -100},
            "top_logprobs": 2,
            "max_tokens": 42,
            "n": 4,
        }
        mock_convert.return_value = converted
        req = make_request()
        body = messages_chat_body(
            groq_provider, req, reasoning=DEFAULT_REASONING_POLICY
        )

    msgs = body["messages"]
    assert (
        object_payload(array_payload(msgs)[0]).get("name") is None
        and object_payload(array_payload(msgs)[1]).get("name") is None
    )
    for key in ("logprobs", "logit_bias", "top_logprobs"):
        assert key not in body
    assert body.get("max_tokens") is None
    assert body["max_completion_tokens"] == 42
    assert body["n"] == 1


def test_build_request_body_prefers_existing_max_completion_tokens(
    groq_provider: GroqProvider,
) -> None:
    with patch(
        "free_claude_code.providers.openai_chat.request_policy.build_base_request_body"
    ) as mock_convert:
        mock_convert.return_value = {
            "model": "llama-3.3-70b-versatile",
            "messages": [{"role": "user", "content": "x"}],
            "max_completion_tokens": 77,
            "max_tokens": 999,
        }
        body = messages_chat_body(
            groq_provider, make_request(), reasoning=DEFAULT_REASONING_POLICY
        )

    assert body["max_completion_tokens"] == 77
    assert "max_tokens" not in body


def test_build_request_body_preserves_caller_extra_body(
    groq_provider: GroqProvider,
) -> None:
    req = make_request(extra_body={"metadata": {"user": "u1"}})

    body = messages_chat_body(groq_provider, req, reasoning=DEFAULT_REASONING_POLICY)

    eb = body.get("extra_body")
    assert isinstance(eb, dict)
    assert eb.get("metadata") == {"user": "u1"}


@pytest.mark.asyncio
async def test_stream_messages_text(groq_config: ProviderConfig) -> None:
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

    async with scripted_chat(_make_provider, groq_config) as (
        groq_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in groq_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in event.frames
        ]

        assert any(
            '"text_delta"' in event and "Hello back!" in event for event in events
        )


@pytest.mark.asyncio
async def test_stream_messages_reasoning_content(groq_config: ProviderConfig) -> None:
    """reasoning_content deltas are emitted as thinking blocks."""
    req = make_request()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content=None,
                reasoning_content="Thinking...",
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    async with scripted_chat(_make_provider, groq_config) as (
        groq_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in groq_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in event.frames
        ]

        assert any(
            '"thinking_delta"' in event and "Thinking..." in event for event in events
        )


@pytest.mark.asyncio
async def test_cleanup(groq_provider: GroqProvider) -> None:
    await assert_cleanup_closes_client(groq_provider)
