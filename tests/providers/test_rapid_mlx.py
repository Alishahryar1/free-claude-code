"""Tests for the Rapid-MLX OpenAI-compatible local provider."""

from collections.abc import AsyncIterator
from unittest.mock import MagicMock, patch

import pytest
from httpx2 import Timeout
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from free_claude_code.config.provider_catalog import RAPID_MLX_DEFAULT_BASE
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.provider_calls import provider_call
from tests.providers.request_factory import make_messages_request
from tests.providers.support import (
    REASONING_OFF,
    SDKStreamDouble,
    assert_chat_client_created,
    immediate_admission,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
    scripted_chat,
    sdk_chat_chunk,
)
from tests.wire_payload import array_payload, object_payload

RAPID_MLX_MODEL = "rapid_mlx/local-model"


def _make_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "rapid_mlx",
        make_provider_config(api_key="rapid-mlx", base_url=RAPID_MLX_DEFAULT_BASE),
        admission=immediate_admission(),
    )


@pytest.fixture
def provider() -> OpenAIChatProvider:
    return _make_provider()


def test_default_base_url_constant() -> None:
    assert RAPID_MLX_DEFAULT_BASE == "http://localhost:8000/v1"


def test_init_uses_openai_chat_client() -> None:
    config = make_provider_config(
        api_key="rapid-mlx",
        base_url="http://localhost:8000/v1/",
        http_read_timeout=600.0,
        http_write_timeout=15.0,
        http_connect_timeout=5.0,
    )
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI", wraps=AsyncOpenAI
    ) as openai_client:
        provider = profiled_provider(
            "rapid_mlx", config, admission=immediate_admission()
        )

    assert provider.profile.provider_name == "Rapid-MLX"
    assert_chat_client_created(
        provider,
        openai_client,
        api_key="rapid-mlx",
        base_url="http://localhost:8000/v1",
    )
    timeout: object = openai_client.call_args.kwargs["timeout"]
    assert isinstance(timeout, Timeout)
    assert (timeout.read, timeout.write, timeout.connect) == (600.0, 15.0, 5.0)


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("http://localhost:8000", "http://localhost:8000/v1"),
        ("http://localhost:8000/", "http://localhost:8000/v1"),
        ("http://localhost:8000/v1", "http://localhost:8000/v1"),
        ("http://localhost:8000/v1/", "http://localhost:8000/v1"),
    ],
)
def test_init_normalizes_openai_base_url(configured: str, expected: str) -> None:
    config = make_provider_config(api_key="rapid-mlx", base_url=configured)
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI"
    ) as openai_client:
        _ = profiled_provider("rapid_mlx", config, admission=immediate_admission())

    assert openai_client.call_args.kwargs["base_url"] == expected


def test_build_request_body_uses_openai_chat_shape(
    provider: OpenAIChatProvider,
) -> None:
    request = make_messages_request(RAPID_MLX_MODEL, max_tokens=None)

    body = messages_chat_body(provider, request)

    assert body["model"] == RAPID_MLX_MODEL
    assert "max_tokens" not in body
    assert object_payload(array_payload(body["messages"])[0])["role"] == "system"
    assert "thinking" not in body


def test_replay_preserves_reasoning_history(
    provider: OpenAIChatProvider,
) -> None:
    request = make_messages_request(
        RAPID_MLX_MODEL,
        system=None,
        messages=[
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "private", "signature": "s"},
                    {"type": "text", "text": "visible"},
                ],
            },
        ],
    )

    body = messages_chat_body(provider, request, reasoning=REASONING_OFF)

    assert object_payload(array_payload(body["messages"])[1])["content"] == "visible"
    assert (
        object_payload(array_payload(body["messages"])[1])["reasoning_content"]
        == "private"
    )
    assert "extra_body" not in body


@pytest.mark.asyncio
async def test_stream_messages_uses_shared_openai_chat_provider() -> None:
    chunk = MagicMock()
    chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content="Hello from Rapid-MLX",
                reasoning_content=None,
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    chunk.usage = MagicMock(prompt_tokens=8, completion_tokens=4)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(chunk)

    async with scripted_chat(_make_provider) as (provider, create):
        create.return_value = SDKStreamDouble(stream())
        output = "".join(
            [
                frame
                async for event in provider.stream_messages(
                    make_messages_request(RAPID_MLX_MODEL),
                    provider_call(RAPID_MLX_MODEL),
                )
                for frame in event.frames
            ]
        )

    assert create.call_args.kwargs["stream"] is True
    assert create.call_args.kwargs["model"] == RAPID_MLX_MODEL
    assert "Hello from Rapid-MLX" in output
    assert parse_sse_text(output)[-1].event == "message_stop"
