"""Tests for Hugging Face Inference Providers."""

from collections.abc import AsyncIterator
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.provider_catalog import HUGGINGFACE_DEFAULT_BASE
from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.model_capabilities import ModelInputModality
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
    return make_messages_request("openai/gpt-oss-120b:fastest", **overrides)


@pytest.fixture
def huggingface_config() -> ProviderConfig:
    return make_provider_config(
        api_key="test_hf_key",
        base_url=HUGGINGFACE_DEFAULT_BASE,
    )


def _make_provider(huggingface_config: ProviderConfig) -> OpenAIChatProvider:
    return profiled_provider(
        "huggingface", huggingface_config, admission=immediate_admission()
    )


@pytest.fixture
def huggingface_provider(huggingface_config: ProviderConfig) -> OpenAIChatProvider:
    return _make_provider(huggingface_config)


def test_default_base_url_constant() -> None:
    assert HUGGINGFACE_DEFAULT_BASE == "https://router.huggingface.co/v1"


def test_init_uses_default_base_url_and_api_key(
    huggingface_config: ProviderConfig,
) -> None:
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI", wraps=AsyncOpenAI
    ) as mock_openai:
        provider = profiled_provider(
            "huggingface", huggingface_config, admission=immediate_admission()
        )

    assert_chat_client_created(
        provider, mock_openai, api_key="test_hf_key", base_url=HUGGINGFACE_DEFAULT_BASE
    )


def test_init_strips_trailing_slash(huggingface_config: ProviderConfig) -> None:
    config = replace(huggingface_config, base_url=f"{HUGGINGFACE_DEFAULT_BASE}/")

    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = profiled_provider(
            "huggingface", config, admission=immediate_admission()
        )

    assert provider._base_url == HUGGINGFACE_DEFAULT_BASE


@pytest.mark.asyncio
async def test_model_catalog_extracts_exact_input_modalities(
    monkeypatch: pytest.MonkeyPatch,
    huggingface_provider: OpenAIChatProvider,
) -> None:
    monkeypatch.setattr(
        huggingface_provider._client.models,
        "list",
        AsyncMock(
            return_value=SimpleNamespace(
                data=[
                    {
                        "id": "vision-model",
                        "architecture": {
                            "input_modalities": ["text", "image", "audio"]
                        },
                        "providers": [
                            {"status": "live", "context_length": 131072},
                            {"status": "live", "context_length": 131072},
                            {"status": "staging", "context_length": 999999},
                        ],
                    },
                    {
                        "id": "unknown-model",
                        "architecture": {"input_modalities": ["image"]},
                    },
                ]
            )
        ),
    )

    assert await huggingface_provider.list_model_infos() == frozenset(
        {
            ProviderModelInfo(
                "vision-model",
                input_modalities=frozenset(
                    {ModelInputModality.TEXT, ModelInputModality.IMAGE}
                ),
                context_window_tokens=131072,
            ),
            ProviderModelInfo("unknown-model"),
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "providers",
    [
        [],
        [{"status": "staging", "context_length": 131072}],
        [{"status": "live"}],
        [{"status": "live", "context_length": "131072"}],
        [
            {"status": "live", "context_length": 131072},
            {"status": "live", "context_length": 65536},
        ],
    ],
)
async def test_model_catalog_requires_consensus_across_live_huggingface_routes(
    monkeypatch: pytest.MonkeyPatch,
    huggingface_provider: OpenAIChatProvider,
    providers: list[dict[str, object]],
) -> None:
    monkeypatch.setattr(
        huggingface_provider._client.models,
        "list",
        AsyncMock(
            return_value=SimpleNamespace(data=[{"id": "model", "providers": providers}])
        ),
    )

    assert await huggingface_provider.list_model_infos() == frozenset(
        {ProviderModelInfo("model")}
    )


def test_build_request_body_keeps_max_tokens(
    huggingface_provider: OpenAIChatProvider,
) -> None:
    with patch(
        "free_claude_code.providers.openai_chat.request_policy.build_base_request_body"
    ) as mock_convert:
        mock_convert.return_value = {
            "model": "openai/gpt-oss-120b:fastest",
            "messages": [{"role": "user", "name": "alice", "content": "hi"}],
            "max_tokens": 42,
        }

        body = messages_chat_body(
            huggingface_provider, make_request(), reasoning=DEFAULT_REASONING_POLICY
        )

    mock_convert.assert_called_once()
    assert (
        mock_convert.call_args.kwargs["reasoning_replay"]
        is ReasoningReplayMode.REASONING_CONTENT
    )
    assert object_payload(array_payload(body["messages"])[0]).get("name") == "alice"
    assert body["max_tokens"] == 42
    assert "max_completion_tokens" not in body


def test_build_request_body_preserves_caller_extra_body(
    huggingface_provider: OpenAIChatProvider,
) -> None:
    extra_body = {"provider": "auto", "routing": {"bill_to": "my-org"}}
    req = make_request(extra_body=extra_body)

    body = messages_chat_body(
        huggingface_provider, req, reasoning=DEFAULT_REASONING_POLICY
    )

    assert body["extra_body"] == extra_body
    assert body["extra_body"] is not extra_body
    assert object_payload(body["extra_body"])["routing"] is not extra_body["routing"]


@pytest.mark.parametrize(
    "reasoning",
    (
        ReasoningPolicy.off(),
        ReasoningPolicy.on(effort=ReasoningEffort.MAX),
        ReasoningPolicy.on(budget_tokens=4096),
    ),
)
def test_build_request_body_leaves_reasoning_control_to_selected_upstream(
    huggingface_provider: OpenAIChatProvider, reasoning: ReasoningPolicy
) -> None:
    body = messages_chat_body(huggingface_provider, make_request(), reasoning=reasoning)

    assert "reasoning_effort" not in body
    assert "reasoning" not in body
    assert "thinking" not in body
    assert "extra_body" not in body


def test_build_request_body_keeps_prior_thinking_in_native_field(
    huggingface_provider: OpenAIChatProvider,
) -> None:
    req = make_request(
        system=None,
        messages=[
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hidden prior thought"},
                    {"type": "text", "text": "visible answer"},
                ],
            }
        ],
    )

    body = messages_chat_body(
        huggingface_provider, req, reasoning=DEFAULT_REASONING_POLICY
    )

    assert body["messages"] == [
        {
            "role": "assistant",
            "content": "visible answer",
            "reasoning_content": "hidden prior thought",
        }
    ]
    assert (
        object_payload(array_payload(body["messages"])[0])["reasoning_content"]
        == "hidden prior thought"
    )
    assert "hidden prior thought" in str(body)


def test_build_request_body_keeps_top_level_reasoning_in_native_field(
    huggingface_provider: OpenAIChatProvider,
) -> None:
    req = make_request(
        system=None,
        messages=[
            {
                "role": "assistant",
                "content": "visible answer",
                "reasoning_content": "hidden prior reasoning",
            }
        ],
    )

    body = messages_chat_body(
        huggingface_provider, req, reasoning=DEFAULT_REASONING_POLICY
    )

    assert body["messages"] == [
        {
            "role": "assistant",
            "content": "visible answer",
            "reasoning_content": "hidden prior reasoning",
        }
    ]
    assert "hidden prior reasoning" in str(body)


@pytest.mark.asyncio
async def test_stream_messages_text(huggingface_config: ProviderConfig) -> None:
    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content="Hello from Hugging Face",
                reasoning_content=None,
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    async with scripted_chat(_make_provider, huggingface_config) as (
        huggingface_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in huggingface_provider.stream_messages(
                make_request(), provider_call("openai/gpt-oss-120b:fastest")
            )
            for frame in event.frames
        ]

    assert any(
        '"text_delta"' in event and "Hello from Hugging Face" in event
        for event in events
    )


@pytest.mark.asyncio
async def test_stream_messages_reasoning_content(
    huggingface_config: ProviderConfig,
) -> None:
    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content=None,
                reasoning_content="Thinking via router",
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    async with scripted_chat(_make_provider, huggingface_config) as (
        huggingface_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in huggingface_provider.stream_messages(
                make_request(), provider_call("openai/gpt-oss-120b:fastest")
            )
            for frame in event.frames
        ]

    assert any(
        '"thinking_delta"' in event and "Thinking via router" in event
        for event in events
    )


@pytest.mark.asyncio
async def test_cleanup(huggingface_provider: OpenAIChatProvider) -> None:
    await assert_cleanup_closes_client(huggingface_provider)
