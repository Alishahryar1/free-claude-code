"""Tests for Mistral Codestral provider."""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.provider_catalog import CODESTRAL_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject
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
    return make_messages_request("devstral-small-latest", **overrides)


@pytest.fixture
def codestral_config() -> ProviderConfig:
    return make_provider_config(
        api_key="test_codestral_key",
        base_url=CODESTRAL_DEFAULT_BASE,
    )


def _make_provider(codestral_config: ProviderConfig) -> OpenAIChatProvider:
    return profiled_provider(
        "mistral_codestral", codestral_config, admission=immediate_admission()
    )


@pytest.fixture
def codestral_provider(codestral_config: ProviderConfig) -> OpenAIChatProvider:
    return _make_provider(codestral_config)


def test_init(codestral_config: ProviderConfig) -> None:
    """Test provider initialization."""
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI", wraps=AsyncOpenAI
    ) as mock_openai:
        provider = profiled_provider(
            "mistral_codestral",
            codestral_config,
            admission=immediate_admission(),
        )
        assert_chat_client_created(
            provider,
            mock_openai,
            api_key="test_codestral_key",
            base_url=CODESTRAL_DEFAULT_BASE,
        )


def test_default_base_url() -> None:
    assert CODESTRAL_DEFAULT_BASE == "https://codestral.mistral.ai/v1"


def test_build_request_body_basic(codestral_provider: OpenAIChatProvider) -> None:
    """Basic request body conversion works for Codestral."""
    req = make_request()
    body = messages_chat_body(
        codestral_provider, req, reasoning=DEFAULT_REASONING_POLICY
    )

    assert body["model"] == "devstral-small-latest"
    assert object_payload(array_payload(body["messages"])[0])["role"] == "system"


def test_build_request_body_global_disable_blocks_reasoning_mapping() -> None:
    """Global disable disables reasoning replay in the converter."""
    provider = profiled_provider(
        "mistral_codestral",
        make_provider_config(
            api_key="test_codestral_key",
            base_url=CODESTRAL_DEFAULT_BASE,
        ),
        admission=immediate_admission(),
    )
    req = make_request()
    body = messages_chat_body(provider, req, reasoning=DEFAULT_REASONING_POLICY)

    roles = [
        object_payload(m).get("role") for m in array_payload(body.get("messages", []))
    ]
    assert "assistant_reasoning_content" not in roles


@pytest.mark.asyncio
async def test_model_catalog_extracts_exact_input_modalities(
    monkeypatch: pytest.MonkeyPatch,
    codestral_provider: OpenAIChatProvider,
) -> None:
    monkeypatch.setattr(
        codestral_provider._client.models,
        "list",
        AsyncMock(
            return_value={
                "data": [
                    {
                        "id": "vision-model",
                        "capabilities": {
                            "completion_chat": True,
                            "vision": True,
                        },
                    },
                    {
                        "id": "text-model",
                        "capabilities": {
                            "completion_chat": True,
                            "vision": False,
                        },
                    },
                ]
            }
        ),
    )

    assert await codestral_provider.list_model_infos() == frozenset(
        {
            ProviderModelInfo(
                "vision-model",
                input_modalities=frozenset(
                    {ModelInputModality.TEXT, ModelInputModality.IMAGE}
                ),
            ),
            ProviderModelInfo(
                "text-model",
                input_modalities=frozenset({ModelInputModality.TEXT}),
            ),
        }
    )


@pytest.mark.parametrize(
    "capabilities",
    [
        None,
        {},
        {"completion_chat": True},
        {"completion_chat": True, "vision": "yes"},
    ],
)
@pytest.mark.asyncio
async def test_model_catalog_degrades_incomplete_capabilities_to_unknown(
    monkeypatch: pytest.MonkeyPatch,
    codestral_provider: OpenAIChatProvider,
    capabilities: JsonObject | None,
) -> None:
    model: JsonObject = {"id": "model"}
    if capabilities is not None:
        model["capabilities"] = capabilities
    monkeypatch.setattr(
        codestral_provider._client.models,
        "list",
        AsyncMock(return_value={"data": [model]}),
    )

    assert await codestral_provider.list_model_infos() == frozenset(
        {ProviderModelInfo("model")}
    )


@pytest.mark.asyncio
async def test_stream_messages_text(codestral_config: ProviderConfig) -> None:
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

    async with scripted_chat(_make_provider, codestral_config) as (
        codestral_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in codestral_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in event.frames
        ]

        assert any(
            '"text_delta"' in event and "Hello back!" in event for event in events
        )


@pytest.mark.asyncio
async def test_stream_messages_reasoning_content(
    codestral_config: ProviderConfig,
) -> None:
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

    async with scripted_chat(_make_provider, codestral_config) as (
        codestral_provider,
        mock_create,
    ):
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in codestral_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in event.frames
        ]

        assert any(
            '"thinking_delta"' in event and "Thinking..." in event for event in events
        )


@pytest.mark.asyncio
async def test_cleanup(codestral_provider: OpenAIChatProvider) -> None:
    """cleanup closes the OpenAI client."""
    await assert_cleanup_closes_client(codestral_provider)
