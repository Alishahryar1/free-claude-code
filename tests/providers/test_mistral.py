"""Tests for Mistral La Plateforme provider."""

from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from httpx2 import Request, Response
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.reasoning import client_reasoning_policy
from free_claude_code.config.provider_catalog import MISTRAL_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.history_replay import ReplayOrigin
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.mistral import MistralProvider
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
    sdk_chat_chunk,
)
from tests.wire_payload import array_payload, object_array, object_payload


def make_request(**overrides: object) -> MessagesRequest:
    return make_messages_request("devstral-small-latest", **overrides)


@pytest.fixture
def mistral_config() -> ProviderConfig:
    return make_provider_config(
        api_key="test_mistral_key",
        base_url=MISTRAL_DEFAULT_BASE,
    )


@pytest.fixture
def mistral_provider(mistral_config: ProviderConfig) -> MistralProvider:
    return MistralProvider(mistral_config, admission=immediate_admission())


def test_init(mistral_config: ProviderConfig) -> None:
    """Test provider initialization."""
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI", wraps=AsyncOpenAI
    ) as mock_openai:
        provider = MistralProvider(mistral_config, admission=immediate_admission())
        assert_chat_client_created(
            provider,
            mock_openai,
            api_key="test_mistral_key",
            base_url=MISTRAL_DEFAULT_BASE,
        )


def test_default_base_url() -> None:
    assert MISTRAL_DEFAULT_BASE == "https://api.mistral.ai/v1"


@pytest.mark.asyncio
async def test_model_catalog_extracts_exact_input_modalities(
    monkeypatch: pytest.MonkeyPatch,
    mistral_provider: MistralProvider,
) -> None:
    monkeypatch.setattr(
        mistral_provider._client.models,
        "list",
        AsyncMock(
            return_value={
                "data": [
                    {
                        "id": "vision-model",
                        "max_context_length": 131072,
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

    assert await mistral_provider.list_model_infos() == frozenset(
        {
            ProviderModelInfo(
                "vision-model",
                input_modalities=frozenset(
                    {ModelInputModality.TEXT, ModelInputModality.IMAGE}
                ),
                context_window_tokens=131072,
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
    mistral_provider: MistralProvider,
    capabilities: JsonObject | None,
) -> None:
    model: JsonObject = {"id": "model"}
    if capabilities is not None:
        model["capabilities"] = capabilities
    monkeypatch.setattr(
        mistral_provider._client.models,
        "list",
        AsyncMock(return_value={"data": [model]}),
    )

    assert await mistral_provider.list_model_infos() == frozenset(
        {ProviderModelInfo("model")}
    )


def test_build_request_body_basic(mistral_provider: MistralProvider) -> None:
    """Basic request body conversion works for Mistral."""
    req = make_request()
    body = messages_chat_body(mistral_provider, req)

    assert body["model"] == "devstral-small-latest"
    assert object_payload(array_payload(body["messages"])[0])["role"] == "system"
    assert body["reasoning_effort"] == "high"


def test_build_request_body_replays_prior_thinking_as_mistral_chunks(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request(
        system=None,
        messages=[
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Need the tool."},
                    {"type": "text", "text": "Calling the tool."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "echo",
                        "input": {"value": "x"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": "result",
                    }
                ],
            },
        ],
    )

    body = messages_chat_body(mistral_provider, req)

    assert (
        object_payload(array_payload(body["messages"])[0])["reasoning_content"]
        == "Need the tool."
    )
    body = mistral_provider._behavior.prepare_history_body(
        body, ReplayOrigin("MISTRAL", "chat", "", "", "model")
    )
    messages = object_array(body["messages"])
    assistant = messages[0]
    assert "reasoning_content" not in assistant
    assert assistant["content"] == [
        {
            "type": "thinking",
            "thinking": [{"type": "text", "text": "Need the tool."}],
        },
        {"type": "text", "text": "Calling the tool."},
    ]
    assert object_array(assistant["tool_calls"])[0]["id"] == "toolu_1"


def test_build_request_body_preserves_tools_tool_choice_and_params(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request(
        tools=[
            {
                "name": "echo",
                "description": "Echo a value",
                "input_schema": {
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "required": ["value"],
                },
            }
        ],
        tool_choice={"type": "tool", "name": "echo"},
        stop_sequences=["STOP"],
    )

    body = messages_chat_body(mistral_provider, req)

    assert body["max_tokens"] == 100
    assert body["temperature"] == 0.5
    assert body["top_p"] == 0.9
    assert body["stop"] == ["STOP"]
    assert (
        object_payload(object_payload(array_payload(body["tools"])[0])["function"])[
            "name"
        ]
        == "echo"
    )
    assert body["tool_choice"] == {"type": "function", "function": {"name": "echo"}}


def test_build_request_body_reasoning_off_uses_native_none() -> None:
    provider = MistralProvider(
        make_provider_config(
            api_key="test_mistral_key",
            base_url=MISTRAL_DEFAULT_BASE,
        ),
        admission=immediate_admission(),
    )
    req = make_request()
    body = messages_chat_body(provider, req, reasoning=REASONING_OFF)

    assert body["reasoning_effort"] == "none"
    assert all(
        "reasoning_content" not in m for m in object_array(body.get("messages", []))
    )


def test_reasoning_off_keeps_replay_separate_from_new_turn_compute() -> None:
    provider = MistralProvider(
        make_provider_config(
            api_key="test_mistral_key",
            base_url=MISTRAL_DEFAULT_BASE,
        ),
        admission=immediate_admission(),
    )
    req = make_request(
        system=None,
        messages=[
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Hidden."},
                    {"type": "text", "text": "Visible."},
                ],
            },
        ],
    )

    body = messages_chat_body(provider, req, reasoning=REASONING_OFF)

    assert body["reasoning_effort"] == "none"
    assert (
        object_payload(array_payload(body["messages"])[0])["reasoning_content"]
        == "Hidden."
    )
    body = provider._behavior.prepare_history_body(
        body, ReplayOrigin("MISTRAL", "chat", "", "", "model")
    )
    assert object_array(body["messages"])[0]["content"] == [
        {
            "type": "thinking",
            "thinking": [{"type": "text", "text": "Hidden."}],
        },
        {"type": "text", "text": "Visible."},
    ]


@pytest.mark.asyncio
async def test_stream_messages_text(mistral_provider: MistralProvider) -> None:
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

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in mistral_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in event.frames
        ]

        assert any(
            '"text_delta"' in event and "Hello back!" in event for event in events
        )


@pytest.mark.asyncio
async def test_stream_messages_reasoning_content(
    mistral_provider: MistralProvider,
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

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in mistral_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in event.frames
        ]

        assert any(
            '"thinking_delta"' in event and "Thinking..." in event for event in events
        )


@pytest.mark.asyncio
async def test_stream_messages_native_mistral_thinking_chunk(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content=[
                    {
                        "type": "thinking",
                        "thinking": [{"type": "text", "text": "Native thought."}],
                    }
                ],
                reasoning_content=None,
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in mistral_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in event.frames
        ]

    assert any(
        '"thinking_delta"' in event and "Native thought." in event for event in events
    )


@pytest.mark.asyncio
async def test_stream_messages_native_mistral_text_chunk(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content=[{"type": "text", "text": "Native text."}],
                reasoning_content=None,
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in mistral_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in event.frames
        ]

    assert any('"text_delta"' in event and "Native text." in event for event in events)


@pytest.mark.asyncio
async def test_stream_messages_preserves_native_thinking_and_string_text(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request()

    mock_chunk = sdk_chat_chunk(
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content="Visible token.",
                        thinking="Native thought.",
                        reasoning_content=None,
                        tool_calls=None,
                    ),
                    finish_reason="stop",
                ),
            ],
            usage=MagicMock(completion_tokens=2, prompt_tokens=10),
        )
    )

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in mistral_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in event.frames
        ]

    event_text = "\n".join(events)
    assert '"thinking_delta"' in event_text
    assert "Native thought." in event_text
    assert '"text_delta"' in event_text
    assert "Visible token." in event_text


@pytest.mark.asyncio
async def test_stream_messages_preserves_native_reasoning_and_string_text(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request()

    mock_chunk = sdk_chat_chunk(
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content="Visible token.",
                        reasoning="Native reasoning.",
                        reasoning_content=None,
                        tool_calls=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=MagicMock(completion_tokens=2, prompt_tokens=10),
        )
    )

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in mistral_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in event.frames
        ]

    event_text = "\n".join(events)
    assert "Native reasoning." in event_text
    assert "Visible token." in event_text


@pytest.mark.asyncio
async def test_stream_messages_preserves_mixed_native_content_array(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content=[
                    {
                        "type": "thinking",
                        "thinking": [{"type": "text", "text": "Native thought."}],
                    },
                    {"type": "text", "text": "Native text."},
                ],
                reasoning_content=None,
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in mistral_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in event.frames
        ]

    event_text = "\n".join(events)
    assert "Native thought." in event_text
    assert "Native text." in event_text


@pytest.mark.asyncio
async def test_stream_messages_ignores_unknown_native_content_chunks(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content=[
                    {
                        "type": "reference",
                        "reference_ids": ["ref_1"],
                    }
                ],
                reasoning_content=None,
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=1, prompt_tokens=1)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in mistral_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in event.frames
        ]

    event_text = "\n".join(events)
    assert "reference_ids" not in event_text
    assert "message_stop" in event_text


@pytest.mark.asyncio
async def test_stream_messages_suppresses_native_mistral_thinking_when_disabled(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content=[
                    {
                        "type": "thinking",
                        "thinking": [{"type": "text", "text": "Hidden."}],
                    },
                    {"type": "text", "text": "Visible."},
                ],
                reasoning_content=None,
                tool_calls=None,
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = SDKStreamDouble(mock_stream())

        events = [
            frame
            async for event in mistral_provider.stream_messages(
                req, provider_call(req.model, reasoning=REASONING_OFF)
            )
            for frame in event.frames
        ]

    event_text = "\n".join(events)
    assert "Hidden." not in event_text
    assert "Visible." in event_text


@pytest.mark.asyncio
async def test_stream_messages_retries_without_mistral_reasoning_on_rejection(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request(
        system=None,
        messages=[
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Need the tool."},
                    {
                        "type": "tool_use",
                        "id": "toolu_reasoning",
                        "name": "echo",
                        "input": {"value": "FCC_TOOL"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_reasoning",
                        "content": "result",
                    }
                ],
            },
        ],
    )

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content="Recovered", reasoning_content=None, tool_calls=None
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    error = _make_bad_request_error("Unsupported field: reasoning_effort")

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [error, SDKStreamDouble(mock_stream())]

        events = [
            frame
            async for e in mistral_provider.stream_messages(
                req, provider_call(req.model, reasoning=client_reasoning_policy(req))
            )
            for frame in e.frames
        ]

    assert mock_create.await_count == 2
    first_call = mock_create.await_args_list[0].kwargs
    second_call = mock_create.await_args_list[1].kwargs
    assert first_call["reasoning_effort"] == "high"
    assert first_call["messages"][0]["content"][0]["type"] == "thinking"
    assert "reasoning_effort" not in second_call
    assert second_call["messages"] == first_call["messages"]
    assert second_call["messages"][0]["tool_calls"][0]["id"] == "toolu_reasoning"
    assert any("Recovered" in event for event in events)
    assert any("message_stop" in event for event in events)


@pytest.mark.asyncio
async def test_stream_messages_reasoning_retry_preserves_visible_text_and_tools(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request(
        system=None,
        messages=[
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Need the tool."},
                    {"type": "text", "text": "Visible history."},
                    {
                        "type": "tool_use",
                        "id": "toolu_reasoning",
                        "name": "echo",
                        "input": {"value": "FCC_TOOL"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_reasoning",
                        "content": "result",
                    }
                ],
            },
        ],
    )

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="Recovered", reasoning_content=None),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    error = _make_bad_request_error("Unsupported field: reasoning_effort")

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [error, SDKStreamDouble(mock_stream())]

        events = [
            frame
            async for e in mistral_provider.stream_messages(
                req, provider_call(req.model, reasoning=client_reasoning_policy(req))
            )
            for frame in e.frames
        ]

    second_call = mock_create.await_args_list[1].kwargs
    assert second_call["messages"] == mock_create.await_args_list[0].kwargs["messages"]
    assert second_call["messages"][0]["tool_calls"][0]["id"] == "toolu_reasoning"
    assert any("Recovered" in event for event in events)


@pytest.mark.asyncio
async def test_stream_messages_retries_on_mistral_422_reasoning_rejection(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="Recovered", reasoning_content=None),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    error = _StatusError(
        "body.messages.assistant.thinking extra_forbidden",
        status_code=422,
        body={"detail": [{"loc": ["body", "reasoning_effort"]}]},
    )

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [error, SDKStreamDouble(mock_stream())]

        events = [
            frame
            async for e in mistral_provider.stream_messages(
                req, provider_call(req.model, reasoning=client_reasoning_policy(req))
            )
            for frame in e.frames
        ]

    assert mock_create.await_count == 2
    assert "reasoning_effort" not in mock_create.await_args_list[1].kwargs
    assert any("Recovered" in event for event in events)


@pytest.mark.asyncio
async def test_stream_messages_retries_when_model_disables_reasoning_input(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request(
        system=None,
        messages=[
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Need context."},
                    {"type": "text", "text": "Visible history."},
                ],
            }
        ],
    )

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="Recovered", reasoning_content=None),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5, prompt_tokens=10)

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(mock_chunk)

    error = _make_bad_request_error("Reasoning input is not enabled for this model")

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [error, SDKStreamDouble(mock_stream())]

        events = [
            frame
            async for e in mistral_provider.stream_messages(
                req, provider_call(req.model)
            )
            for frame in e.frames
        ]

    assert mock_create.await_count == 2
    second_call = mock_create.await_args_list[1].kwargs
    assert "reasoning_effort" not in second_call
    assert second_call["messages"][0]["content"] == "Visible history."
    assert any("Recovered" in event for event in events)


@pytest.mark.asyncio
async def test_stream_messages_unrelated_bad_request_does_not_retry(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request()
    error = _make_bad_request_error("Unsupported field: top_k")

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = error

        with pytest.raises(ExecutionFailure) as exc_info:
            [
                frame
                async for e in mistral_provider.stream_messages(
                    req, provider_call(req.model)
                )
                for frame in e.frames
            ]

    assert mock_create.await_count == 1
    assert "Invalid request sent to provider" in exc_info.value.message


@pytest.mark.asyncio
async def test_stream_messages_generic_thinking_error_does_not_retry(
    mistral_provider: MistralProvider,
) -> None:
    req = make_request()
    error = _make_bad_request_error("The model was thinking, but top_k is unsupported")

    with patch.object(
        mistral_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = error

        with pytest.raises(ExecutionFailure) as exc_info:
            [
                frame
                async for e in mistral_provider.stream_messages(
                    req, provider_call(req.model)
                )
                for frame in e.frames
            ]

    assert mock_create.await_count == 1
    assert "Invalid request sent to provider" in exc_info.value.message


def test_retry_body_without_reasoning_returns_none(
    mistral_provider: MistralProvider,
) -> None:
    body: JsonObject = {"model": "x", "messages": [{"role": "user", "content": "hi"}]}

    assert (
        mistral_provider._behavior.retry_request_body(
            _make_bad_request_error("Unsupported field: reasoning_effort"), body
        )
        is None
    )


@pytest.mark.asyncio
async def test_cleanup(mistral_provider: MistralProvider) -> None:
    """cleanup closes the OpenAI client."""
    await assert_cleanup_closes_client(mistral_provider)


def _make_bad_request_error(message: str) -> openai.BadRequestError:
    request = Request("POST", "https://api.mistral.ai/v1/chat/completions")
    response = Response(400, request=request)
    body = {"error": {"message": message}}
    return openai.BadRequestError(message, response=response, body=body)


class _StatusError(Exception):
    def __init__(self, message: str, *, status_code: int, body: JsonObject):
        super().__init__(message)
        self.status_code = status_code
        self.body = body
