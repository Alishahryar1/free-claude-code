"""Tests for the Kilo.ai OpenAI-chat provider."""

import json
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types.chat import ChatCompletionChunk

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.response_collection import collect_response
from free_claude_code.config.provider_catalog import KILO_DEFAULT_BASE
from free_claude_code.core.anthropic.models import Message, MessagesRequest
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.json_types import JsonValue
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.kilo import KiloProvider
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.provider_calls import provider_call
from tests.providers.support import (
    SDKStreamDouble,
    immediate_admission,
    make_provider_config,
    reasoning_for,
    sdk_chat_chunk,
)
from tests.providers.test_history_transports import chat_details
from tests.stream_contracts import text_content, thinking_content
from tests.wire_payload import array_payload, object_array, object_payload


@pytest.fixture
def kilo_config():
    return make_provider_config(
        api_key="test_kilo_key",
        base_url=KILO_DEFAULT_BASE,
    )


@pytest.fixture
def kilo_provider(kilo_config: ProviderConfig):
    return KiloProvider(
        kilo_config,
        admission=immediate_admission(provider_name="kilo"),
    )


class AsyncStream(SDKStreamDouble[ChatCompletionChunk]):
    def __init__(self, chunks: list[ChatCompletionChunk]):
        self._chunks = chunks
        self.closed = False
        super().__init__(self._iter(), close=self.aclose)

    async def _iter(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self):
        self.closed = True


def _chunk(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    reasoning_details: Sequence[Mapping[str, JsonValue]] | None = None,
    finish_reason: str | None = None,
):
    delta = SimpleNamespace(
        content=content,
        reasoning=reasoning,
        tool_calls=None,
    )
    if reasoning_details is not None:
        delta.reasoning_details = reasoning_details
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return sdk_chat_chunk(SimpleNamespace(choices=[choice], usage=None))


def test_default_base_url() -> None:
    assert KILO_DEFAULT_BASE == "https://api.kilo.ai/api/gateway"


def test_init_uses_specialized_openai_chat_provider(
    kilo_provider: KiloProvider,
) -> None:
    assert isinstance(kilo_provider, KiloProvider)
    assert isinstance(kilo_provider, OpenAIChatProvider)
    assert kilo_provider._api_key == "test_kilo_key"
    assert kilo_provider._base_url == KILO_DEFAULT_BASE
    assert kilo_provider._provider_name == "KILO"


def test_build_request_body_openai_shape(kilo_provider: KiloProvider) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "anthropic/claude-sonnet-4.5",
            "messages": [Message(role="user", content="Hello")],
            "max_tokens": 100,
        }
    )

    body = kilo_provider._chat._build_request_body(
        request, reasoning=reasoning_for(request)
    )

    assert body["model"] == "anthropic/claude-sonnet-4.5"
    assert array_payload(body["messages"])[0] == {"role": "user", "content": "Hello"}
    assert body["max_tokens"] == 100


def test_build_request_body_forwards_caller_extra_body(
    kilo_provider: KiloProvider,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "extra_body": {"custom_field": "value"},
        }
    )

    body = kilo_provider._chat._build_request_body(
        request, reasoning=reasoning_for(request)
    )

    assert object_payload(body.get("extra_body", {})).get("custom_field") == "value"


@pytest.mark.parametrize(
    "field",
    [
        "model",
        "messages",
        "tools",
        "stream",
        "max_tokens",
        "reasoning",
    ],
)
def test_extra_body_cannot_override_canonical_request_fields(
    kilo_provider: KiloProvider, field: str
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "extra_body": {field: "hijack"},
        }
    )

    with pytest.raises(InvalidRequestError, match=field):
        kilo_provider._chat._build_request_body(
            request, reasoning=reasoning_for(request)
        )


def test_build_request_body_sends_reasoning_object(kilo_provider: KiloProvider) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled", "budget_tokens": 2048},
        }
    )

    body = kilo_provider._chat._build_request_body(
        request, reasoning=reasoning_for(request)
    )

    assert object_payload(body.get("extra_body", {})).get("reasoning") is not None


def test_build_request_body_sends_reasoning_disabled(
    kilo_provider: KiloProvider,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        }
    )

    body = kilo_provider._chat._build_request_body(
        request,
        reasoning=ReasoningPolicy.off(),
    )

    assert object_payload(body["extra_body"])["reasoning"] == {"enabled": False}


def test_build_request_body_omits_raw_opaque_reasoning_on_tool_turn(
    kilo_provider: KiloProvider,
) -> None:
    detail = {
        "type": "reasoning.opaque",
        "data": {"signature": "opaque-value"},
    }
    request = MessagesRequest.model_validate(
        {
            "model": "m",
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "redacted_thinking",
                            "data": json.dumps(detail),
                        },
                        {
                            "type": "tool_use",
                            "id": "call_read",
                            "name": "Read",
                            "input": {},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_read",
                            "content": "contents",
                        }
                    ],
                },
            ],
        }
    )

    body = kilo_provider._chat._build_request_body(
        request,
        reasoning=reasoning_for(request),
    )

    assistant = next(
        msg
        for msg in array_payload(body["messages"])
        if object_payload(msg)["role"] == "assistant"
    )
    assert "reasoning_details" not in object_payload(assistant)
    assert object_array(object_payload(assistant)["tool_calls"])[0]["id"] == "call_read"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reasoning_chunks",
    [
        [
            _chunk(
                reasoning="plan ",
                reasoning_details=[{"type": "reasoning.text", "text": "plan "}],
            )
        ],
        [
            _chunk(reasoning="plan "),
            _chunk(reasoning_details=[{"type": "reasoning.text", "text": "plan "}]),
        ],
    ],
    ids=["same-delta", "cross-delta"],
)
async def test_stream_uses_reasoning_field_without_duplicating_plain_details(
    kilo_provider: KiloProvider,
    reasoning_chunks: list[ChatCompletionChunk],
) -> None:
    encrypted = {"type": "reasoning.encrypted", "data": "opaque"}
    stream = AsyncStream(
        [
            *reasoning_chunks,
            _chunk(reasoning_details=[encrypted]),
            _chunk(content="done", finish_reason="stop"),
        ]
    )
    request = MessagesRequest.model_validate(
        {
            "model": "kilo-auto/free",
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )
    with patch.object(
        kilo_provider._client.chat.completions,
        "create",
        new_callable=AsyncMock,
        return_value=stream,
    ):
        event_text = "".join(
            [
                frame
                async for event in kilo_provider.stream_messages(
                    request, provider_call(request.model)
                )
                for frame in event.frames
            ]
        )

    events = parse_sse_text(event_text)
    assert thinking_content(events) == "plan "
    assert text_content(events) == "done"
    from free_claude_code.core.history_replay import decode_replay, is_replay

    records = []
    for event in events:
        block = event.data.get("content_block", {})
        delta = event.data.get("delta", {})
        value = (
            object_payload(block).get("data")
            if object_payload(block).get("type") == "redacted_thinking"
            else object_payload(delta).get("signature")
            if object_payload(delta).get("type") == "signature_delta"
            else None
        )
        if is_replay(value):
            assert isinstance(value, str)
            details = decode_replay(value).native["reasoning_details"]
            assert isinstance(details, list)
            records.extend(
                detail["data"]
                for detail in details
                if isinstance(detail, dict)
                and detail.get("type") == "reasoning.encrypted"
            )
        elif value is not None:
            records.append(value)
    assert records == [encrypted["data"]]
    assert stream.closed


@pytest.mark.asyncio
async def test_stream_restarts_reasoning_reconciliation_after_early_retry(
    kilo_provider: KiloProvider,
) -> None:
    abandoned = AsyncStream([_chunk(reasoning="discarded ")])
    recovered = AsyncStream(
        [
            _chunk(reasoning_details=[{"type": "reasoning.text", "text": "plan "}]),
            _chunk(content="done", finish_reason="stop"),
        ]
    )
    request = MessagesRequest.model_validate(
        {
            "model": "kilo-auto/free",
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )
    with patch.object(
        kilo_provider._client.chat.completions,
        "create",
        new_callable=AsyncMock,
        side_effect=[abandoned, recovered],
    ) as create:
        event_text = "".join(
            await collect_response(
                kilo_provider.stream_messages(request, provider_call(request.model)),
                protocol="messages",
            )
        )

    events = parse_sse_text(event_text)
    assert thinking_content(events) == "plan "
    assert text_content(events) == "done"
    assert create.await_count == 2
    assert abandoned.closed
    assert recovered.closed


@pytest.mark.asyncio
async def test_stream_hides_readable_reasoning_and_preserves_opaque_when_disabled(
    kilo_provider: KiloProvider,
) -> None:
    stream = AsyncStream(
        [
            _chunk(
                reasoning="plan ",
                reasoning_details=[
                    {"type": "reasoning.text", "text": "plan "},
                    {"type": "reasoning.encrypted", "data": "opaque"},
                ],
            ),
            _chunk(content="done", finish_reason="stop"),
        ]
    )
    request = MessagesRequest.model_validate(
        {
            "model": "kilo-auto/free",
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )
    with patch.object(
        kilo_provider._client.chat.completions,
        "create",
        new_callable=AsyncMock,
        return_value=stream,
    ):
        event_text = "".join(
            [
                frame
                async for event in kilo_provider.stream_messages(
                    request,
                    provider_call(request.model, reasoning=ReasoningPolicy.off()),
                )
                for frame in event.frames
            ]
        )

    events = parse_sse_text(event_text)
    assert thinking_content(events) == ""
    assert text_content(events) == "done"
    carriers = [
        object_payload(event.data["content_block"])["data"]
        for event in events
        if event.event == "content_block_start"
        and object_payload(event.data["content_block"])["type"] == "redacted_thinking"
    ]
    assert len(carriers) == 1
    assert chat_details(carriers[0]) == [
        {"type": "reasoning.text", "text": "plan "},
        {"type": "reasoning.encrypted", "data": "opaque"},
    ]
    assert stream.closed


@pytest.mark.asyncio
async def test_model_list_filters_to_chat_tool_models_with_capabilities(
    monkeypatch: pytest.MonkeyPatch,
    kilo_provider: KiloProvider,
) -> None:
    mock_list = AsyncMock(
        return_value=SimpleNamespace(
            data=[
                {
                    "id": "anthropic/tool-reasoning",
                    "supported_parameters": ["tools", "reasoning"],
                    "architecture": {
                        "input_modalities": ["text", "image"],
                        "output_modalities": ["text"],
                    },
                    "opencode": {"ai_sdk_provider": "anthropic"},
                    "context_length": 200000,
                    "top_provider": {"max_completion_tokens": 16000},
                },
                {
                    "id": "plain-tool",
                    "supported_parameters": ["tool_choice"],
                    "architecture": {"output_modalities": ["text"]},
                    "opencode": {},
                },
                {
                    "id": "missing-optional-metadata",
                    "supported_parameters": ["tools"],
                },
                {
                    "id": "malformed-optional-metadata",
                    "supported_parameters": ["tools", 7],
                    "architecture": {"input_modalities": ["text"]},
                },
                {
                    "id": "chat-only",
                    "supported_parameters": ["reasoning"],
                },
                {
                    "id": "image-output",
                    "supported_parameters": ["tools"],
                    "architecture": {"output_modalities": ["text", "image"]},
                },
                {
                    "id": "responses-only",
                    "supported_parameters": ["tools", "reasoning"],
                    "opencode": {"ai_sdk_provider": "openai"},
                },
                {
                    "id": "missing-tool-metadata",
                    "supported_parameters": None,
                },
            ]
        )
    )
    monkeypatch.setattr(kilo_provider._client.models, "list", mock_list)

    assert await kilo_provider.list_model_infos() == frozenset(
        {
            ProviderModelInfo(
                "anthropic/tool-reasoning",
                supports_thinking=True,
                input_modalities=frozenset(
                    {ModelInputModality.TEXT, ModelInputModality.IMAGE}
                ),
                context_window_tokens=200000,
                max_output_tokens=16000,
            ),
            ProviderModelInfo("plain-tool", supports_thinking=False),
            ProviderModelInfo(
                "missing-optional-metadata",
                supports_thinking=False,
            ),
            ProviderModelInfo(
                "malformed-optional-metadata",
                input_modalities=frozenset({ModelInputModality.TEXT}),
            ),
        }
    )

    mock_list.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        SimpleNamespace(data="not-an-array"),
        SimpleNamespace(data=[SimpleNamespace(id="", supported_parameters=["tools"])]),
    ],
)
async def test_model_list_rejects_malformed_payload(
    monkeypatch: pytest.MonkeyPatch,
    kilo_provider: KiloProvider,
    payload: SimpleNamespace,
) -> None:
    monkeypatch.setattr(
        kilo_provider._client.models, "list", AsyncMock(return_value=payload)
    )

    with pytest.raises(ModelListResponseError, match="KILO model-list"):
        await kilo_provider.list_model_infos()


@pytest.mark.asyncio
async def test_cleanup_closes_openai_client(kilo_provider: KiloProvider) -> None:
    kilo_provider._client = MagicMock()
    kilo_provider._client.close = AsyncMock()

    await kilo_provider.cleanup()

    kilo_provider._client.close.assert_awaited_once()
