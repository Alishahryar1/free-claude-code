"""Tests for the MiniMax OpenAI-chat provider."""

from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types.chat import ChatCompletionChunk

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import MINIMAX_DEFAULT_BASE
from free_claude_code.core.anthropic.models import Message, MessagesRequest, Tool
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.provider_calls import provider_call
from tests.providers.support import (
    REASONING_OFF,
    SDKStreamDouble,
    immediate_admission,
    make_provider_config,
    profiled_provider,
    reasoning_for,
    sdk_chat_chunk,
)
from tests.stream_contracts import text_content, thinking_content
from tests.wire_payload import array_payload, object_payload


class AsyncStream(SDKStreamDouble[ChatCompletionChunk]):
    def __init__(self, chunks: list[ChatCompletionChunk]):
        self._chunks = chunks
        self.closed = False
        super().__init__(self._iter(), close=self.aclose)

    async def _iter(self) -> AsyncIterator[ChatCompletionChunk]:
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def minimax_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "minimax",
        make_provider_config(
            api_key="test-minimax-key",
            base_url=MINIMAX_DEFAULT_BASE,
        ),
        admission=immediate_admission(),
    )


def _chunk(
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    finish_reason: str | None = None,
) -> ChatCompletionChunk:
    delta = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        tool_calls=None,
    )
    return sdk_chat_chunk(
        SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
            usage=None,
        )
    )


def test_default_base_url() -> None:
    assert MINIMAX_DEFAULT_BASE == "https://api.minimax.io/v1"


def test_init_uses_openai_chat_provider(minimax_provider: OpenAIChatProvider) -> None:
    assert isinstance(minimax_provider, OpenAIChatProvider)
    assert minimax_provider._api_key == "test-minimax-key"
    assert minimax_provider._base_url == MINIMAX_DEFAULT_BASE
    assert minimax_provider._provider_name == "MINIMAX"


def test_build_request_body_requests_split_output_and_max_completion_tokens(
    minimax_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "MiniMax-M3",
            "messages": [Message(role="user", content="Hello")],
            "tools": [
                Tool(
                    name="echo",
                    description="Echo input",
                    input_schema={"type": "object", "properties": {}},
                )
            ],
            "thinking": {"type": "enabled", "budget_tokens": 2048},
        }
    )

    body = minimax_provider._chat._build_request_body(
        request, reasoning=reasoning_for(request)
    )

    assert body["model"] == "MiniMax-M3"
    assert (
        object_payload(object_payload(array_payload(body["tools"])[0])["function"])[
            "name"
        ]
        == "echo"
    )
    assert body["max_completion_tokens"] == ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
    assert "max_tokens" not in body
    assert body["extra_body"] == {"reasoning_split": True}


def test_build_request_body_does_not_invent_unsupported_compute_control(
    minimax_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest(
        model="MiniMax-M3",
        messages=[Message(role="user", content="Hello")],
    )

    body = minimax_provider._chat._build_request_body(request, reasoning=REASONING_OFF)

    assert body["extra_body"] == {"reasoning_split": True}


@pytest.mark.asyncio
async def test_lists_models_from_openai_models_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    minimax_provider: OpenAIChatProvider,
) -> None:
    monkeypatch.setattr(
        minimax_provider._client.models,
        "list",
        AsyncMock(
            return_value=SimpleNamespace(
                data=[
                    SimpleNamespace(id="MiniMax-M3"),
                    SimpleNamespace(id="MiniMax-M2.7"),
                ]
            )
        ),
    )

    assert await minimax_provider.list_model_infos() == frozenset(
        {ProviderModelInfo("MiniMax-M3"), ProviderModelInfo("MiniMax-M2.7")}
    )


@pytest.mark.asyncio
async def test_stream_preserves_reasoning_content(
    minimax_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest(
        model="MiniMax-M3",
        messages=[Message(role="user", content="hi")],
    )
    stream = AsyncStream(
        [
            _chunk(reasoning_content="plan"),
            _chunk(content="done", finish_reason="stop"),
        ]
    )

    with patch.object(
        minimax_provider._client.chat.completions,
        "create",
        new_callable=AsyncMock,
        return_value=stream,
    ) as create:
        events = [
            frame
            async for event in minimax_provider.stream_messages(
                request, provider_call(request.model)
            )
            for frame in event.frames
        ]

    parsed = parse_sse_text("".join(events))
    assert thinking_content(parsed) == "plan"
    assert text_content(parsed) == "done"
    assert create.await_args is not None
    assert create.await_args.kwargs["extra_body"]["reasoning_split"] is True
    assert stream.closed


@pytest.mark.asyncio
async def test_cleanup_closes_openai_client(
    minimax_provider: OpenAIChatProvider,
) -> None:
    minimax_provider._client = MagicMock()
    minimax_provider._client.close = AsyncMock()

    await minimax_provider.cleanup()

    minimax_provider._client.close.assert_awaited_once()
