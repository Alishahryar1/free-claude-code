"""Request startup retains the conversion it validates before generation."""

from collections.abc import AsyncIterator
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.application.execution import ProviderExecutor
from free_claude_code.application.routing import (
    RoutedMessagesRequest,
    RoutedResponsesRequest,
)
from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.openai_chat import (
    NO_REASONING,
    OpenAIChatProfile,
    OpenAIChatProvider,
    OpenAIChatRequestPolicy,
)
from free_claude_code.providers.openai_codex.provider import OpenAICodexProvider
from tests.application.execution_support import (
    routed_messages_request,
    routed_responses_request,
)
from tests.providers.chat_support import chat_success
from tests.providers.opencode_support import catalog_payload, opencode_with_transports
from tests.providers.responses_support import (
    FakeCodexAuth,
    codex_config,
    complete_stream,
)
from tests.providers.support import immediate_admission, make_provider_config


def _stream(
    executor: ProviderExecutor,
    routed: RoutedMessagesRequest | RoutedResponsesRequest,
    request_id: str,
) -> AsyncIterator[StreamOutput]:
    if isinstance(routed, RoutedMessagesRequest):
        return executor.stream_messages(
            routed, raw_log_payload=dict, request_id=request_id
        )
    return executor.stream_responses(
        routed, raw_log_payload=dict, request_id=request_id
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_executor_converts_chat_request_once(wire: str) -> None:
    generation_calls = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        generation_calls.append(request)
        return chat_success()

    async with AsyncOpenAI(
        api_key="test",
        base_url="https://provider.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    ) as client:
        provider = OpenAIChatProvider(
            make_provider_config(
                api_key="test", base_url="https://provider.invalid/v1"
            ),
            profile=OpenAIChatProfile(
                OpenAIChatRequestPolicy("TEST", ReasoningReplayMode.REASONING_CONTENT),
                NO_REASONING,
            ),
            admission=immediate_admission(),
            client=client,
        )

        executor = ProviderExecutor(AsyncMock(return_value=provider))
        builder_name = (
            "_build_request_body"
            if wire == "messages"
            else "_build_responses_request_body"
        )
        routed = (
            routed_messages_request()
            if wire == "messages"
            else routed_responses_request()
        )
        with patch.object(
            provider._chat,
            builder_name,
            wraps=provider._chat._build_request_body
            if wire == "messages"
            else provider._chat._build_responses_request_body,
        ) as build:
            stream = _stream(executor, routed, "conversion-once")
            output = "".join(
                [frame async for event in stream for frame in event.frames]
            )
        assert "hello" in output
        assert len(generation_calls) == 1
        assert build.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("egress", ["chat", "responses"])
@pytest.mark.parametrize("warm", [False, True])
async def test_executor_converts_selected_opencode_route_once(
    wire: str, egress: str, warm: bool
) -> None:
    provider, generation, catalog = opencode_with_transports(catalog_payload())
    transport = provider._chat if egress == "chat" else provider._responses
    builders = {
        ("chat", "messages"): "_build_request_body",
        ("chat", "responses"): "_build_responses_request_body",
        ("responses", "messages"): "_build_messages_body",
        ("responses", "responses"): "_build_native_body",
    }
    name = builders[egress, wire]
    implementations = {
        ("chat", "messages"): provider._chat._build_request_body,
        ("chat", "responses"): provider._chat._build_responses_request_body,
        ("responses", "messages"): provider._responses._build_messages_body,
        ("responses", "responses"): provider._responses._build_native_body,
    }
    update = {"model": f"{egress}-selector"}
    if wire == "messages":
        messages_route = routed_messages_request()
        routed = replace(
            messages_route, request=messages_route.request.model_copy(update=update)
        )
    else:
        responses_route = routed_responses_request()
        routed = replace(
            responses_route, request=responses_route.request.model_copy(update=update)
        )
    try:
        if warm:
            await provider.list_model_infos()
        with patch.object(
            transport, name, wraps=implementations[egress, wire]
        ) as build:
            executor = ProviderExecutor(AsyncMock(return_value=provider))
            stream = _stream(executor, routed, "opencode-conversion-once")
            assert f"{egress}-ok" in "".join(
                [frame async for event in stream for frame in event.frames]
            )
        assert build.call_count == 1
        assert len(generation) == len(catalog) == 1
    finally:
        await provider.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_executor_converts_subscription_request_once(wire: str) -> None:
    generation = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        generation.append(request)
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=complete_stream("hello"),
        )

    auth = FakeCodexAuth()
    provider = OpenAICodexProvider(
        codex_config(),
        auth=auth,
        admission=immediate_admission(),
        transport=httpx2.MockTransport(reply),
    )
    name = "_build_messages_body" if wire == "messages" else "_build_native_body"
    routed = (
        routed_messages_request() if wire == "messages" else routed_responses_request()
    )
    try:
        with patch.object(
            provider._responses,
            name,
            wraps=provider._responses._build_messages_body
            if wire == "messages"
            else provider._responses._build_native_body,
        ) as build:
            executor = ProviderExecutor(AsyncMock(return_value=provider))
            stream = _stream(executor, routed, "subscription-conversion-once")
            assert auth.access_calls == 0
            assert "hello" in "".join(
                [frame async for event in stream for frame in event.frames]
            )
        assert build.call_count == len(generation) == auth.access_calls == 1
    finally:
        await provider.cleanup()
