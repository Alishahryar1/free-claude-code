"""Search tool requests and provider selections for API tests."""

import asyncio
from collections.abc import AsyncIterator
from typing import override
from unittest.mock import AsyncMock

from free_claude_code.api.handlers import MessagesHandler
from free_claude_code.application.ports import ProviderCall
from free_claude_code.application.routing import (
    ModelRouter,
    ProviderModelTarget,
    ResolvedModelRoute,
    RoutedMessagesRequest,
)
from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.config.reasoning import ReasoningPreference
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic.models import Message, MessagesRequest, Tool
from free_claude_code.core.anthropic.streaming import format_sse_event
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput, call_references
from tests.web_tools_support import StubWebToolsClient

SEARCH_PROVIDER_IDS = tuple(PROVIDER_CATALOG)


class FixedProviderModelRouter(ModelRouter):
    """Test double that pins provider identity."""

    def __init__(
        self,
        settings: Settings,
        provider_id: str,
        *,
        provider_model: str | None = None,
    ) -> None:
        super().__init__(settings)
        self._fixed_provider_id = provider_id
        self._fixed_provider_model = provider_model

    @override
    def resolve_messages_request(
        self, request: MessagesRequest
    ) -> RoutedMessagesRequest:
        provider_model = (
            self._fixed_provider_model
            if self._fixed_provider_model not in (None, "")
            else request.model
        )
        target = ProviderModelTarget(
            provider_id=self._fixed_provider_id,
            provider_model=provider_model,
            provider_model_ref=f"{self._fixed_provider_id}/{provider_model}",
        )
        resolved = ResolvedModelRoute(
            original_model=request.model,
            primary=target,
            fallbacks=(),
            reasoning_preference=ReasoningPreference.OFF,
        )
        routed = request.model_copy(deep=True)
        routed.model = resolved.primary.provider_model
        return RoutedMessagesRequest(
            request=routed,
            resolved=resolved,
            reasoning=ReasoningPolicy.off(),
        )


class ScriptedSelectionProvider:
    """One-stream provider double for the automatic WebSearch decision."""

    def __init__(
        self,
        events: list[str],
        *,
        failure: ExecutionFailure | None = None,
        failure_after_events: bool = False,
        wait_for: asyncio.Event | None = None,
        calls_complete: bool = True,
    ) -> None:
        self.events = events
        self.failure = failure
        self.failure_after_events = failure_after_events
        self.wait_for = wait_for
        self.calls_complete = calls_complete
        self.started = asyncio.Event()
        self.requests: list[MessagesRequest] = []
        self.stream_kwargs: list[dict[str, object]] = []
        self.close_count = 0

    async def stream_responses(
        self, request: OpenAIResponsesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        raise AssertionError("Web-search selection received a Responses request")
        yield StreamOutput(("",))

    async def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        self.requests.append(request)
        self.stream_kwargs.append(
            {
                "input_tokens": call.input_tokens,
                "request_id": call.request_id,
                "response_model": call.response_model,
                "reasoning": call.reasoning,
            }
        )
        self.started.set()
        try:
            if self.wait_for is not None:
                await self.wait_for.wait()
            if self.failure is not None and not self.failure_after_events:
                raise self.failure
            for event in self.events:
                yield StreamOutput(
                    (event,),
                    call_references((event,)) if self.calls_complete else (),
                )
            if self.failure is not None:
                raise self.failure
        finally:
            self.close_count += 1


def provider_text_events(text: str, *, stop_reason: str = "end_turn") -> list[str]:
    return [
        format_sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_provider",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": "gateway-model",
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 11, "output_tokens": 1},
                },
            },
        ),
        format_sse_event(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        format_sse_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            },
        ),
        format_sse_event(
            "content_block_stop", {"type": "content_block_stop", "index": 0}
        ),
        format_sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 3},
            },
        ),
        format_sse_event("message_stop", {"type": "message_stop"}),
    ]


def automatic_search_request(
    *,
    stream: bool = True,
    tool: Tool | None = None,
    tool_choice: JsonObject | None = None,
) -> MessagesRequest:
    return MessagesRequest(
        model="claude-haiku-4-5-20251001",
        max_tokens=100,
        stream=stream,
        messages=[
            Message(role="user", content="Prompt text must not become the query")
        ],
        tools=[
            tool
            if tool is not None
            else Tool(name="web_search", type="web_search_20250305")
        ],
        tool_choice={"type": "auto"} if tool_choice is None else tool_choice,
    )


def automatic_search_service(
    provider: ScriptedSelectionProvider,
    *,
    settings: Settings | None = None,
) -> MessagesHandler:
    effective_settings = settings if settings is not None else Settings()

    def resolve_provider(_: str, _api_key_number: int) -> ScriptedSelectionProvider:
        return provider

    return MessagesHandler(
        effective_settings,
        provider_resolver=AsyncMock(side_effect=resolve_provider),
        model_router=FixedProviderModelRouter(
            effective_settings,
            SEARCH_PROVIDER_IDS[0],
            provider_model="upstream-model",
        ),
        web_tools=StubWebToolsClient(),
    )
