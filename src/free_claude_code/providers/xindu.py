"""Xindu's account-scoped model list serves two OpenAI transports."""

from collections.abc import AsyncIterator
from typing import override

from free_claude_code.application.ports import ProviderCall
from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.gemini import GeminiRequest
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.admission import ProviderAdmission
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.openai_chat import (
    NO_REASONING,
    OpenAIChatProfile,
    OpenAIChatProvider,
    OpenAIChatRequestPolicy,
    OpenAIChatTransport,
)
from free_claude_code.providers.openai_responses import OpenAIResponsesTransport

_CHAT_PROFILE = OpenAIChatProfile(
    OpenAIChatRequestPolicy(
        provider_name="XINDU",
        reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
    ),
    NO_REASONING,
)


class XinduProvider(OpenAIChatProvider):
    """Use the resolved upstream model to select a wire for each call."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        admission: ProviderAdmission,
        history_cache: HistoryModeCache | None = None,
    ) -> None:
        if config.api_key is None or config.api_key.strip() == "":
            raise ValueError("Xindu requires XINDU_API_KEY")
        super().__init__(
            config,
            profile=_CHAT_PROFILE,
            admission=admission,
            history_cache=history_cache,
        )
        self._responses = OpenAIResponsesTransport(
            client=self._client,
            admission=admission,
            history_cache=self._history_cache,
            provider_name=self.profile.provider_name,
            read_timeout_s=config.http_read_timeout,
            log_raw_sse_events=config.log_raw_sse_events,
        )

    def _transport_for(
        self, model: str
    ) -> OpenAIChatTransport | OpenAIResponsesTransport:
        return self._responses if model == "gpt-6.3-astra" else self._chat

    @override
    def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        return self._transport_for(request.model).stream_messages(request, call)

    @override
    def stream_chat(
        self, request: ChatRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        return self._transport_for(request.model).stream_chat(request, call)

    @override
    def stream_gemini(
        self, request: GeminiRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        return self._transport_for(request.model).stream_gemini(request, call)

    @override
    def stream_responses(
        self, request: OpenAIResponsesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        return self._transport_for(request.model).stream_responses(request, call)
