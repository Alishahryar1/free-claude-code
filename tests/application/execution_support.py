"""Routed requests and controllable providers for execution tests."""

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import override

from free_claude_code.application.execution import ProviderExecutor
from free_claude_code.application.ports import ProviderCall
from free_claude_code.application.routing import (
    ProviderModelCandidate,
    ProviderModelTarget,
    ResolvedModelRoute,
    RoutedChatRequest,
    RoutedGeminiRequest,
    RoutedMessagesRequest,
    RoutedResponsesRequest,
)
from free_claude_code.config.reasoning import ReasoningPreference
from free_claude_code.core.anthropic.models import Message, MessagesRequest
from free_claude_code.core.anthropic.passthrough import NativeMessagesRequest
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.gemini import GeminiRequest
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput


class FakeProvider:
    def __init__(self) -> None:
        self.stream_calls: list[dict[str, object]] = []
        self.stream_close_calls = 0

    def stream_chat(
        self, request: ChatRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        raise AssertionError("Messages test provider received a Chat request")

    def stream_gemini(
        self, request: GeminiRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        raise AssertionError("Messages test provider received a Gemini request")

    def stream_native_messages(
        self,
        request: NativeMessagesRequest,
        call: ProviderCall,
        *,
        reasoning_override: ReasoningPolicy | None,
    ) -> AsyncIterator[StreamOutput]:
        raise AssertionError("Compatibility test provider received a native request")

    async def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        self._record_stream_call(
            request,
            input_tokens=call.input_tokens,
            request_id=call.request_id,
            response_model=call.response_model,
            reasoning=call.reasoning,
        )
        try:
            yield StreamOutput(("event: message_stop\ndata: {}\n\n",))
        finally:
            self.stream_close_calls += 1

    async def stream_responses(
        self, request: OpenAIResponsesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        raise AssertionError("Messages test provider received a Responses request")
        yield StreamOutput(("",))

    def _record_stream_call(
        self,
        request: MessagesRequest | OpenAIResponsesRequest,
        *,
        input_tokens: int,
        request_id: str | None,
        response_model: str | None,
        reasoning: ReasoningPolicy,
    ) -> None:
        self.stream_calls.append(
            {
                "request": request,
                "input_tokens": input_tokens,
                "request_id": request_id,
                "response_model": response_model,
                "reasoning": reasoning,
            }
        )


class ResponsesFakeProvider:
    def __init__(self) -> None:
        self.stream_calls: list[dict[str, object]] = []
        self.stream_close_calls = 0

    async def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        raise AssertionError("Responses test provider received a Messages request")
        yield StreamOutput(("",))

    async def stream_responses(
        self, request: OpenAIResponsesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        self.stream_calls.append(
            {
                "request": request,
                "input_tokens": call.input_tokens,
                "request_id": call.request_id,
                "response_model": call.response_model,
                "reasoning": call.reasoning,
            }
        )
        try:
            yield StreamOutput(("event: response.completed\ndata: {}\n\n",))
        finally:
            self.stream_close_calls += 1


class WaitStep:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()


class EmptyForever:
    pass


class DelayStep:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds


type StreamStep = str | WaitStep | DelayStep | EmptyForever | BaseException


class ControlledProvider(FakeProvider):
    def __init__(self, steps: list[StreamStep]) -> None:
        super().__init__()
        self._steps = steps

    @override
    async def stream_messages(
        self, request: MessagesRequest | OpenAIResponsesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        self._record_stream_call(
            request,
            input_tokens=call.input_tokens,
            request_id=call.request_id,
            response_model=call.response_model,
            reasoning=call.reasoning,
        )
        try:
            for step in self._steps:
                if isinstance(step, str):
                    yield StreamOutput((step,))
                elif isinstance(step, WaitStep):
                    step.started.set()
                    await step.release.wait()
                elif isinstance(step, DelayStep):
                    await asyncio.sleep(step.seconds)
                elif isinstance(step, EmptyForever):
                    while True:
                        yield StreamOutput(("",))
                else:
                    raise step
        finally:
            self.stream_close_calls += 1


def model_target(provider_id: str, provider_model: str) -> ProviderModelTarget:
    return ProviderModelTarget(
        provider_id=provider_id,
        provider_model=provider_model,
        provider_model_ref=f"{provider_id}/{provider_model}",
    )


def stream_routed_request(
    executor: ProviderExecutor,
    wire: str,
    request: RoutedChatRequest
    | RoutedGeminiRequest
    | RoutedMessagesRequest
    | RoutedResponsesRequest,
    *,
    raw_log_payload: Callable[[], object],
    request_id: str,
) -> AsyncIterator[StreamOutput]:
    if wire == "messages":
        assert isinstance(request, RoutedMessagesRequest)
        return executor.stream_messages(
            request, raw_log_payload=raw_log_payload, request_id=request_id
        )
    if wire == "responses":
        assert isinstance(request, RoutedResponsesRequest)
        return executor.stream_responses(
            request, raw_log_payload=raw_log_payload, request_id=request_id
        )
    if wire == "gemini":
        assert isinstance(request, RoutedGeminiRequest)
        return executor.stream_gemini(
            request, raw_log_payload=raw_log_payload, request_id=request_id
        )
    assert wire == "chat" and isinstance(request, RoutedChatRequest)
    return executor.stream_chat(
        request, raw_log_payload=raw_log_payload, request_id=request_id
    )


def routed_messages_request(
    *fallbacks: ProviderModelTarget,
) -> RoutedMessagesRequest:
    request = MessagesRequest(
        model="provider-model",
        messages=[Message(role="user", content="hello")],
    )
    return RoutedMessagesRequest(
        request=request,
        resolved=ResolvedModelRoute(
            original_model="gateway-model",
            primary=model_target("provider", "provider-model"),
            fallbacks=tuple(ProviderModelCandidate(target) for target in fallbacks),
            reasoning_preference=ReasoningPreference.CLIENT,
        ),
        reasoning=ReasoningPolicy.on(),
    )


def routed_responses_request(
    *fallbacks: ProviderModelTarget,
) -> RoutedResponsesRequest:
    request = OpenAIResponsesRequest(
        model="provider-model",
        input=[{"role": "user", "content": "hello"}],
        reasoning={"effort": "high"},
    )
    return RoutedResponsesRequest(
        request=request,
        resolved=ResolvedModelRoute(
            original_model="gateway-model",
            primary=model_target("provider", "provider-model"),
            fallbacks=tuple(ProviderModelCandidate(target) for target in fallbacks),
            reasoning_preference=ReasoningPreference.CLIENT,
        ),
        reasoning=ReasoningPolicy.on(),
    )
