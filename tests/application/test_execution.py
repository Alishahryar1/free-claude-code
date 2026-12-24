"""Application-owned provider execution contracts."""

import asyncio
import base64
from collections.abc import AsyncIterator
from typing import override
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.execution import ProviderExecutor
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.ports import ProviderCall
from free_claude_code.application.routing import (
    ProviderModelTarget,
    RoutedMessagesRequest,
)
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic.models import (
    ContentBlockImage,
    ContentBlockText,
    ContentBlockToolResult,
    ContentBlockToolUse,
    Message,
    MessagesRequest,
)
from free_claude_code.core.async_iterators import AsyncCloseable
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import ReasoningCapability, ReasoningPolicy
from free_claude_code.core.stream_delivery import (
    StreamDeliveryState,
    bind_stream_delivery,
)
from free_claude_code.core.stream_output import StreamOutput
from tests.application.execution_support import (
    EmptyForever,
    FakeProvider,
    ResponsesFakeProvider,
    WaitStep,
    model_target,
    routed_messages_request,
    routed_responses_request,
    stream_routed_request,
)
from tests.assertions import (
    cancel_and_assert_cancelled,
    record_extra,
    require_exception_info,
)
from tests.provider_calls import provider_call

EMPTY_FOREVER = EmptyForever()


class DelayStep:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds


type StreamStep = str | WaitStep | DelayStep | EmptyForever | BaseException


class ControlledProvider(FakeProvider):
    def __init__(self, steps: list[StreamStep]) -> None:
        super().__init__()
        self._steps = steps
        self.fallback_availability: list[bool] = []

    @override
    async def stream_messages(
        self, request: MessagesRequest | OpenAIResponsesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        self.fallback_availability.append(call.fallback_available)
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


class FailingValidationProvider(FakeProvider):
    @override
    def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        raise ValueError("invalid provider request")


class ApplicationErrorValidationProvider(FakeProvider):
    def __init__(self, error: InvalidRequestError) -> None:
        super().__init__()
        self._error = error

    @override
    def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        raise self._error


class FailingStreamConstructionProvider(FakeProvider):
    @override
    def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        raise RuntimeError("stream construction failed")


class ExecutionFailureStreamConstructionProvider(FakeProvider):
    def __init__(self, failure: ExecutionFailure) -> None:
        super().__init__()
        self._failure = failure

    @override
    def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        del request
        raise self._failure


class CloseControlledProvider(FakeProvider):
    def __init__(
        self,
        failure: ExecutionFailure,
        *,
        close_wait: WaitStep | None = None,
        close_error: Exception | None = None,
    ) -> None:
        super().__init__()
        self._failure = failure
        self._close_wait = close_wait
        self._close_error = close_error
        self._read = False

    @override
    def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        self._record_stream_call(
            request,
            input_tokens=call.input_tokens,
            request_id=call.request_id,
            response_model=call.response_model,
            reasoning=call.reasoning,
        )
        return self

    def __aiter__(self) -> AsyncIterator[StreamOutput]:
        return self

    async def __anext__(self) -> StreamOutput:
        if self._read:
            raise StopAsyncIteration
        self._read = True
        raise self._failure

    async def aclose(self) -> None:
        self.stream_close_calls += 1
        if self._close_wait is not None:
            self._close_wait.started.set()
            await self._close_wait.release.wait()
        if self._close_error is not None:
            raise self._close_error


@pytest.mark.asyncio
@pytest.mark.parametrize("ingress", ["messages", "responses"])
@pytest.mark.parametrize("unknown_fallback", [False, True])
async def test_fallback_receives_its_own_cached_capability_in_stream(
    ingress: str, unknown_fallback: bool
) -> None:
    seen = []
    resolved = set()

    class MetadataProvider(ControlledProvider):
        @override
        async def stream_messages(
            self, request: MessagesRequest | OpenAIResponsesRequest, call: ProviderCall
        ) -> AsyncIterator[StreamOutput]:
            seen.append(("stream", request.model, call.model_info))
            async for event in super().stream_messages(request, call):
                yield event

        stream_responses = stream_messages

    primary_info = ProviderModelInfo(
        "provider/provider-model", reasoning_capability=ReasoningCapability.NONE
    )
    fallback_info = (
        ProviderModelInfo(
            "fallback/fallback-model", reasoning_capability=ReasoningCapability.REQUIRED
        )
        if not unknown_fallback
        else None
    )
    primary = MetadataProvider(
        [ExecutionFailure(FailureKind.UNAVAILABLE, 503, "unavailable", True)]
    )
    fallback = MetadataProvider(["verdict"])
    providers = {"provider": primary, "fallback": fallback}

    async def resolve(name: str, _api_key_number: int) -> MetadataProvider:
        resolved.add(name)
        return providers[name]

    def lookup(provider_id: str, model_id: str) -> ProviderModelInfo | None:
        assert provider_id in resolved
        return {
            "provider/provider-model": primary_info,
            "fallback/fallback-model": fallback_info,
        }.get(f"{provider_id}/{model_id}")

    executor = ProviderExecutor(
        resolve,
        model_info_lookup=lookup,
    )
    route = (
        routed_messages_request if ingress == "messages" else routed_responses_request
    )
    output = [
        event
        async for event in stream_routed_request(
            executor,
            ingress,
            route(model_target("fallback", "fallback-model")),
            raw_log_payload=dict,
            request_id="capability-fallback",
        )
    ]
    assert output == [StreamOutput(("verdict",))]
    assert seen == [
        ("stream", "provider-model", primary_info),
        ("stream", "fallback-model", fallback_info),
    ]


def _executor_stream(
    provider: FakeProvider,
    *,
    request_id: str,
) -> AsyncIterator[StreamOutput]:
    def resolve_provider(_provider_id: str, _api_key_number: int) -> FakeProvider:
        return provider

    executor = ProviderExecutor(
        AsyncMock(side_effect=resolve_provider),
        token_counter=lambda _messages, _system, _tools: 17,
        settings=Settings(
            auto_prompter_enabled=False,
            auto_restarter_enabled=False,
        ),
    )
    return executor.stream_messages(
        routed_messages_request(),
        raw_log_payload=dict,
        request_id=request_id,
    )


@pytest.mark.asyncio
async def test_executor_routes_native_responses_without_messages_conversion() -> None:
    provider = ResponsesFakeProvider()
    routed = routed_responses_request()
    request = routed.request

    def resolve_provider(
        _provider_id: str, _api_key_number: int
    ) -> ResponsesFakeProvider:
        return provider

    executor = ProviderExecutor(
        AsyncMock(side_effect=resolve_provider),
        responses_token_counter=lambda _request: 23,
    )

    stream = executor.stream_responses(
        routed,
        raw_log_payload=lambda: request.model_dump(mode="json"),
        request_id="req_responses_application",
    )

    assert provider.stream_calls == []
    assert [frame async for chunk in stream for frame in chunk.frames] == [
        "event: response.completed\ndata: {}\n\n"
    ]
    assert provider.stream_calls == [
        {
            "request": request,
            "input_tokens": 23,
            "request_id": "req_responses_application",
            "response_model": "gateway-model",
            "reasoning": ReasoningPolicy.on(),
        }
    ]
    assert provider.stream_close_calls == 1


@pytest.mark.asyncio
async def test_executor_uses_structural_provider_port_and_defers_stream_startup() -> (
    None
):
    provider = FakeProvider()
    routed = routed_messages_request()
    request = routed.request

    def resolve_provider(_provider_id: str, _api_key_number: int) -> FakeProvider:
        return provider

    executor = ProviderExecutor(
        AsyncMock(side_effect=resolve_provider),
        token_counter=lambda _messages, _system, _tools: 17,
    )

    stream = executor.stream_messages(
        routed,
        raw_log_payload=request.model_dump,
        request_id="req_application",
    )

    assert provider.stream_calls == []
    assert [frame async for chunk in stream for frame in chunk.frames] == [
        "event: message_stop\ndata: {}\n\n"
    ]
    assert provider.stream_calls == [
        {
            "request": request,
            "input_tokens": 17,
            "request_id": "req_application",
            "response_model": "gateway-model",
            "reasoning": ReasoningPolicy.on(),
        }
    ]
    assert provider.stream_close_calls == 1


def _execution_failure(
    message: str,
    *,
    retryable: bool = True,
) -> ExecutionFailure:
    return ExecutionFailure(
        kind=FailureKind.OVERLOADED,
        status_code=529,
        message=message,
        retryable=retryable,
    )


def _routed_request_with_large_images(
    *fallbacks: ProviderModelTarget,
) -> RoutedMessagesRequest:
    routed = routed_messages_request(*fallbacks)
    encoded_image = base64.b64encode(bytes(100 * 1024 + 1)).decode("ascii")
    image_source = {
        "type": "base64",
        "media_type": "image/png",
        "data": encoded_image,
    }
    routed.request.messages = [
        Message(
            role="user",
            content=[
                ContentBlockImage(type="image", source=image_source),
            ],
        ),
        Message(
            role="assistant",
            content=[
                ContentBlockToolUse(
                    type="tool_use",
                    id="read-image",
                    name="Read",
                    input={},
                ),
            ],
        ),
        Message(
            role="user",
            content=[
                ContentBlockToolResult(
                    type="tool_result",
                    tool_use_id="read-image",
                    content=[
                        {"type": "image", "source": image_source},
                        {"type": "text", "text": "remaining tool output"},
                    ],
                ),
            ],
        ),
    ]
    return routed


@pytest.mark.asyncio
async def test_primary_success_never_resolves_fallback() -> None:
    primary = FakeProvider()
    fallback = FakeProvider()
    resolved_ids: list[str] = []

    async def resolve(provider_id: str, _api_key_number: int) -> FakeProvider:
        resolved_ids.append(provider_id)
        return {"provider": primary, "fallback": fallback}[provider_id]

    executor = ProviderExecutor(resolve)
    stream = executor.stream_messages(
        routed_messages_request(model_target("fallback", "fallback-model")),
        raw_log_payload=dict,
        request_id="req_primary_success",
    )

    assert [frame async for chunk in stream for frame in chunk.frames] == [
        "event: message_stop\ndata: {}\n\n"
    ]
    assert resolved_ids == ["provider"]
    assert fallback.stream_calls == []


@pytest.mark.asyncio
async def test_retryable_preframe_failure_selects_fallback_after_closing_primary() -> (
    None
):
    order: list[str] = []
    primary = ControlledProvider([_execution_failure("primary overloaded")])
    fallback = ControlledProvider(["fallback-frame"])

    async def resolve(provider_id: str, _api_key_number: int) -> FakeProvider:
        if provider_id == "fallback":
            assert primary.stream_close_calls == 1
            order.append("fallback-resolved")
        return {"provider": primary, "fallback": fallback}[provider_id]

    executor = ProviderExecutor(
        resolve,
        token_counter=lambda _messages, _system, _tools: 17,
        generation_id=7,
    )
    routed = routed_messages_request(model_target("fallback", "fallback-model"))

    with patch(
        "free_claude_code.application.model_fallback.traces.trace_event"
    ) as trace_mock:
        chunks = [
            chunk
            async for chunk in executor.stream_messages(
                routed,
                raw_log_payload=dict,
                request_id="req_fallback",
            )
        ]

    assert chunks == [StreamOutput(("fallback-frame",))]
    assert order == ["fallback-resolved"]
    assert primary.stream_close_calls == 1
    assert fallback.stream_close_calls == 1
    assert primary.fallback_availability == [True]
    assert fallback.fallback_availability == [False]
    fallback_request = fallback.stream_calls[0]["request"]
    assert isinstance(fallback_request, MessagesRequest)
    assert fallback_request.model == "fallback-model"
    assert fallback.stream_calls[0] == {
        "request": fallback_request,
        "input_tokens": 17,
        "request_id": "req_fallback",
        "response_model": "gateway-model",
        "reasoning": ReasoningPolicy.on(),
    }
    events = [call.kwargs for call in trace_mock.call_args_list]
    started = next(
        event
        for event in events
        if event.get("event") == "free_claude_code.model_fallback.started"
    )
    assert started == {
        "stage": "execution",
        "event": "free_claude_code.model_fallback.started",
        "source": "application",
        "request_id": "req_fallback",
        "wire_api": "messages",
        "from_provider_model_ref": "provider/provider-model",
        "to_provider_model_ref": "fallback/fallback-model",
        "from_api_key_number": 1,
        "to_api_key_number": 1,
        "candidate_index": 2,
        "candidate_count": 2,
        "failure_kind": "overloaded",
        "status_code": 529,
        "provider_retryable": True,
        "recovery_action": "restart",
        "recovery_reason": "no_candidate_output",
        "generation_id": 7,
    }
    selected = next(
        event
        for event in events
        if event.get("event") == "free_claude_code.model_fallback.selected"
    )
    assert selected["selected_provider_model_ref"] == "fallback/fallback-model"
    assert selected["candidate_index"] == 2


@pytest.mark.asyncio
async def test_fallback_chain_preserves_exact_last_failure() -> None:
    first = _execution_failure("first")
    second = _execution_failure("second")
    providers = {
        "provider": ControlledProvider([first]),
        "second": ControlledProvider([second]),
    }

    def resolve_provider(provider_id: str, _api_key_number: int) -> ControlledProvider:
        return providers[provider_id]

    executor = ProviderExecutor(
        AsyncMock(side_effect=resolve_provider),
    )
    stream = executor.stream_messages(
        routed_messages_request(model_target("second", "model")),
        raw_log_payload=dict,
        request_id="req_exhausted",
    )

    with pytest.raises(ExecutionFailure) as exc_info:
        await anext(stream)

    assert exc_info.value is second
    assert all(provider.stream_close_calls == 1 for provider in providers.values())


@pytest.mark.asyncio
async def test_multiple_retryable_failures_walk_fallbacks_in_order() -> None:
    providers = {
        "provider": ControlledProvider([_execution_failure("primary")]),
        "second": ControlledProvider([_execution_failure("second")]),
        "third": ControlledProvider(["third-frame"]),
    }
    resolved_ids: list[str] = []

    async def resolve(provider_id: str, _api_key_number: int) -> FakeProvider:
        resolved_ids.append(provider_id)
        return providers[provider_id]

    executor = ProviderExecutor(resolve)
    stream = executor.stream_messages(
        routed_messages_request(
            model_target("second", "second-model"),
            model_target("third", "third-model"),
        ),
        raw_log_payload=dict,
        request_id="req_ordered_fallbacks",
    )

    assert [frame async for chunk in stream for frame in chunk.frames] == [
        "third-frame"
    ]
    assert resolved_ids == ["provider", "second", "third"]
    assert all(provider.stream_close_calls == 1 for provider in providers.values())


@pytest.mark.asyncio
async def test_two_consecutive_503s_retry_large_images_as_text_for_any_candidate() -> (
    None
):
    failure = ExecutionFailure(
        kind=FailureKind.UNAVAILABLE,
        status_code=503,
        message="service unavailable",
        retryable=True,
    )
    primary = ControlledProvider([failure])

    class FailsOnceProvider(FakeProvider):
        @override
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
                if len(self.stream_calls) == 1:
                    raise failure
                yield StreamOutput(("recovered",))
            finally:
                self.stream_close_calls += 1

    fallback = FailsOnceProvider()
    providers = {"provider": primary, "fallback": fallback}

    async def resolve(provider_id: str, _api_key_number: int) -> FakeProvider:
        return providers[provider_id]

    routed = _routed_request_with_large_images(
        model_target("fallback", "fallback-model")
    )
    executor = ProviderExecutor(resolve)
    with patch("free_claude_code.application.execution.logger.warning") as warning:
        stream = executor.stream_messages(
            routed,
            raw_log_payload=dict,
            request_id="req_image_503_fallback",
        )
        assert warning.call_count == 1
        assert [frame async for chunk in stream for frame in chunk.frames] == [
            "recovered"
        ]
        assert warning.call_count == 2

    assert len(fallback.stream_calls) == 2
    original = fallback.stream_calls[0]["request"]
    compacted = fallback.stream_calls[1]["request"]
    assert isinstance(original, MessagesRequest)
    assert isinstance(compacted, MessagesRequest)
    assert isinstance(original.messages[0].content, list)
    assert isinstance(original.messages[0].content[0], ContentBlockImage)
    assert isinstance(compacted.messages[0].content, list)
    direct_image_text = compacted.messages[0].content[0]
    assert isinstance(direct_image_text, ContentBlockText)
    assert "image content unavailable" in direct_image_text.text
    assert isinstance(compacted.messages[2].content, list)
    tool_result = compacted.messages[2].content[0]
    assert isinstance(tool_result, ContentBlockToolResult)
    assert tool_result.tool_use_id == "read-image"
    assert tool_result.content == [
        {
            "type": "text",
            "text": "[Image omitted after repeated upstream 503 responses; "
            "image content unavailable.]",
        },
        {"type": "text", "text": "remaining tool output"},
    ]
    assert primary.stream_close_calls == 1
    assert fallback.stream_close_calls == 2


@pytest.mark.asyncio
async def test_single_503_keeps_images_for_the_next_candidate() -> None:
    primary = ControlledProvider(
        [
            ExecutionFailure(
                kind=FailureKind.UNAVAILABLE,
                status_code=503,
                message="service unavailable",
                retryable=True,
            )
        ]
    )
    fallback = FakeProvider()
    providers = {"provider": primary, "fallback": fallback}

    async def resolve(provider_id: str, _api_key_number: int) -> FakeProvider:
        return providers[provider_id]

    stream = ProviderExecutor(resolve).stream_messages(
        _routed_request_with_large_images(model_target("fallback", "fallback-model")),
        raw_log_payload=dict,
        request_id="req_one_image_503",
    )

    frames = [frame async for chunk in stream for frame in chunk.frames]
    assert len(frames) > 0
    assert len(fallback.stream_calls) == 1
    fallback_request = fallback.stream_calls[0]["request"]
    assert isinstance(fallback_request, MessagesRequest)
    assert isinstance(fallback_request.messages[0].content, list)
    assert isinstance(fallback_request.messages[0].content[0], ContentBlockImage)


@pytest.mark.asyncio
async def test_two_503s_retry_same_model_when_no_fallback_candidate_exists() -> None:
    failure = ExecutionFailure(
        kind=FailureKind.UNAVAILABLE,
        status_code=503,
        message="service unavailable",
        retryable=True,
    )

    class TwiceThenSucceedsProvider(FakeProvider):
        @override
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
                if len(self.stream_calls) < 3:
                    raise failure
                yield StreamOutput(("recovered",))
            finally:
                self.stream_close_calls += 1

    provider = TwiceThenSucceedsProvider()

    async def resolve(_provider_id: str, _api_key_number: int) -> FakeProvider:
        return provider

    stream = ProviderExecutor(resolve).stream_messages(
        _routed_request_with_large_images(),
        raw_log_payload=dict,
        request_id="req_image_503_without_fallback",
    )

    assert [frame async for chunk in stream for frame in chunk.frames] == ["recovered"]
    assert len(provider.stream_calls) == 3
    for call in provider.stream_calls[:2]:
        request = call["request"]
        assert isinstance(request, MessagesRequest)
        assert isinstance(request.messages[0].content, list)
        assert isinstance(request.messages[0].content[0], ContentBlockImage)
    compacted_request = provider.stream_calls[2]["request"]
    assert isinstance(compacted_request, MessagesRequest)
    assert isinstance(compacted_request.messages[0].content, list)
    assert isinstance(compacted_request.messages[0].content[0], ContentBlockText)


@pytest.mark.asyncio
async def test_non_503_failure_resets_consecutive_image_503_count() -> None:
    failures = [
        ExecutionFailure(
            kind=FailureKind.UNAVAILABLE,
            status_code=status,
            message=f"upstream {status}",
            retryable=True,
        )
        for status in (503, 502, 503)
    ]
    providers = {
        provider_id: ControlledProvider([failure])
        for provider_id, failure in zip(
            ("provider", "second", "third"), failures, strict=True
        )
    }

    async def resolve(provider_id: str, _api_key_number: int) -> ControlledProvider:
        return providers[provider_id]

    stream = ProviderExecutor(resolve).stream_messages(
        _routed_request_with_large_images(
            model_target("second", "second-model"),
            model_target("third", "third-model"),
        ),
        raw_log_payload=dict,
        request_id="req_nonconsecutive_image_503s",
    )

    with pytest.raises(ExecutionFailure) as exc_info:
        await anext(stream)

    assert exc_info.value is failures[-1]
    third_request = providers["third"].stream_calls[0]["request"]
    assert isinstance(third_request, MessagesRequest)
    assert isinstance(third_request.messages[0].content, list)
    assert isinstance(third_request.messages[0].content[0], ContentBlockImage)


@pytest.mark.asyncio
async def test_empty_primary_completion_does_not_select_fallback() -> None:
    primary = ControlledProvider([])
    fallback = FakeProvider()
    resolved_ids: list[str] = []

    async def resolve(provider_id: str, _api_key_number: int) -> FakeProvider:
        resolved_ids.append(provider_id)
        return {"provider": primary, "fallback": fallback}[provider_id]

    executor = ProviderExecutor(resolve)
    stream = executor.stream_messages(
        routed_messages_request(model_target("fallback", "model")),
        raw_log_payload=dict,
        request_id="req_empty_primary",
    )

    assert [frame async for chunk in stream for frame in chunk.frames] == []
    assert resolved_ids == ["provider"]
    assert primary.stream_close_calls == 1


@pytest.mark.asyncio
async def test_unexpected_primary_failure_does_not_select_fallback() -> None:
    primary = ControlledProvider([RuntimeError("unexpected")])
    fallback = FakeProvider()
    resolved_ids: list[str] = []

    async def resolve(provider_id: str, _api_key_number: int) -> FakeProvider:
        resolved_ids.append(provider_id)
        return {"provider": primary, "fallback": fallback}[provider_id]

    executor = ProviderExecutor(resolve)
    stream = executor.stream_messages(
        routed_messages_request(model_target("fallback", "model")),
        raw_log_payload=dict,
        request_id="req_unexpected_primary",
    )

    with pytest.raises(RuntimeError, match="unexpected"):
        await anext(stream)

    assert resolved_ids == ["provider"]
    assert primary.stream_close_calls == 1


@pytest.mark.asyncio
async def test_invalid_none_stream_remains_terminal() -> None:
    primary = FakeProvider()
    fallback = FakeProvider()
    resolved_ids: list[str] = []

    async def resolve(provider_id: str, _api_key_number: int) -> FakeProvider:
        resolved_ids.append(provider_id)
        return {"provider": primary, "fallback": fallback}[provider_id]

    executor = ProviderExecutor(resolve)
    with patch.object(primary, "stream_messages", return_value=None):
        stream = executor.stream_messages(
            routed_messages_request(model_target("fallback", "model")),
            raw_log_payload=dict,
            request_id="req_invalid_stream",
        )
        with pytest.raises(TypeError):
            await anext(stream)

    assert resolved_ids == ["provider"]
    assert fallback.stream_calls == []


@pytest.mark.parametrize("failure_kind", tuple(FailureKind))
@pytest.mark.asyncio
async def test_nonretryable_provider_failure_selects_fallback_before_first_frame(
    failure_kind: FailureKind,
) -> None:
    primary_failure = ExecutionFailure(
        kind=failure_kind,
        status_code=500,
        message="provider rejected candidate",
        retryable=False,
    )
    primary = ControlledProvider([primary_failure])
    fallback = ControlledProvider(["fallback-frame"])
    resolved_ids: list[str] = []

    async def resolve(provider_id: str, _api_key_number: int) -> FakeProvider:
        resolved_ids.append(provider_id)
        return {"provider": primary, "fallback": fallback}[provider_id]

    executor = ProviderExecutor(resolve)
    stream = executor.stream_messages(
        routed_messages_request(model_target("fallback", "model")),
        raw_log_payload=dict,
        request_id="req_rejected",
    )

    with patch(
        "free_claude_code.application.model_fallback.traces.trace_event"
    ) as trace_mock:
        chunks = [chunk async for chunk in stream]

    assert chunks == [StreamOutput(("fallback-frame",))]
    assert resolved_ids == ["provider", "fallback"]
    fallback_started = next(
        call.kwargs
        for call in trace_mock.call_args_list
        if call.kwargs.get("event") == "free_claude_code.model_fallback.started"
    )
    assert fallback_started["failure_kind"] == failure_kind.value
    assert fallback_started["provider_retryable"] is False


@pytest.mark.asyncio
async def test_primary_canonical_startup_failure_selects_fallback() -> None:
    primary_failure = ExecutionFailure(
        kind=FailureKind.CONTEXT_WINDOW_EXCEEDED,
        status_code=400,
        message="primary context exceeded",
        retryable=False,
    )
    primary = ExecutionFailureStreamConstructionProvider(primary_failure)
    fallback = ControlledProvider(["fallback-frame"])
    providers = {"provider": primary, "fallback": fallback}

    def resolve_provider(provider_id: str, _api_key_number: int) -> FakeProvider:
        return providers[provider_id]

    executor = ProviderExecutor(
        AsyncMock(side_effect=resolve_provider),
    )

    stream = executor.stream_messages(
        routed_messages_request(model_target("fallback", "fallback-model")),
        raw_log_payload=dict,
        request_id="req_startup_fallback",
    )

    assert [frame async for chunk in stream for frame in chunk.frames] == [
        "fallback-frame"
    ]
    assert primary.stream_calls == []
    fallback_request = fallback.stream_calls[0]["request"]
    assert isinstance(fallback_request, MessagesRequest)
    assert fallback_request.model == "fallback-model"


@pytest.mark.asyncio
async def test_nonretryable_stream_construction_failure_selects_fallback() -> None:
    primary_failure = ExecutionFailure(
        kind=FailureKind.PERMISSION,
        status_code=403,
        message="provider denied candidate",
        retryable=False,
    )
    primary = ExecutionFailureStreamConstructionProvider(primary_failure)
    fallback = ControlledProvider(["fallback-frame"])
    providers = {"provider": primary, "fallback": fallback}

    def resolve_provider(provider_id: str, _api_key_number: int) -> FakeProvider:
        return providers[provider_id]

    executor = ProviderExecutor(
        AsyncMock(side_effect=resolve_provider),
    )
    stream = executor.stream_messages(
        routed_messages_request(model_target("fallback", "model")),
        raw_log_payload=dict,
        request_id="req_construction_failure",
    )

    assert [frame async for chunk in stream for frame in chunk.frames] == [
        "fallback-frame"
    ]
    assert fallback.stream_calls[0]["request_id"] == "req_construction_failure"


@pytest.mark.asyncio
async def test_failure_after_first_frame_never_selects_fallback() -> None:
    primary_failure = _execution_failure("after frame")
    primary = ControlledProvider(["first-frame", primary_failure])
    fallback = FakeProvider()
    resolved_ids: list[str] = []

    async def resolve(provider_id: str, _api_key_number: int) -> FakeProvider:
        resolved_ids.append(provider_id)
        return {"provider": primary, "fallback": fallback}[provider_id]

    executor = ProviderExecutor(resolve)
    stream = executor.stream_messages(
        routed_messages_request(model_target("fallback", "model")),
        raw_log_payload=dict,
        request_id="req_committed",
    )
    state = StreamDeliveryState()
    with bind_stream_delivery(state):
        assert await anext(stream) == StreamOutput(("first-frame",))
        state.release_content()
        with pytest.raises(ExecutionFailure) as exc_info:
            await anext(stream)

    assert exc_info.value is primary_failure
    assert resolved_ids == ["provider"]


@pytest.mark.asyncio
async def test_lazy_fallback_startup_application_error_stops_unchanged() -> None:
    primary = ControlledProvider([_execution_failure("primary")])
    startup_error = InvalidRequestError("fallback is misconfigured")
    fallback = ApplicationErrorValidationProvider(startup_error)
    providers = {"provider": primary, "fallback": fallback}

    def resolve_provider(provider_id: str, _api_key_number: int) -> FakeProvider:
        return providers[provider_id]

    executor = ProviderExecutor(
        AsyncMock(side_effect=resolve_provider),
    )
    stream = executor.stream_messages(
        routed_messages_request(model_target("fallback", "model")),
        raw_log_payload=dict,
        request_id="req_startup",
    )

    with pytest.raises(InvalidRequestError) as exc_info:
        await anext(stream)

    assert exc_info.value is startup_error
    assert primary.stream_close_calls == 1
    assert fallback.stream_calls == []


@pytest.mark.asyncio
async def test_candidate_requests_are_isolated_from_provider_mutation() -> None:
    class MutatingProvider(ControlledProvider):
        @override
        async def stream_messages(
            self, request: MessagesRequest | OpenAIResponsesRequest, call: ProviderCall
        ) -> AsyncIterator[StreamOutput]:
            assert isinstance(request, MessagesRequest)
            request.messages[0].content = "mutated"
            async for chunk in super().stream_messages(request, call):
                yield chunk

    primary = MutatingProvider([_execution_failure("primary")])
    fallback = FakeProvider()
    providers = {"provider": primary, "fallback": fallback}
    routed = routed_messages_request(model_target("fallback", "model"))

    def resolve_provider(provider_id: str, _api_key_number: int) -> FakeProvider:
        return providers[provider_id]

    executor = ProviderExecutor(
        AsyncMock(side_effect=resolve_provider),
    )

    assert (
        len(
            [
                chunk
                async for chunk in executor.stream_messages(
                    routed,
                    raw_log_payload=dict,
                    request_id="req_isolated",
                )
            ]
        )
        > 0
    )
    fallback_request = fallback.stream_calls[0]["request"]
    assert isinstance(fallback_request, MessagesRequest)
    assert fallback_request.messages[0].content == "hello"
    assert routed.request.messages[0].content == "hello"


@pytest.mark.asyncio
async def test_closing_executor_stream_closes_provider_stream_once() -> None:
    provider = FakeProvider()
    routed = routed_messages_request()

    def resolve_provider(_provider_id: str, _api_key_number: int) -> FakeProvider:
        return provider

    executor = ProviderExecutor(
        AsyncMock(side_effect=resolve_provider),
        token_counter=lambda _messages, _system, _tools: 17,
    )
    stream = executor.stream_messages(
        routed,
        raw_log_payload=dict,
        request_id="req_early_close",
    )

    assert await anext(stream) == StreamOutput(("event: message_stop\ndata: {}\n\n",))
    assert isinstance(stream, AsyncCloseable)
    await stream.aclose()

    assert provider.stream_close_calls == 1


@pytest.mark.asyncio
async def test_stream_construction_failure_remains_deferred_to_iteration() -> None:
    provider = FailingStreamConstructionProvider()
    fallback = FakeProvider()
    resolved_ids: list[str] = []

    async def resolve(provider_id: str, _api_key_number: int) -> FakeProvider:
        resolved_ids.append(provider_id)
        return {"provider": provider, "fallback": fallback}[provider_id]

    executor = ProviderExecutor(
        resolve,
        token_counter=lambda _messages, _system, _tools: 17,
    )

    stream = executor.stream_messages(
        routed_messages_request(model_target("fallback", "model")),
        raw_log_payload=dict,
        request_id="req_deferred_construction",
    )

    with pytest.raises(RuntimeError, match="stream construction failed"):
        await anext(stream)

    assert resolved_ids == ["provider"]


@pytest.mark.asyncio
async def test_executor_validation_is_deferred_until_iteration() -> None:
    provider = FailingValidationProvider()
    token_counter = MagicMock(return_value=17)

    def resolve_provider(
        _provider_id: str, _api_key_number: int
    ) -> FailingValidationProvider:
        return provider

    executor = ProviderExecutor(
        AsyncMock(side_effect=resolve_provider),
        token_counter=token_counter,
    )

    stream = executor.stream_messages(
        routed_messages_request(),
        raw_log_payload=dict,
        request_id="req_application",
    )
    token_counter.assert_called_once()
    with pytest.raises(ValueError, match="invalid provider request"):
        await anext(stream)
    assert provider.stream_calls == []


@pytest.mark.asyncio
async def test_cleanup_warning_names_preserved_provider_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    failure = _execution_failure("primary overloaded")
    provider = CloseControlledProvider(
        failure,
        close_error=RuntimeError("close failed"),
    )
    stream = _executor_stream(
        provider,
        request_id="req_close_failure_trace",
    )

    with pytest.raises(ExecutionFailure) as exc_info:
        await anext(stream)

    assert exc_info.value is failure
    warnings = [record for record in caplog.records if record.levelname == "WARNING"]
    assert len(warnings) == 1
    assert record_extra(warnings[0])["event"] == "stream.input.close_failed"
    assert record_extra(warnings[0])["owner"] == "model_fallback"
    assert record_extra(warnings[0])["source"] == "application"
    assert record_extra(warnings[0])["close_exc_type"] == "RuntimeError"
    assert record_extra(warnings[0])["preserved_exc_type"] == "ExecutionFailure"
    assert str(require_exception_info(warnings[0].exc_info)[1]) == "close failed"


@pytest.mark.asyncio
async def test_provider_owned_timeout_is_not_reclassified() -> None:
    provider = ControlledProvider([TimeoutError("provider-owned timeout")])
    stream = _executor_stream(
        provider,
        request_id="req_provider_timeout",
    )

    with pytest.raises(TimeoutError, match="provider-owned timeout"):
        await anext(stream)

    assert provider.stream_close_calls == 1


@pytest.mark.asyncio
async def test_cancelling_progress_wait_remains_cancellation() -> None:
    wait = WaitStep()
    provider = ControlledProvider([wait])
    fallback = FakeProvider()
    resolved_ids: list[str] = []

    async def resolve(provider_id: str, _api_key_number: int) -> FakeProvider:
        resolved_ids.append(provider_id)
        return {"provider": provider, "fallback": fallback}[provider_id]

    executor = ProviderExecutor(
        resolve,
    )
    stream = executor.stream_messages(
        routed_messages_request(model_target("fallback", "model")),
        raw_log_payload=dict,
        request_id="req_cancelled_progress",
    )
    task = asyncio.ensure_future(anext(stream))
    await wait.started.wait()

    await cancel_and_assert_cancelled(task)

    assert provider.stream_close_calls == 1
    assert resolved_ids == ["provider"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_fallback_waits_for_provider_cleanup_and_obeys_cancellation(
    cancel: bool,
) -> None:
    close_wait = WaitStep()
    primary = CloseControlledProvider(
        _execution_failure("primary overloaded"), close_wait=close_wait
    )
    fallback = FakeProvider()
    resolve = AsyncMock(side_effect=[primary, fallback])
    stream = ProviderExecutor(resolve).stream_messages(
        routed_messages_request(model_target("fallback", "model")),
        raw_log_payload=dict,
        request_id="cleanup-wait",
    )

    async def read() -> StreamOutput:
        return await anext(stream)

    async with asyncio.timeout(2):
        async with asyncio.TaskGroup() as group:
            reading = group.create_task(read())
            await close_wait.started.wait()
            assert not reading.done()
            assert resolve.await_count == 1
            assert fallback.stream_calls == []
            if cancel:
                await cancel_and_assert_cancelled(reading)
                assert resolve.await_count == 1
            else:
                close_wait.release.set()
                assert await reading == StreamOutput(
                    ("event: message_stop\ndata: {}\n\n",)
                )
                assert resolve.await_count == 2
    assert isinstance(stream, AsyncCloseable)
    await stream.aclose()
    assert primary.stream_close_calls == 1
    assert fallback.stream_close_calls == (0 if cancel else 1)


@pytest.mark.asyncio
async def test_empty_chunks_allow_caller_cancellation() -> None:
    provider = ControlledProvider([EMPTY_FOREVER])
    stream = _executor_stream(provider, request_id="empty-stream-cancel")
    async with asyncio.timeout(2):
        task = asyncio.ensure_future(anext(stream))
        await asyncio.sleep(0)
        assert not task.done()
        assert len(provider.stream_calls) > 0
        await cancel_and_assert_cancelled(task)
    assert provider.stream_close_calls == 1


def test_provider_call_repr_omits_client_headers() -> None:
    call = provider_call("model", request_headers={"x-api-key": "client-secret"})

    assert "client-secret" not in repr(call)
