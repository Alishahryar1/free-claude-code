"""Shared OpenAI Responses execution over the official SDK."""

import uuid
from collections.abc import (
    AsyncIterator,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import aclosing
from functools import partial
from typing import cast, override

import httpx2
from openai import AsyncOpenAI, AsyncStream
from openai.types.responses import ResponseInputParam, ResponseStreamEvent
from openai.types.responses.response_create_params import ResponseCreateParamsStreaming

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.ports import ProviderCall
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.chat_completions.request import (
    ChatRequest,
    chat_responses_body,
)
from free_claude_code.core.chat_completions.responses_stream import ChatResponsesStream
from free_claude_code.core.diagnostics import extract_upstream_error_detail
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.gemini import GeminiConversionError, GeminiRequest
from free_claude_code.core.gemini.request import build_gemini_responses_request
from free_claude_code.core.gemini.responses_stream import GeminiResponsesStream
from free_claude_code.core.json_types import JsonObject, normalize_empty_array_field
from free_claude_code.core.openai_responses import (
    OpenAIResponsesRequest,
    ResponsesConversionError,
    ResponsesProviderStream,
    ResponsesStreamFailure,
    ResponsesToolAdapter,
    ResponsesToolCallBuffer,
    ResponsesToolPolicy,
    build_native_responses_request,
    build_responses_provider_request,
    responses_stream_failure_from_event,
)
from free_claude_code.core.openai_tool_names import OpenAIToolNameCodec
from free_claude_code.core.reasoning import ReasoningControl, ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput, completed_output
from free_claude_code.core.text import text_or
from free_claude_code.providers.admission import ProviderAdmission
from free_claude_code.providers.attempt_loop import (
    AttemptContext,
    AttemptPlan,
    FailureReporting,
    TransportAttempt,
    run_attempts,
)
from free_claude_code.providers.canonical_failures import (
    context_window_exceeded_provider_failure,
    is_context_window_error_code,
    reports_context_window_incomplete,
)
from free_claude_code.providers.endpoint import RequestEndpoint
from free_claude_code.providers.endpoint_types import EndpointContext
from free_claude_code.providers.failure_classification import classify
from free_claude_code.providers.history_negotiation import (
    HistoryModeCache,
    resolve_history_overrides,
)
from free_claude_code.providers.history_replay import (
    normalize_messages_history,
    replay_origin,
    validate_history,
)
from free_claude_code.providers.http import (
    ProviderAttemptScope,
)
from free_claude_code.providers.openai_client import (
    OpenAIRequestClient,
    snapshot_headers,
)
from free_claude_code.providers.openai_stream import OpenAIStreamAdapter
from free_claude_code.providers.reasoning_compatibility import (
    ReasoningCorrection,
    prepare_messages_reasoning,
)
from free_claude_code.providers.recovery_errors import RetryableProviderProtocolError
from free_claude_code.providers.request_correction import (
    CorrectionStep,
    RequestCorrector,
)

from .presentation import (
    MessagesResponsesPresenter,
    NativeResponsesPresenter,
    ResponsesPresenterFactory,
    ResponsesStreamPresenter,
)

type ResponsesEventAdapter = Callable[[str, JsonObject], JsonObject]


class _TruncatedResponsesStream(RetryableProviderProtocolError):
    """A Responses stream ended without a terminal lifecycle event."""


class OpenAIResponsesTransport:
    """Execute public Responses requests with provider-owned retry semantics."""

    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        admission: ProviderAdmission,
        history_cache: HistoryModeCache | None = None,
        provider_name: str,
        read_timeout_s: float,
        log_raw_sse_events: bool,
        endpoint_transport: httpx2.AsyncBaseTransport | None = None,
        event_adapter_factory: Callable[[], ResponsesEventAdapter] | None = None,
        correction_steps: Sequence[CorrectionStep] = (),
        omitted_request_fields: frozenset[str] = frozenset(),
        tool_policy: ResponsesToolPolicy = ResponsesToolPolicy(),
    ) -> None:
        self._client = client
        self._endpoint_transport = endpoint_transport
        self._event_adapter_factory = event_adapter_factory
        self._correction_steps = tuple(correction_steps)
        self._omitted_request_fields = omitted_request_fields
        self._tool_policy = tool_policy
        self._admission = admission
        self._history_cache = (
            history_cache if history_cache is not None else HistoryModeCache()
        )
        self._provider_name = provider_name
        self._read_timeout_s = read_timeout_s
        self._log_raw_sse_events = log_raw_sse_events

    def stream_messages(
        self,
        request: MessagesRequest,
        call: ProviderCall,
        *,
        endpoint_context: EndpointContext | None = None,
        extra_headers: Mapping[str, str] | None = None,
        can_disable_reasoning: bool = True,
        prompt_cache_key: str | None = None,
    ) -> AsyncIterator[StreamOutput]:
        reasoning = call.reasoning
        prepared, wire_reasoning = prepare_messages_reasoning(
            request,
            reasoning,
            model_info=call.model_info,
            can_disable=can_disable_reasoning,
            normal_max_tokens=None,
        )
        body = self._build_messages_body(prepared, reasoning=wire_reasoning)
        if prompt_cache_key is not None:
            body["prompt_cache_key"] = prompt_cache_key
        correction = (
            ReasoningCorrection((("reasoning",),), "max_output_tokens", None)
            if reasoning.control is ReasoningControl.PREFER_OFF
            and wire_reasoning.control is ReasoningControl.OFF
            else None
        )
        tool_names = OpenAIToolNameCodec.from_request(request)
        message_id = f"msg_{uuid.uuid4()}"
        return self._run_stream(
            body,
            call,
            reasoning_correction=correction,
            endpoint_context=endpoint_context,
            extra_headers=snapshot_headers(extra_headers),
            presenter_factory=lambda pad_empty, origin: MessagesResponsesPresenter(
                ResponsesProviderStream(
                    message_id=message_id,
                    model=call.response_model,
                    input_tokens=call.input_tokens,
                    origin=origin,
                    tool_names=tool_names,
                    log_raw_events=self._log_raw_sse_events,
                    pad_empty=pad_empty,
                )
            ),
        )

    def stream_gemini(
        self,
        request: GeminiRequest,
        call: ProviderCall,
        *,
        endpoint_context: EndpointContext | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> AsyncIterator[StreamOutput]:
        try:
            prepared = build_gemini_responses_request(request, call.reasoning)
        except GeminiConversionError as error:
            raise InvalidRequestError(str(error)) from error
        for field in self._omitted_request_fields - {"store", "include"}:
            if field in prepared.body:
                raise InvalidRequestError(
                    f"{self._provider_name} cannot represent Gemini control {field}"
                )
        response_id = f"fcc_{uuid.uuid4().hex}"
        return self._run_stream(
            self._prepare_body(prepared.body),
            call,
            endpoint_context=endpoint_context,
            extra_headers=snapshot_headers(extra_headers),
            presenter_factory=lambda _pad_empty, origin: GeminiResponsesStream(
                response_id=response_id,
                model=call.response_model,
                include_thoughts=request.include_thoughts,
                origin=origin,
                tool_names=prepared.tool_names,
                declared_names=prepared.declared_names,
                reserved_tool_ids=prepared.reserved_tool_ids,
            ),
        )

    def stream_responses(
        self,
        request: OpenAIResponsesRequest,
        call: ProviderCall,
        *,
        endpoint_context: EndpointContext | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> AsyncIterator[StreamOutput]:
        body, tools = self._build_native_body(request, reasoning=call.reasoning)
        return self._run_stream(
            body,
            call,
            endpoint_context=endpoint_context,
            extra_headers=snapshot_headers(extra_headers),
            presenter_factory=lambda _pad_empty, _origin: NativeResponsesPresenter(
                public_model=call.response_model, tool_events=tools.event_adapter()
            ),
        )

    def stream_chat(
        self,
        request: ChatRequest,
        call: ProviderCall,
        *,
        endpoint_context: EndpointContext | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> AsyncIterator[StreamOutput]:
        reasoning = call.reasoning
        try:
            body = chat_responses_body(request)
            for field in self._omitted_request_fields - {"store", "include"}:
                if field in body:
                    raise InvalidRequestError(
                        f"{self._provider_name} cannot represent Chat control {field}"
                    )
            translated = OpenAIResponsesRequest.model_validate(body)
            body, _ = self._build_native_body(translated, reasoning=reasoning)
            reserved = request.reserved_tool_ids()
        except ValueError as error:
            raise InvalidRequestError(str(error)) from error
        return self._run_stream(
            body,
            call,
            endpoint_context=endpoint_context,
            extra_headers=snapshot_headers(extra_headers),
            presenter_factory=lambda _pad_empty, origin: ChatResponsesStream(
                model=call.response_model,
                origin=origin,
                reserved_tool_ids=reserved,
                include_usage=request.include_usage,
                include_thoughts=reasoning.output_enabled,
            ),
        )

    def _build_messages_body(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy,
        model_info: ProviderModelInfo | None = None,
        can_disable_reasoning: bool = True,
    ) -> JsonObject:
        request = normalize_messages_history(request)
        request, reasoning = prepare_messages_reasoning(
            request,
            reasoning,
            model_info=model_info,
            can_disable=can_disable_reasoning,
            normal_max_tokens=None,
        )
        try:
            return self._prepare_body(
                cast(
                    JsonObject,
                    cast(
                        ResponseCreateParamsStreaming,
                        build_responses_provider_request(request, reasoning=reasoning),
                    ),
                )
            )
        except ResponsesConversionError as exc:
            raise InvalidRequestError(str(exc)) from exc

    def _build_native_body(
        self,
        request: OpenAIResponsesRequest,
        *,
        reasoning: ReasoningPolicy,
    ) -> tuple[JsonObject, ResponsesToolAdapter]:
        validate_history(request.model_dump(mode="json"))
        if request.model.strip() == "":
            raise InvalidRequestError("Responses request model must not be empty.")
        if request.input is None or request.input == "" or request.input == []:
            raise InvalidRequestError("Responses request input must not be empty.")
        try:
            tools = ResponsesToolAdapter(request, self._tool_policy)
        except ResponsesConversionError as error:
            raise InvalidRequestError(str(error)) from error
        body = self._prepare_body(
            build_native_responses_request(
                tools.request,
                model=request.model,
                reasoning=reasoning,
            )
        )
        return body, tools

    def _prepare_body(self, body: JsonObject) -> JsonObject:
        for field in self._omitted_request_fields:
            _ = body.pop(field, None)
        return body

    async def _run_stream(
        self,
        body: JsonObject,
        call: ProviderCall,
        *,
        presenter_factory: ResponsesPresenterFactory,
        endpoint_context: EndpointContext | None = None,
        # Copied by the caller: this generator only runs when first iterated.
        extra_headers: Mapping[str, str],
        reasoning_correction: ReasoningCorrection | None = None,
    ) -> AsyncIterator[StreamOutput]:
        endpoint = (
            RequestEndpoint(endpoint_context) if endpoint_context is not None else None
        )
        request_client = OpenAIRequestClient(self._endpoint_transport)
        plan = AttemptPlan(
            body=resolve_history_overrides(body),
            admission=self._admission,
            request_id=call.request_id,
            continuation=call.continuation,
            corrector=partial(self._corrector, reasoning_correction),
            start=partial(
                _ResponsesAttempt,
                client=self._client,
                event_adapter_factory=self._event_adapter_factory,
                endpoint=endpoint,
                request_client=request_client,
                extra_headers=extra_headers,
                presenter_factory=presenter_factory,
            ),
            history_cache=self._history_cache,
            read_timeout_s=self._read_timeout_s,
            reporting=FailureReporting(),
            provider_name=self._provider_name,
            transport="responses",
            gateway_model=call.response_model,
            refreshable=endpoint,
        )
        try:
            async with aclosing(run_attempts(plan)) as outputs:
                async for output in outputs:
                    yield output
        finally:
            await request_client.aclose()

    def _corrector(self, reasoning: ReasoningCorrection | None) -> RequestCorrector:
        return RequestCorrector(
            "responses", reasoning=reasoning, steps=self._correction_steps
        )


def _effective_error(error: Exception) -> Exception:
    if not isinstance(error, ResponsesStreamFailure):
        return error
    message = text_or(
        extract_upstream_error_detail(error).exception_text, "Provider response failed."
    )
    if is_context_window_error_code(error.code):
        return context_window_exceeded_provider_failure()
    auth_status = classify(error).auth_status
    if auth_status is not None:
        return ExecutionFailure(
            FailureKind.AUTHENTICATION
            if auth_status == 401
            else FailureKind.PERMISSION,
            auth_status,
            message,
            False,
        )
    code = text_or(error.code, "").lower()
    if "rate" in code or "429" in code:
        return ExecutionFailure(FailureKind.RATE_LIMIT, 429, message, True)
    if any(marker in code for marker in ("overload", "capacity", "529")):
        return ExecutionFailure(FailureKind.OVERLOADED, 529, message, True)
    retryable = any(
        marker in code for marker in ("server", "internal", "unavailable", "timeout")
    )
    return ExecutionFailure(FailureKind.UPSTREAM, 502, message, retryable)


class _ResponsesAttempt(TransportAttempt):
    """One Responses attempt over the OpenAI SDK."""

    def __init__(
        self,
        context: AttemptContext,
        *,
        client: AsyncOpenAI,
        event_adapter_factory: Callable[[], ResponsesEventAdapter] | None,
        endpoint: RequestEndpoint | None,
        request_client: OpenAIRequestClient,
        extra_headers: Mapping[str, str],
        presenter_factory: ResponsesPresenterFactory,
    ) -> None:
        super().__init__(context)
        self._client = client
        self._endpoint = endpoint
        self._request_client = request_client
        self._extra_headers = extra_headers
        self._presenter_factory = presenter_factory
        self._presenter: ResponsesStreamPresenter | None = None
        self._start_events: tuple[str, ...] = ()
        self._tool_buffer = ResponsesToolCallBuffer()
        self._adapt_event = (
            event_adapter_factory() if event_adapter_factory is not None else None
        )
        self._stopped = False

    @property
    @override
    def normal_stop_seen(self) -> bool:
        return self._stopped

    @override
    async def prepare(self) -> None:
        endpoint = self._endpoint
        if endpoint is not None:
            self._client = self._request_client.for_endpoint(
                self._client, await endpoint.resolve()
            )
        self.body = resolve_history_overrides(self.body)
        origin = replay_origin(
            self.context.provider_name,
            "responses",
            str(self.body["model"]),
            client=self._client,
            endpoint=endpoint.snapshot if endpoint is not None else None,
        )
        self.sent_body = self.context.history.prepare(
            self.body,
            origin,
            continuation=self.context.continuing,
        )
        self._presenter = self._presenter_factory(not self.context.continuing, origin)
        self._start_events = tuple(self._presenter.start())

    async def _create_sdk_stream(self) -> AsyncStream[ResponseStreamEvent]:
        body = self.sent_body
        model = body.get("model")
        if not isinstance(model, str) or model == "":
            raise InvalidRequestError("Responses request model must not be empty.")
        input_value = cast(str | ResponseInputParam, body.get("input"))
        extra_body = {
            key: value
            for key, value in body.items()
            if key not in {"model", "input", "stream", "store"}
        }
        headers = {**self._extra_headers, **self._request_client.openai_headers()}
        return await self._client.responses.create(
            model=model,
            input=input_value,
            stream=True,
            store=False,
            extra_body=extra_body if len(extra_body) > 0 else None,
            extra_headers=headers if len(headers) > 0 else None,
        )

    @override
    async def stream(self, scope: ProviderAttemptScope) -> AsyncIterator[StreamOutput]:
        assert self._presenter is not None
        presenter = self._presenter
        source = self.context.source
        history = self.context.history
        sdk_stream = await self._create_sdk_stream()
        stream = scope.retain(
            OpenAIStreamAdapter(sdk_stream, read_timeout_s=self.context.read_timeout_s)
        )
        started = False
        async for upstream_event in stream:
            self._stopped |= upstream_event.type in {
                "response.completed",
                "response.incomplete",
            }
            if not scope.attempt.accepted:
                await scope.attempt.accept()
            if not started:
                started = True
                if len(self._start_events) > 0:
                    yield StreamOutput(self._start_events)
            payload = cast(JsonObject, upstream_event.to_dict(mode="json"))
            if isinstance(response := payload.get("response"), dict):
                normalize_empty_array_field(response, "output")
            failed = upstream_event.type in {
                "response.failed",
                "error",
                "response.error",
            }
            context_exceeded = reports_context_window_incomplete(
                upstream_event.type, payload
            )
            # Failed snapshots constrain recovery without replacing the
            # provider's own error with an output-eligibility failure.
            source.observe(
                "responses",
                payload,
                continuing=self.context.continuing and not (failed or context_exceeded),
            )
            if self._adapt_event is not None:
                try:
                    payload = self._adapt_event(upstream_event.type, payload)
                except RetryableProviderProtocolError:
                    if not failed:
                        raise
                    stream_failure = responses_stream_failure_from_event(
                        upstream_event.type, payload
                    )
                    stream_failure.payload = None
                    raise stream_failure from None
            for group in self._tool_buffer.feed(upstream_event.type, payload):
                if (failed or context_exceeded) and group[-1][0] == upstream_event.type:
                    payload = group[-1][1]
                    continue
                if (packet := _present(presenter, group)) is not None:
                    yield packet
            if failed:
                raise responses_stream_failure_from_event(upstream_event.type, payload)
            if context_exceeded:
                raise context_window_exceeded_provider_failure()
            history.accepted()
            if presenter.completed:
                break
        if not presenter.completed:
            raise _TruncatedResponsesStream(
                "Provider Responses stream ended without a terminal event."
            )

    @override
    def resolution_error(self, error: Exception) -> Exception:
        return _effective_error(error)

    @override
    def abandon(self, error: Exception) -> Iterator[StreamOutput]:
        if self._presenter is None:
            return
        for group in self._tool_buffer.abandon():
            if (packet := _present(self._presenter, group)) is not None:
                yield packet

    @override
    def failure_payload(
        self, error: Exception, failure: ExecutionFailure
    ) -> JsonObject | None:
        if self._presenter is None:
            return None
        return self._presenter.failure_payload(error, failure)

    @override
    def handoff(self) -> Iterator[StreamOutput]:
        if isinstance(self._presenter, GeminiResponsesStream):
            for event in self._presenter.handoff():
                yield StreamOutput((event,))


def _present(
    presenter: ResponsesStreamPresenter,
    group: Iterable[tuple[str, JsonObject]],
) -> StreamOutput | None:
    frames = tuple(
        event for kind, value in group for event in presenter.feed(kind, value)
    )
    if len(frames) == 0:
        return None
    return completed_output(
        frames, translated_chat=isinstance(presenter, ChatResponsesStream)
    )
