"""The attempt loop every streaming provider transport shares.

This is the shell around ``stream_failure_resolution``: it makes every
admission, credential and delivery call, and asks the pure rules what each
answer means. The order is fixed: repairs (a credential refresh or a corrected
body), then admission's verdict, then a clean restart, then public recovery of
delivered content, and finally the terminal failure.
"""

import asyncio
import json
import re
import sys
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass
from functools import partial
from typing import TypeGuard, cast

from loguru import logger

from free_claude_code.core.continuation_request import (
    ContinuationRequest,
    UpstreamProtocol,
)
from free_claude_code.core.diagnostics import (
    extract_upstream_error_detail,
    redact_sensitive_error_text,
    reported_http_status,
    response_http_status,
)
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.stream_recovery import ContinuationSeed
from free_claude_code.core.text import text_or
from free_claude_code.core.trace import close_stream_input, trace_event
from free_claude_code.providers.admission import (
    ProviderAdmission,
    ProviderAttempt,
    ProviderCorrectionAction,
    ProviderExecution,
    ProviderFailureDecision,
    ProviderOperationKind,
)
from free_claude_code.providers.admission_capacity import hash_session_id
from free_claude_code.providers.canonical_failures import ProviderFailureOverride
from free_claude_code.providers.connection_telemetry import (
    AttemptConnectionTelemetry,
    bind_attempt_connection_telemetry,
)
from free_claude_code.providers.continuation import (
    SourceRecoveryState,
    public_recovery,
    public_stream_failure,
)
from free_claude_code.providers.endpoint import RequestEndpoint
from free_claude_code.providers.failure_classification import classify
from free_claude_code.providers.failure_reporting import finalize_provider_failure
from free_claude_code.providers.history_negotiation import (
    HistoryModeCache,
    RequestHistory,
)
from free_claude_code.providers.http import ProviderAttemptScope
from free_claude_code.providers.recovery_errors import underlying_provider_error
from free_claude_code.providers.request_correction import (
    Correction,
    NextHistoryMode,
    Rejection,
    RequestCorrector,
)
from free_claude_code.providers.stream_failure_resolution import (
    NextStep,
    Repair,
    Stage,
    is_hidden_stop,
    next_step,
    repairs,
)

from .attempt import AttemptContext, TransportAttempt


@dataclass(frozen=True, slots=True)
class FailureReporting:
    """How one transport reports the failures it cannot recover."""

    read_timeout_s: float | None = None
    first_frame_timeout_s: float | None = None
    fallback_client_errors: bool = False
    fallback_zero_frame_timeouts: bool = False
    failure_override: ProviderFailureOverride | None = None
    # Request errors that must reach the caller exactly as raised.
    raise_unfinalized: tuple[type[Exception], ...] = ()
    # Report the upstream error body to clients that speak the upstream protocol.
    upstream_evidence: bool = False
    trace_error_message: bool = False
    report_terminal_error: Callable[[Exception], None] | None = None


@dataclass(frozen=True, slots=True)
class AttemptPlan:
    """Everything one provider request's attempts need."""

    body: JsonObject
    admission: ProviderAdmission
    request_id: str | None
    corrector: Callable[[], RequestCorrector]
    start: Callable[[AttemptContext], TransportAttempt]
    reporting: FailureReporting
    history_cache: HistoryModeCache
    read_timeout_s: float
    provider_name: str
    transport: UpstreamProtocol
    gateway_model: str
    session_id: str | None = None
    fallback_available: bool = False
    # Delivered output a previous execution left for this one to continue.
    continuation: ContinuationSeed | None = None
    # The credential owner a rejected attempt may refresh, once per request.
    refreshable: RequestEndpoint | None = None
    # Trace fields and payload, read from the body before any attempt prepares it.
    sent_fields: Callable[[JsonObject], Mapping[str, object]] | None = None
    sent_payload: Callable[[JsonObject], Mapping[str, object]] | None = None


@dataclass(frozen=True, slots=True)
class _Retry:
    body: JsonObject


@dataclass(frozen=True, slots=True)
class _Continue:
    body: JsonObject


@dataclass(frozen=True, slots=True)
class _Handoff:
    pass


@dataclass(frozen=True, slots=True)
class _Fail:
    error: Exception


type _Resolution = _Retry | _Continue | _Handoff | _Fail


_STREAM_PROGRESS_INTERVAL_SECONDS = 30.0
_PROMPT_FIELDS = (
    "messages",
    "input",
    "prompt",
    "system",
    "instructions",
    "contents",
    "system_instruction",
)


class FirstFrameTimeout(TimeoutError):
    """The provider attempt produced no output frame before its deadline."""


@dataclass
class _StreamMetrics:
    phase: str = "awaiting_provider_output"
    phase_started: float = 0.0
    upstream_model: str = ""
    prompt_size_bytes: int = 0
    first_frame_ms: float | None = None
    exception_type: str | None = None
    exception_phase: str | None = None
    provider_output_wait_ms: float = 0.0
    provider_output_wait_max_ms: float = 0.0
    downstream_pause_ms: float = 0.0
    output_frame_count: int = 0
    output_bytes: int = 0


def _prompt_size_bytes(body: JsonObject) -> int:
    prompt = {field: body[field] for field in _PROMPT_FIELDS if field in body}
    if len(prompt) == 0:
        return 0
    encoded = json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))
    return len(encoded.encode("utf-8"))


def _is_string_container(
    value: object,
) -> TypeGuard[list[object] | tuple[object, ...]]:
    return type(value) is list or type(value) is tuple


def _strings(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if len(value) > 0 else ()
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        return tuple(text for child in mapping.values() for text in _strings(child))
    if _is_string_container(value):
        return tuple(text for child in value for text in _strings(child))
    return ()


def _prompt_strings(sent_body: Mapping[str, object]) -> tuple[str, ...]:
    messages = sent_body.get("messages")
    if not _is_string_container(messages):
        return ()
    return tuple(
        text
        for message in messages
        if isinstance(message, Mapping)
        for text in _strings(cast(Mapping[str, object], message).get("content"))
    )


def safe_provider_error_message(
    error: Exception, sent_body: Mapping[str, object]
) -> str | None:
    detail = extract_upstream_error_detail(error)
    body_text = detail.body_text
    message: str | None = None
    if body_text is not None:
        try:
            body: object = json.loads(body_text)
        except ValueError:
            message = body_text
        else:
            if isinstance(body, Mapping):
                body_mapping = cast(Mapping[str, object], body)
                nested = body_mapping.get("error")
                if isinstance(nested, Mapping):
                    candidate = cast(Mapping[str, object], nested).get("message")
                    if isinstance(candidate, str):
                        message = candidate
                body_message = body_mapping.get("message")
                if message is None and isinstance(body_message, str):
                    message = body_message
            elif isinstance(body, str):
                message = body
    if message is None:
        message = detail.exception_text
    if message is None:
        return None
    sanitized = redact_sensitive_error_text(message)
    prompt_values = set(_prompt_strings(sent_body))
    for prompt_value in sorted(prompt_values, key=len, reverse=True):
        if len(prompt_value) < 8:
            sanitized = re.sub(
                rf"(?<!\w){re.escape(prompt_value)}(?!\w)",
                "[prompt redacted]",
                sanitized,
            )
        else:
            sanitized = sanitized.replace(prompt_value, "[prompt redacted]")
    return sanitized[:200]


def _log_failed_attempt(
    plan: AttemptPlan,
    execution: ProviderExecution,
    attempt: TransportAttempt,
    error: Exception,
) -> None:
    sent_model = attempt.sent_body.get("model")
    model = sent_model if isinstance(sent_model, str) else plan.gateway_model
    logger.bind(
        event="provider.attempt.failed",
        provider=plan.provider_name,
        request_id=execution.request_id,
        model=model,
        attempt=execution.attempts_started,
        status_code=reported_http_status(error),
        exception_type=type(error).__name__,
        outcome="failed",
        error_message=safe_provider_error_message(
            error,
            attempt.sent_body if len(attempt.sent_body) > 0 else attempt.body,
        ),
    ).warning("Provider attempt failed")


async def _next_before_first_frame_deadline(
    stream: AsyncIterator[StreamOutput], deadline: float
) -> StreamOutput:
    timeout = asyncio.timeout_at(deadline)
    try:
        async with timeout:
            return await anext(stream)
    except TimeoutError as error:
        if not timeout.expired():
            raise
        raise FirstFrameTimeout(
            "Provider produced no output frame before the first-frame deadline"
        ) from error


async def _report_stream_progress(
    metrics: _StreamMetrics,
    *,
    stream_started: float,
    request_id: str | None,
    execution_id: str,
    provider: str,
    model: str,
    attempt: int,
) -> None:
    while True:
        await asyncio.sleep(_STREAM_PROGRESS_INTERVAL_SECONDS)
        now = time.monotonic()
        logger.bind(
            event="provider.timing.stream_progress",
            request_id=request_id,
            execution_id=execution_id,
            provider=provider,
            model=model,
            attempt=attempt,
            stream_elapsed_ms=round((now - stream_started) * 1000, 2),
            phase=metrics.phase,
            phase_elapsed_ms=round((now - metrics.phase_started) * 1000, 2),
            provider_output_wait_ms=round(metrics.provider_output_wait_ms, 2),
            provider_output_wait_max_ms=round(metrics.provider_output_wait_max_ms, 2),
            downstream_pause_ms=round(metrics.downstream_pause_ms, 2),
            output_frame_count=metrics.output_frame_count,
            output_bytes=metrics.output_bytes,
        ).info("Provider stream still active")


def _stop_stream_progress_reporter(task: asyncio.Task[None]) -> None:
    if not task.done():
        _ = task.cancel()
        return
    if not task.cancelled():
        error = task.exception()
        if error is not None:
            raise error


async def run_attempts(plan: AttemptPlan) -> AsyncGenerator[StreamOutput]:
    """Stream the first attempt that succeeds, or raise the terminal failure.

    The request's admission execution starts on first iteration and ends here,
    whether the attempts succeed, fail or the consumer stops reading.
    """
    request = ContinuationRequest(plan.transport)
    body = plan.body
    operation_kind = ProviderOperationKind.GENERATION
    if plan.continuation is not None:
        body = request.build(body, plan.continuation)
        operation_kind = ProviderOperationKind.CONTINUATION
    if plan.session_id is None:
        execution = plan.admission.start_execution(
            request_id=plan.request_id,
            model=str(plan.body["model"]),
            fallback_available=plan.fallback_available,
        )
    else:
        execution = plan.admission.start_execution(
            request_id=plan.request_id,
            model=str(plan.body["model"]),
            session_id=plan.session_id,
            fallback_available=plan.fallback_available,
        )
    try:
        async with aclosing(
            _attempts(plan, execution, request, body, operation_kind)
        ) as outputs:
            async for output in outputs:
                yield output
    except Exception as error:
        execution.fail(error)
        raise
    else:
        execution.succeed()
    finally:
        execution.abandon()


async def _attempts(
    plan: AttemptPlan,
    execution: ProviderExecution,
    request: ContinuationRequest,
    body: JsonObject,
    operation_kind: ProviderOperationKind,
) -> AsyncGenerator[StreamOutput]:
    shell = _Shell(plan, execution, request)
    request_id = (
        plan.request_id
        if plan.request_id is not None and plan.request_id != ""
        else execution.execution_id
    )
    session_key = (
        plan.session_id
        if plan.session_id is not None and plan.session_id != ""
        else f"request:{request_id}"
    )
    session_hash = hash_session_id(session_key)
    corrections = plan.corrector()
    history = RequestHistory(plan.history_cache)
    trace_event(
        partial(plan.sent_payload, body) if plan.sent_payload is not None else None,
        stage="provider",
        event="provider.request.sent",
        source="provider",
        provider=plan.provider_name,
        request_id=execution.request_id,
        execution_id=execution.execution_id,
        gateway_model=plan.gateway_model,
        downstream_model=body.get("model"),
        transport=plan.transport,
        **(plan.sent_fields(body) if plan.sent_fields is not None else {}),
    )
    source: SourceRecoveryState | None = None
    while execution.can_attempt:
        source = SourceRecoveryState(execution, previous=source)
        attempt = plan.start(
            AttemptContext(
                body=body,
                operation_kind=operation_kind,
                history=history,
                source=source,
                continuation=request,
                provider_name=plan.provider_name,
                read_timeout_s=plan.read_timeout_s,
            )
        )
        scope: ProviderAttemptScope | None = None
        stream: AsyncIterator[StreamOutput] | None = None
        try:
            await attempt.prepare()
            scope = ProviderAttemptScope(
                await execution.open_attempt(operation_kind),
                provider_name=plan.provider_name,
                request_id=execution.request_id,
            )
            stream = attempt.stream(scope)
            stream_started = time.monotonic()
            first_frame_deadline = None
            if plan.reporting.first_frame_timeout_s is not None:
                first_frame_deadline = (
                    asyncio.get_running_loop().time()
                    + plan.reporting.first_frame_timeout_s
                )
            first_frame_seen = False
            stream_outcome = "interrupted"
            connection = AttemptConnectionTelemetry()
            sent_model = attempt.sent_body.get("model")
            upstream_model = (
                sent_model if isinstance(sent_model, str) else plan.gateway_model
            )
            metrics = _StreamMetrics(
                phase_started=stream_started,
                upstream_model=upstream_model,
                prompt_size_bytes=_prompt_size_bytes(attempt.sent_body),
            )
            logger.bind(
                event="provider.session.state",
                state="waiting_upstream",
                provider=plan.provider_name,
                session_id_hash=session_hash,
                request_id=execution.request_id,
                model=metrics.upstream_model,
            ).info("Session request is waiting for upstream output")
            progress_task = asyncio.create_task(
                _report_stream_progress(
                    metrics,
                    stream_started=stream_started,
                    request_id=execution.request_id,
                    execution_id=execution.execution_id,
                    provider=plan.provider_name,
                    model=plan.gateway_model,
                    attempt=execution.attempts_started,
                ),
                name="fcc-provider-stream-progress",
            )
            try:
                while True:
                    metrics.phase = "awaiting_provider_output"
                    wait_started = time.monotonic()
                    metrics.phase_started = wait_started
                    try:
                        with bind_attempt_connection_telemetry(connection):
                            if (
                                metrics.output_frame_count == 0
                                and first_frame_deadline is not None
                            ):
                                output = await _next_before_first_frame_deadline(
                                    stream, first_frame_deadline
                                )
                            else:
                                output = await anext(stream)
                    except StopAsyncIteration:
                        break
                    except BaseException as error:
                        metrics.exception_type = type(error).__name__
                        metrics.exception_phase = metrics.phase
                        raise
                    finally:
                        wait_ms = (time.monotonic() - wait_started) * 1000
                        metrics.provider_output_wait_ms += wait_ms
                        metrics.provider_output_wait_max_ms = max(
                            metrics.provider_output_wait_max_ms, wait_ms
                        )
                    if len(output.frames) > 0 and not first_frame_seen:
                        first_frame_seen = True
                        metrics.first_frame_ms = round(
                            (time.monotonic() - stream_started) * 1000, 2
                        )
                        logger.bind(
                            event="provider.timing.first_output",
                            request_id=execution.request_id,
                            execution_id=execution.execution_id,
                            provider=plan.provider_name,
                            model=plan.gateway_model,
                            upstream_model=metrics.upstream_model,
                            prompt_size_bytes=metrics.prompt_size_bytes,
                            connection_state=connection.state,
                            attempt=execution.attempts_started,
                            first_output_ms=metrics.first_frame_ms,
                            time_to_first_frame_ms=metrics.first_frame_ms,
                        ).info("First provider stream output received")
                        logger.bind(
                            event="provider.session.state",
                            state="streaming",
                            provider=plan.provider_name,
                            session_id_hash=session_hash,
                            request_id=execution.request_id,
                            model=plan.gateway_model,
                        ).info("Session received provider output")
                    if len(output.completed_calls) > 0:
                        logger.bind(
                            event="provider.session.state",
                            state="tool_waiting",
                            inferred=True,
                            completed_tool_calls=len(output.completed_calls),
                            provider=plan.provider_name,
                            session_id_hash=session_hash,
                            request_id=execution.request_id,
                            model=plan.gateway_model,
                        ).info("Session is waiting on a client tool")
                    metrics.output_frame_count += len(output.frames)
                    metrics.output_bytes += sum(
                        len(frame.encode("utf-8", errors="replace"))
                        for frame in output.frames
                    )
                    metrics.phase = "downstream_delivery"
                    pause_started = time.monotonic()
                    metrics.phase_started = pause_started
                    try:
                        yield output
                    except BaseException as error:
                        metrics.exception_type = type(error).__name__
                        metrics.exception_phase = metrics.phase
                        raise
                    finally:
                        metrics.downstream_pause_ms += (
                            time.monotonic() - pause_started
                        ) * 1000
                stream_outcome = "completed"
            finally:
                _stop_stream_progress_reporter(progress_task)
                logger.bind(
                    event="provider.timing.stream_finished",
                    request_id=execution.request_id,
                    execution_id=execution.execution_id,
                    provider=plan.provider_name,
                    model=plan.gateway_model,
                    upstream_model=metrics.upstream_model,
                    attempt=execution.attempts_started,
                    outcome=stream_outcome,
                    exception_type=metrics.exception_type,
                    exception_phase=metrics.exception_phase,
                    prompt_size_bytes=metrics.prompt_size_bytes,
                    connection_state=connection.state,
                    first_frame_ms=metrics.first_frame_ms,
                    stream_elapsed_ms=round(
                        (time.monotonic() - stream_started) * 1000, 2
                    ),
                    produced_output=first_frame_seen,
                    provider_output_wait_ms=round(metrics.provider_output_wait_ms, 2),
                    provider_output_wait_max_ms=round(
                        metrics.provider_output_wait_max_ms, 2
                    ),
                    downstream_pause_ms=round(metrics.downstream_pause_ms, 2),
                    output_frame_count=metrics.output_frame_count,
                    output_bytes=metrics.output_bytes,
                ).info("Provider stream finished")
            shell.trace("provider.response.completed", attempt.completed_fields())
            return
        except Exception as raw_error:
            _log_failed_attempt(plan, execution, attempt, raw_error)
            if not attempt.resolvable(raw_error):
                raise
            if not _unsafe(raw_error):
                for output in attempt.abandon(raw_error):
                    yield output
            resolution = await shell.resolve(
                raw_error,
                attempt,
                scope,
                corrections=corrections,
                history=history,
                operation_kind=operation_kind,
                source=source,
            )
            match resolution:
                case _Retry(body=next_body):
                    body = next_body
                case _Continue(body=next_body):
                    body = next_body
                    operation_kind = ProviderOperationKind.CONTINUATION
                    corrections = plan.corrector()
                    history = RequestHistory(plan.history_cache)
                case _Handoff():
                    for output in attempt.handoff():
                        yield output
                    return
                case _Fail(error=failure) if failure is raw_error:
                    raise
                case _Fail(error=failure):
                    raise failure from raw_error
        finally:
            active_error = sys.exception()
            try:
                # A consumer that closes early leaves the transport's reader
                # suspended; finish its cleanup before admission is released.
                if stream is not None:
                    await close_stream_input(
                        stream,
                        owner="attempt_loop",
                        source="provider",
                        preserved_error=active_error,
                    )
            finally:
                if scope is not None:
                    await scope.aclose(active_error=active_error)
    if execution.last_failure is not None:
        raise execution.last_failure
    raise RuntimeError(f"{plan.transport} execution ended without a terminal result")


class _Shell:
    """Carry out the effects of one request's failure decisions."""

    def __init__(
        self,
        plan: AttemptPlan,
        execution: ProviderExecution,
        request: ContinuationRequest,
    ) -> None:
        self._plan = plan
        self._execution = execution
        self._request = request
        self._refreshed = False

    async def resolve(
        self,
        raw_error: Exception,
        attempt: TransportAttempt,
        scope: ProviderAttemptScope | None,
        *,
        corrections: RequestCorrector,
        history: RequestHistory,
        operation_kind: ProviderOperationKind,
        source: SourceRecoveryState,
    ) -> _Resolution:
        plan = self._plan
        execution = self._execution
        delivery = execution.delivery
        content_released = None if delivery is None else delivery.content_released
        error = attempt.resolution_error(raw_error)
        stage = Stage.BEFORE_ATTEMPT if scope is None else Stage.OPEN
        normal_stop_seen = attempt.normal_stop_seen

        if scope is not None:
            found = repairs(
                stage=stage,
                auth_status=classify(error).auth_status,
                can_refresh=(
                    plan.refreshable is not None and plan.refreshable.can_refresh
                ),
                refreshed=self._refreshed,
                content_released=content_released,
                attempt_content_released=(
                    delivery is not None and delivery.attempt_content_released
                ),
                normal_stop_seen=normal_stop_seen,
                continuing=operation_kind is ProviderOperationKind.CONTINUATION,
            )
            if (
                Repair.REFRESH in found
                and plan.refreshable is not None
                and await _authorize(execution, scope.attempt, error)
            ):
                self._refreshed = True
                plan.refreshable.request_refresh()
                return _Retry(attempt.body)
            if Repair.CORRECT in found:
                rejection = Rejection(
                    raw_error,
                    attempt.body,
                    attempt.sent_body,
                    history_source=history.source,
                    history_paths=history.paths,
                )
                client_error_fallback = (
                    plan.reporting.fallback_client_errors
                    and response_http_status(error) in {400, 404}
                )
                correction = (
                    corrections.correct(
                        rejection,
                        allowed_steps=frozenset({"media", "provider_specific"}),
                        allow_history=False,
                    )
                    if client_error_fallback
                    else corrections.correct(rejection)
                )
                corrected = self._correct(correction, history)
                if corrected is not None and await _authorize(
                    execution, scope.attempt, error, corrected=True
                ):
                    body, step, note = corrected
                    self._corrected(step, note)
                    return _Retry(body)

        admission: ProviderFailureDecision | None = None
        if scope is not None and not scope.attempt.accepted:
            if is_hidden_stop(
                normal_stop_seen=normal_stop_seen, content_released=content_released
            ):
                await scope.attempt.accept()
            else:
                admission = await scope.fail(
                    error,
                    provider_failure_override=plan.reporting.failure_override,
                    fallback_client_errors=plan.reporting.fallback_client_errors,
                    zero_frame_timeout=isinstance(raw_error, FirstFrameTimeout),
                    fallback_zero_frame_timeout=(
                        plan.reporting.fallback_zero_frame_timeouts
                    ),
                )
                error = admission.error

        retryable = (
            admission.retryable
            if admission is not None
            else classify(error).retryable_mid_stream
        )
        step = next_step(
            stage=stage,
            admission_retry_allowed=(
                None if admission is None else admission.retry_allowed
            ),
            retryable=retryable,
            content_released=content_released,
            attempts_remaining=execution.attempts_remaining,
            normal_stop_seen=normal_stop_seen,
        )
        if step is NextStep.RETRY:
            self.trace(
                "provider.recovery.early_retry",
                {
                    "attempts_started": execution.attempts_started,
                    "max_attempts": execution.max_attempts,
                },
            )
            return _Retry(attempt.body)
        if step is NextStep.RECOVER:
            if scope is not None and content_released is True:
                # Free the attempt before public recovery reuses the execution.
                # A terminal failure leaves cleanup to the loop, which closes
                # with the error the caller actually receives.
                await scope.aclose(active_error=error)
            recovered = public_recovery(
                execution,
                body=attempt.body,
                request=self._request,
                retryable=retryable,
                normal_stop_seen=normal_stop_seen,
                source=source,
            )
            if recovered is not None:
                if recovered.body is None:
                    return _Handoff()
                return _Continue(recovered.body)
        return _Fail(self._terminal(error, raw_error, attempt, source))

    def _correct(
        self, decision: Correction | NextHistoryMode | None, history: RequestHistory
    ) -> tuple[JsonObject, str, str | None] | None:
        """Carry out a correction decision: the body to send, and why.

        What the rejection taught is applied whether or not admission allows
        the corrected retry: the evidence came from the upstream either way.
        """
        match decision:
            case None:
                return None
            case NextHistoryMode():
                body = history.next_mode()
                if body is None:
                    return None
                return body, "history_mode", "moved history replay to the next mode"
            case Correction(body=body, step=step, note=note, lesson=lesson):
                if lesson is not None:
                    lesson.apply()
                return body, step, note

    def _corrected(self, step: str, note: str | None) -> None:
        plan = self._plan
        self.trace("provider.request.corrected", {"step": step, "note": note})
        logger.warning(
            "{}_STREAM: correcting the request after an upstream rejection: {} ({})",
            plan.provider_name,
            text_or(note, step),
            step,
        )

    def _terminal(
        self,
        error: Exception,
        raw_error: Exception,
        attempt: TransportAttempt,
        source: SourceRecoveryState,
    ) -> Exception:
        plan = self._plan
        reporting = plan.reporting
        if isinstance(error, reporting.raise_unfinalized):
            return error
        reported = underlying_provider_error(error)
        if reporting.report_terminal_error is not None:
            reporting.report_terminal_error(reported)
        finalized = finalize_provider_failure(
            error,
            provider_name=plan.provider_name,
            read_timeout_s=plan.read_timeout_s,
            request_id=self._execution.request_id,
            provider_failure_override=reporting.failure_override,
            upstream_evidence=reporting.upstream_evidence,
        )
        fields: JsonObject = {
            "exc_type": type(reported).__name__,
            "failure_kind": finalized.kind.value,
            "status_code": finalized.status_code,
            "provider_retryable": finalized.retryable,
        }
        if reporting.trace_error_message:
            fields["error_message"] = safe_provider_error_message(
                reported,
                attempt.sent_body if len(attempt.sent_body) > 0 else attempt.body,
            )
        self.trace("provider.response.error", fields)
        if self._execution.delivery is None:
            return finalized
        return public_stream_failure(
            finalized,
            source=source,
            body=attempt.body,
            protocol=plan.transport,
            normal_stop_seen=attempt.normal_stop_seen,
            responses_failure_payload=attempt.failure_payload(raw_error, finalized),
        )

    def trace(self, event: str, fields: Mapping[str, object]) -> None:
        plan = self._plan
        trace_event(
            stage="provider",
            event=event,
            source="provider",
            provider=plan.provider_name,
            request_id=self._execution.request_id,
            transport=plan.transport,
            **fields,
        )


async def _authorize(
    execution: ProviderExecution,
    attempt: ProviderAttempt,
    error: Exception,
    *,
    corrected: bool = False,
) -> bool:
    """Admission's permission to repeat this attempt with a repaired request.

    A corrected body can be free; repeating the same body uses a try.
    """
    if attempt.accepted:
        return execution.allow_correction() if corrected else execution.can_attempt
    action = await attempt.correct(error, free=corrected)
    return action is ProviderCorrectionAction.RETRY


def _unsafe(error: Exception) -> bool:
    """A failure whose source is unsafe owes the client no buffered frames."""
    return bool(
        isinstance(error, ExecutionFailure)
        and error.stream_context is not None
        and error.stream_context.source.unsafe_reason
    )
