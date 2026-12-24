"""The attempt loop every streaming provider transport shares."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, TypedDict, Unpack, override

import httpx
import pytest
from loguru import logger

if TYPE_CHECKING:
    from loguru import Message

from free_claude_code.config.constants import PROVIDER_MAX_ATTEMPTS_DEFAULT
from free_claude_code.core.diagnostics import attach_upstream_error_body
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.stream_delivery import (
    StreamDeliveryState,
    bind_stream_delivery,
)
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.stream_recovery import (
    ContinuationSeed,
    DeliveredPrefix,
    SourceRecoverySnapshot,
    StreamFailureContext,
)
from free_claude_code.core.trace import TraceFields
from free_claude_code.providers.admission import (
    ProviderAdmissionController,
    ProviderExecution,
    ProviderExecutionState,
    ProviderOperationKind,
)
from free_claude_code.providers.attempt_loop import (
    AttemptContext,
    AttemptPlan,
    FailureReporting,
    TransportAttempt,
    run_attempts,
)
from free_claude_code.providers.attempt_loop import loop as loop_module
from free_claude_code.providers.continuation import PublicRecovery
from free_claude_code.providers.history_negotiation import (
    HistoryModeCache,
    RequestHistory,
)
from free_claude_code.providers.http import ProviderAttemptScope
from free_claude_code.providers.request_correction import (
    CorrectionStep,
    Proposal,
    Rejection,
    RequestCorrector,
)
from tests.wire_payload import string_payload

BODY: JsonObject = {"model": "m", "n": 0, "messages": []}


class _RecordingAdmission(ProviderAdmissionController):
    """Immediate admission that keeps the executions the loop starts."""

    def __init__(
        self,
        *,
        max_attempts: int = PROVIDER_MAX_ATTEMPTS_DEFAULT,
        max_concurrency: int = 1_000,
        session_fair_queue_enabled: bool = False,
    ) -> None:
        super().__init__(
            provider_name="TEST",
            rate_limit=1_000_000,
            rate_window=1.0,
            max_concurrency=max_concurrency,
            max_attempts=max_attempts,
            base_delay=0.0,
            max_delay=0.0,
            jitter=0.0,
            session_fair_queue_enabled=session_fair_queue_enabled,
        )
        self.executions: list[ProviderExecution] = []

    @override
    def start_execution(
        self,
        *,
        request_id: str | None = None,
        model: str | None = None,
        session_id: str | None = None,
        fallback_available: bool = False,
        api_key_number: int = 1,
    ) -> ProviderExecution:
        execution = super().start_execution(
            request_id=request_id,
            model=model,
            session_id=session_id,
            fallback_available=fallback_available,
            api_key_number=api_key_number,
        )
        self.executions.append(execution)
        return execution


TIMEOUT = httpx.ReadTimeout("quiet upstream")


class _Unresolvable(Exception):
    pass


class _Unfinalized(Exception):
    pass


def _failure(status: int = 503, *, unsafe: bool = False) -> ExecutionFailure:
    return ExecutionFailure(
        kind=FailureKind.UPSTREAM,
        status_code=status,
        message=f"failed with {status}",
        retryable=status >= 500,
        stream_context=(
            StreamFailureContext(SourceRecoverySnapshot(unsafe_reason="native"))
            if unsafe
            else None
        ),
    )


def _http_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://provider.test/chat/completions")
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError(
        f"upstream returned {status}", request=request, response=response
    )


@dataclass(frozen=True)
class Step:
    """How one scripted attempt behaves."""

    prepare_error: Exception | None = None
    frames: tuple[str, ...] = ()
    error: Exception | None = None
    normal_stop: bool = False
    delay_before_frames: float = 0.0
    delay_after_frames: float = 0.0


@dataclass
class Record:
    traces: list[TraceFields]
    bodies: list[JsonObject] = field(default_factory=list)
    kinds: list[ProviderOperationKind] = field(default_factory=list)
    histories: list[RequestHistory] = field(default_factory=list)
    attempts_at_prepare: list[int] = field(default_factory=list)
    timings: list[dict[str, Any]] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)

    def events(self, name: str) -> list[TraceFields]:
        return [payload for payload in self.traces if payload["event"] == name]

    @property
    def outcomes(self) -> list[str]:
        return [
            string_payload(payload["outcome"])
            for payload in self.events("provider.attempt.resolved")
        ]


@pytest.fixture
def record(traces: list[TraceFields]) -> Iterator[Record]:
    result = Record(traces=traces)

    def sink(message: Message) -> None:
        extra_value: object = message.record["extra"]
        if not isinstance(extra_value, dict):
            return
        extra: dict[str, object] = {
            str(key): value for key, value in extra_value.items()
        }
        event = extra.get("event")
        if isinstance(event, str) and event.startswith("provider.timing."):
            result.timings.append(dict(extra))
        if event == "provider.attempt.failed":
            result.failures.append(dict(extra))

    handle = logger.add(sink, level="DEBUG")
    try:
        yield result
    finally:
        logger.remove(handle)


_REPORTING = FailureReporting(raise_unfinalized=(_Unfinalized,))


class _FailureReportingOverrides(TypedDict, total=False):
    first_frame_timeout_s: float | None
    fallback_client_errors: bool
    fallback_zero_frame_timeouts: bool
    upstream_evidence: bool
    trace_error_message: bool
    report_terminal_error: Callable[[Exception], None] | None


async def _run(
    record: Record,
    *steps: Step,
    correction: CorrectionStep | None = None,
    max_attempts: int = 3,
    body: JsonObject = BODY,
    delivery: StreamDeliveryState | None = None,
    admission: _RecordingAdmission | None = None,
    session_id: str | None = None,
    fallback_available: bool = False,
    read_timeout_s: float = 30,
    reporting: FailureReporting = _REPORTING,
    **reporting_fields: Unpack[_FailureReportingOverrides],
) -> tuple[list[str], BaseException | None]:
    admission = admission or _RecordingAdmission(max_attempts=max_attempts)
    script = iter(steps)

    class Scripted(TransportAttempt):
        def __init__(self, context: AttemptContext) -> None:
            super().__init__(context)
            self.streamed = False
            self.stopped = False
            self.step = next(script)
            record.bodies.append(context.body)
            record.kinds.append(context.operation_kind)
            record.histories.append(context.history)

        @override
        async def prepare(self) -> None:
            record.attempts_at_prepare.append(admission.executions[-1].attempts_started)
            if self.step.prepare_error is not None:
                raise self.step.prepare_error
            self.sent_body = {**self.body, "sent": True}

        @override
        async def stream(
            self, scope: ProviderAttemptScope
        ) -> AsyncIterator[StreamOutput]:
            self.streamed = True
            if self.step.delay_before_frames:
                await asyncio.sleep(self.step.delay_before_frames)
            for frame in self.step.frames:
                if not scope.attempt.accepted:
                    await scope.attempt.accept()
                yield StreamOutput((frame,))
            if self.step.delay_after_frames:
                await asyncio.sleep(self.step.delay_after_frames)
            self.stopped = self.step.normal_stop
            if self.step.error is not None:
                raise self.step.error

        @property
        @override
        def normal_stop_seen(self) -> bool:
            return self.stopped

        @override
        def resolvable(self, error: Exception) -> bool:
            return not isinstance(error, _Unresolvable)

        @override
        def abandon(self, error: Exception) -> tuple[StreamOutput, ...]:
            return (StreamOutput(("abandoned",)),) if self.streamed else ()

        @override
        def handoff(self) -> tuple[StreamOutput, ...]:
            return (StreamOutput(("handoff",)),)

    frames: list[str] = []
    raised: BaseException | None = None
    try:
        plan = _plan(
            admission,
            Scripted,
            correction,
            reporting=reporting,
            session_id=session_id,
            fallback_available=fallback_available,
            read_timeout_s=read_timeout_s,
            body=body,
            **reporting_fields,
        )
        with bind_stream_delivery(delivery) if delivery else nullcontext():
            async for output in run_attempts(plan):
                frames.extend(output.frames)
    except Exception as error:
        raised = error
    return frames, raised


def _plan(
    admission: ProviderAdmissionController,
    start: Callable[[AttemptContext], TransportAttempt],
    correction: CorrectionStep | None = None,
    reporting: FailureReporting = _REPORTING,
    session_id: str | None = None,
    fallback_available: bool = False,
    read_timeout_s: float = 30,
    body: JsonObject = BODY,
    **reporting_fields: Unpack[_FailureReportingOverrides],
) -> AttemptPlan:
    return AttemptPlan(
        body=body,
        admission=admission,
        request_id="loop",
        corrector=lambda: RequestCorrector(
            "messages", steps=(correction,) if correction is not None else ()
        ),
        start=start,
        reporting=replace(reporting, **reporting_fields),
        history_cache=HistoryModeCache(),
        read_timeout_s=read_timeout_s,
        provider_name="TEST",
        transport="messages",
        gateway_model="public",
        session_id=session_id,
        fallback_available=fallback_available,
    )


@pytest.mark.parametrize(
    ("transport", "body", "expected_input_field"),
    [
        ("messages", {"model": "m", "tools": [{"name": "tool"}]}, "messages"),
        ("chat", {"model": "m", "tools": [{"name": "tool"}]}, "messages"),
        ("responses", {"model": "m", "tools": [{"name": "tool"}]}, "input"),
        ("gemini", {"contents": [], "tools": [{"name": "tool"}]}, "contents"),
    ],
)
def test_diagnostic_probe_body_is_small_and_tool_free(
    transport: Literal["messages", "chat", "responses", "gemini"],
    body: JsonObject,
    expected_input_field: str,
) -> None:
    probe = loop_module.build_diagnostic_probe_body(body, transport)

    assert probe is not None
    assert expected_input_field in probe
    assert "tools" not in probe
    assert _request_size_bytes(probe) < 1_000


def _request_size_bytes(body: JsonObject) -> int:
    return len(json.dumps(body, separators=(",", ":")).encode())


@pytest.mark.asyncio
async def test_large_repeated_failure_with_two_successful_probes_requests_compaction(
    record: Record,
) -> None:
    large_body: JsonObject = {
        "model": "m",
        "messages": [{"role": "user", "content": "x" * (300 * 1024)}],
        "tools": [{"name": "example", "description": "tool"}],
    }

    _, raised = await _run(
        record,
        Step(error=_http_error(503)),
        Step(error=_http_error(503)),
        Step(error=_http_error(503)),
        Step(frames=("OK",)),
        Step(frames=("OK",)),
        body=large_body,
    )

    assert isinstance(raised, ExecutionFailure)
    assert raised.kind is FailureKind.CONTEXT_WINDOW_EXCEEDED
    assert raised.status_code == 400
    assert "/compact" in raised.message
    assert len(record.bodies) == 5
    assert record.bodies[3]["messages"] == [
        {"role": "user", "content": "Reply with OK."}
    ]
    assert "tools" not in record.bodies[3]
    assert "tools" not in record.bodies[4]


@pytest.mark.asyncio
async def test_failed_small_probe_preserves_large_request_failure(
    record: Record,
) -> None:
    large_body: JsonObject = {
        "model": "m",
        "messages": [{"role": "user", "content": "x" * (300 * 1024)}],
    }

    _, raised = await _run(
        record,
        Step(error=_http_error(503)),
        Step(error=_http_error(503)),
        Step(error=_http_error(503)),
        Step(error=_http_error(503)),
        body=large_body,
    )

    assert isinstance(raised, ExecutionFailure)
    assert raised.kind is FailureKind.OVERLOADED
    assert raised.status_code == 529
    assert len(record.bodies) == 4


@pytest.mark.asyncio
async def test_compaction_requires_both_small_probes_to_succeed(
    record: Record,
) -> None:
    large_body: JsonObject = {
        "model": "m",
        "messages": [{"role": "user", "content": "x" * (300 * 1024)}],
    }

    _, raised = await _run(
        record,
        Step(error=_http_error(503)),
        Step(error=_http_error(503)),
        Step(error=_http_error(503)),
        Step(frames=("OK",)),
        Step(error=_http_error(503)),
        body=large_body,
    )

    assert isinstance(raised, ExecutionFailure)
    assert raised.kind is FailureKind.OVERLOADED
    assert len(record.bodies) == 5


@pytest.mark.asyncio
async def test_small_request_failure_does_not_run_diagnostic_probes(
    record: Record,
) -> None:
    _, raised = await _run(
        record,
        Step(error=_http_error(503)),
        Step(error=_http_error(503)),
        Step(error=_http_error(503)),
        body={"model": "m", "messages": [{"role": "user", "content": "hello"}]},
    )

    assert isinstance(raised, ExecutionFailure)
    assert raised.kind is FailureKind.OVERLOADED
    assert len(record.bodies) == 3


@pytest.mark.asyncio
async def test_success_prepares_before_admission_and_traces_its_lifecycle(
    record: Record,
) -> None:
    frames, raised = await _run(record, Step(frames=("a", "b")))

    assert (frames, raised) == (["a", "b"], None)
    assert record.attempts_at_prepare == [0]
    assert record.outcomes == ["accepted"]
    sent = record.events("provider.request.sent")
    assert [(event["transport"], event["downstream_model"]) for event in sent] == [
        ("messages", "m")
    ]
    assert len(record.events("provider.response.completed")) == 1
    assert [event["event"] for event in record.timings] == [
        "provider.timing.admission_completed",
        "provider.timing.first_output",
        "provider.timing.stream_finished",
    ]
    assert record.timings[0]["recovery_gate_wait_ms"] >= 0
    assert record.timings[0]["capacity_wait_ms"] >= 0
    assert record.timings[0]["admission_wait_ms"] >= 0
    assert record.timings[1]["first_output_ms"] >= 0
    assert record.timings[2]["outcome"] == "completed"
    assert record.timings[2]["produced_output"] is True
    assert record.timings[2]["provider_output_wait_ms"] >= 0
    assert record.timings[2]["provider_output_wait_max_ms"] >= 0
    assert record.timings[2]["downstream_pause_ms"] >= 0
    assert record.timings[2]["output_frame_count"] == 2
    assert record.timings[2]["output_bytes"] == 2
    assert record.timings[2]["upstream_model"] == "m"
    assert record.timings[2]["prompt_size_bytes"] > 0
    assert record.timings[2]["first_frame_ms"] >= 0
    assert record.timings[2]["connection_state"] == "unknown"
    assert record.timings[2]["exception_type"] is None
    assert record.timings[2]["read_timeout_s"] == 30
    assert record.timings[2]["first_frame_timeout_s"] is None
    assert record.timings[2]["input_item_count"] == 0
    assert record.timings[2]["tool_definition_count"] is None
    assert record.timings[2]["provider_yield_count"] >= 1
    assert record.timings[2]["last_provider_wait_ms"] >= 0


@pytest.mark.asyncio
async def test_attempt_plan_forwards_fallback_availability(record: Record) -> None:
    admission = _RecordingAdmission()
    frames, raised = await _run(
        record,
        Step(frames=("frame",)),
        admission=admission,
        fallback_available=True,
    )

    assert (frames, raised) == (["frame"], None)
    [execution] = admission.executions
    assert execution.fallback_available


@pytest.mark.asyncio
async def test_stream_failure_logs_exception_type_without_message(
    record: Record,
) -> None:
    frames, raised = await _run(
        record, Step(error=_Unresolvable("private failure detail"))
    )

    assert frames == []
    assert isinstance(raised, _Unresolvable)
    [finished] = [
        event
        for event in record.timings
        if event["event"] == "provider.timing.stream_finished"
    ]
    assert finished["outcome"] == "interrupted"
    assert finished["exception_type"] == "_Unresolvable"
    assert finished["exception_phase"] == "awaiting_provider_output"
    assert "private failure detail" not in str(record.timings)


@pytest.mark.asyncio
async def test_first_frame_timeout_retries_zero_frame_attempt(
    record: Record,
) -> None:
    frames, raised = await _run(
        record,
        Step(frames=("late",), delay_before_frames=0.05),
        Step(frames=("ok",)),
        max_attempts=2,
        first_frame_timeout_s=0.005,
    )

    assert (frames, raised) == (["abandoned", "ok"], None)
    [failed, succeeded] = [
        event
        for event in record.timings
        if event["event"] == "provider.timing.stream_finished"
    ]
    assert failed["exception_type"] == "FirstFrameTimeout"
    assert failed["output_frame_count"] == 0
    assert succeeded["exception_type"] is None
    assert succeeded["output_frame_count"] == 1


@pytest.mark.asyncio
async def test_provider_queue_wait_does_not_consume_first_frame_timeout(
    record: Record,
) -> None:
    admission = _RecordingAdmission(
        max_attempts=1, max_concurrency=1, session_fair_queue_enabled=True
    )
    blocker = admission.start_execution(
        request_id="blocker", model="m", session_id="blocker-session"
    )
    blocker_attempt = await blocker.open_attempt(ProviderOperationKind.MODEL_DISCOVERY)
    response = asyncio.create_task(
        _run(
            record,
            Step(frames=("ok",)),
            admission=admission,
            session_id="client-session",
            first_frame_timeout_s=0.1,
        )
    )
    await asyncio.sleep(0.2)
    assert not response.done()

    await blocker_attempt.aclose()
    blocker.succeed()
    frames, raised = await asyncio.wait_for(response, 1)

    assert (frames, raised) == (["ok"], None)
    admission.close()


@pytest.mark.asyncio
async def test_first_nim_timeout_hands_off_to_model_fallback(
    record: Record,
) -> None:
    delivery = StreamDeliveryState()
    frames, raised = await _run(
        record,
        Step(delay_before_frames=0.03),
        max_attempts=3,
        delivery=delivery,
        first_frame_timeout_s=0.005,
        fallback_zero_frame_timeouts=True,
    )

    assert frames == ["abandoned"]
    assert isinstance(raised, ExecutionFailure)
    assert raised.retryable
    assert delivery.zero_frame_retry_used
    assert len(record.bodies) == 1
    [failed] = [
        event
        for event in record.timings
        if event["event"] == "provider.timing.stream_finished"
    ]
    assert failed["exception_type"] == "FirstFrameTimeout"
    assert failed["output_frame_count"] == 0


@pytest.mark.asyncio
async def test_first_frame_timeout_stops_applying_after_first_frame(
    record: Record,
) -> None:
    frames, raised = await _run(
        record,
        Step(frames=("ok",), delay_after_frames=0.02),
        first_frame_timeout_s=0.005,
    )

    assert (frames, raised) == (["ok"], None)


@pytest.mark.asyncio
async def test_client_error_skips_generic_correction_but_allows_provider_correction(
    record: Record,
) -> None:
    generic_calls: list[Rejection] = []
    provider_calls: list[Rejection] = []

    def propose(calls: list[Rejection]):
        def correction(rejection: Rejection) -> Proposal:
            calls.append(rejection)
            return Proposal({**rejection.body, "n": 1})

        return correction

    _, generic_error = await _run(
        record,
        Step(error=_http_error(400)),
        correction=CorrectionStep("generic", propose(generic_calls)),
        max_attempts=3,
        fallback_client_errors=True,
    )
    assert isinstance(generic_error, ExecutionFailure)
    assert generic_calls == []
    assert len(record.bodies) == 1
    assert record.failures[-1]["status_code"] == 400
    assert record.failures[-1]["model"] == "m"
    assert record.failures[-1]["exception_type"] == "HTTPStatusError"
    assert record.failures[-1]["outcome"] == "failed"

    record.bodies.clear()
    _, provider_error = await _run(
        record,
        Step(error=_http_error(400)),
        Step(frames=("ok",)),
        correction=CorrectionStep("provider_specific", propose(provider_calls)),
        max_attempts=3,
        fallback_client_errors=True,
    )
    assert provider_error is None
    assert len(provider_calls) == 1
    assert len(record.bodies) == 2


def test_safe_provider_error_preview_redacts_prompt_and_credentials() -> None:
    error = Exception(
        '{"error":{"message":"Invalid private phrase; authorization: Bearer '
        'nvapi-1234567890abcdef"}}'
    )
    preview = loop_module._safe_provider_error_message(
        error,
        {"messages": [{"role": "user", "content": "private phrase"}]},
    )

    assert preview is not None
    assert len(preview) <= 200
    assert "private phrase" not in preview
    assert "nvapi-1234567890abcdef" not in preview


def test_safe_provider_error_preview_does_not_redact_short_metadata_substrings() -> (
    None
):
    preview = loop_module._safe_provider_error_message(
        Exception("Provider produced no output frame before the deadline"),
        {"model": "m", "messages": [{"role": "user", "content": "m"}]},
    )

    assert preview == "Provider produced no output frame before the deadline"


@pytest.mark.asyncio
async def test_long_stream_logs_safe_progress_metadata(
    record: Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop_module, "_STREAM_PROGRESS_INTERVAL_SECONDS", 0.005)

    frames, raised = await _run(
        record, Step(frames=("private frame",), delay_before_frames=0.02)
    )

    assert (frames, raised) == (["private frame"], None)
    progress = [
        event
        for event in record.timings
        if event["event"] == "provider.timing.stream_progress"
    ]
    assert progress
    assert progress[0]["phase"] == "awaiting_provider_output"
    assert progress[0]["output_frame_count"] == 0
    assert progress[0]["read_timeout_s"] == 30
    assert progress[0]["first_frame_timeout_s"] is None
    assert progress[0]["input_item_count"] == 0
    assert progress[0]["tool_definition_count"] is None
    assert "private frame" not in str(progress)


@pytest.mark.asyncio
async def test_slow_provider_read_logs_only_timing_and_request_shape(
    record: Record,
) -> None:
    frames, raised = await _run(
        record,
        Step(frames=("private frame",), delay_before_frames=0.02),
        read_timeout_s=0.01,
    )

    assert (frames, raised) == (["private frame"], None)
    [slow_read] = [
        event
        for event in record.timings
        if event["event"] == "provider.timing.slow_read"
    ]
    assert slow_read["provider_read_index"] == 1
    assert slow_read["read_wait_ms"] >= slow_read["slow_read_threshold_ms"]
    assert slow_read["input_item_count"] == 0
    assert slow_read["tool_definition_count"] is None
    assert "private frame" not in str(slow_read)


@pytest.mark.asyncio
async def test_preparation_failure_opens_no_attempt_and_is_terminal(
    record: Record,
) -> None:
    frames, raised = await _run(record, Step(prepare_error=_failure(503)), Step())

    assert isinstance(raised, ExecutionFailure) and raised.status_code == 503
    assert frames == []
    assert record.attempts_at_prepare == [0]
    assert record.outcomes == []


@pytest.mark.asyncio
async def test_retryable_failure_before_acceptance_retries_the_same_body(
    record: Record,
) -> None:
    frames, raised = await _run(record, Step(error=_failure(503)), Step(frames=("ok",)))

    assert (frames, raised) == (["abandoned", "ok"], None)
    assert record.bodies == [BODY] * 2
    assert record.attempts_at_prepare == [0, 1]
    assert record.histories[0] is record.histories[1]
    assert record.outcomes == ["retryable_failure", "accepted"]
    assert len(record.events("provider.recovery.early_retry")) == 1


@dataclass
class _Taught:
    applied: int = 0

    def apply(self) -> None:
        self.applied += 1


def _teaching(rejections: list[Rejection], lesson: _Taught) -> CorrectionStep:
    def propose(rejection: Rejection) -> Proposal:
        rejections.append(rejection)
        return Proposal({**rejection.body, "n": 1}, "set n", lesson)

    return CorrectionStep("fix", propose)


@pytest.mark.asyncio
async def test_corrected_rejection_retries_with_the_corrected_body(
    record: Record,
) -> None:
    rejections: list[Rejection] = []
    lesson = _Taught()

    frames, raised = await _run(
        record,
        Step(error=_failure(400)),
        Step(frames=("ok",)),
        correction=_teaching(rejections, lesson),
    )

    assert (frames, raised) == (["abandoned", "ok"], None)
    assert record.bodies == [BODY, {**BODY, "n": 1}]
    assert [rejection.sent_body for rejection in rejections] == [{**BODY, "sent": True}]
    # The correction is authorized before admission could judge the rejection.
    assert record.outcomes == ["corrected", "accepted"]
    assert lesson.applied == 1
    [corrected] = record.events("provider.request.corrected")
    assert (corrected["step"], corrected["note"]) == ("fix", "set n")


@pytest.mark.asyncio
async def test_a_lesson_is_applied_even_when_no_attempt_remains(record: Record) -> None:
    lesson = _Taught()

    _, raised = await _run(
        record,
        Step(error=_failure(400)),
        correction=_teaching([], lesson),
        max_attempts=1,
    )

    assert isinstance(raised, ExecutionFailure) and raised.status_code == 400
    assert lesson.applied == 1
    assert record.events("provider.request.corrected") == []


@pytest.mark.asyncio
async def test_exhausted_attempts_raise_the_resolved_failure(record: Record) -> None:
    frames, raised = await _run(
        record, Step(error=_failure(503)), Step(error=_failure(503)), max_attempts=2
    )

    assert isinstance(raised, ExecutionFailure) and raised.status_code == 503
    assert frames == ["abandoned", "abandoned"]
    [error] = record.events("provider.response.error")
    assert error["transport"] == "messages"
    assert "error_message" not in error


@pytest.mark.asyncio
async def test_unsafe_failure_owes_no_abandoned_frames(record: Record) -> None:
    frames, raised = await _run(
        record, Step(frames=("a",), error=_failure(503, unsafe=True)), max_attempts=1
    )

    assert isinstance(raised, ExecutionFailure)
    assert frames == ["a"]


@pytest.mark.asyncio
async def test_unresolvable_error_is_raised_without_resolution(record: Record) -> None:
    error = _Unresolvable("local check")
    frames, raised = await _run(record, Step(error=error), Step(frames=("ok",)))

    assert raised is error
    assert frames == []
    assert record.events("provider.response.error") == []
    assert len(record.bodies) == 1


@pytest.mark.asyncio
async def test_unfinalized_failure_is_raised_as_itself(record: Record) -> None:
    error = _Unfinalized("caller error")
    _, raised = await _run(record, Step(error=error), max_attempts=1)

    assert raised is error
    assert raised.__cause__ is None


def _delivered(text: str) -> StreamDeliveryState:
    state = StreamDeliveryState()
    state.bind_prefix(
        lambda: DeliveredPrefix(
            text=text,
            thinking="",
            has_calls=False,
            eligible=True,
            can_handoff=True,
            unsafe_reason=None,
            continuation=ContinuationSeed(
                "messages", ({"type": "text", "text": text},)
            ),
        )
    )
    state.release_content()
    return state


@pytest.mark.asyncio
async def test_preparation_failure_after_delivered_content_is_terminal(
    record: Record,
) -> None:
    # The first attempt delivers text and fails, so the loop continues. A
    # retryable credential failure while preparing that continuation must end
    # the execution: it spent no attempt, so continuing again would never stop.
    frames, raised = await _run(
        record,
        Step(frames=("a",), error=_failure(503)),
        Step(prepare_error=_failure(503)),
        Step(prepare_error=_failure(503)),
        max_attempts=5,
        delivery=_delivered("a"),
    )

    assert isinstance(raised, ExecutionFailure) and raised.status_code == 503
    assert frames == ["a", "abandoned"]
    assert record.histories[0] is not record.histories[1]
    assert record.kinds == [
        ProviderOperationKind.GENERATION,
        ProviderOperationKind.CONTINUATION,
    ]


@pytest.mark.asyncio
async def test_early_close_finishes_transport_cleanup_before_releasing_admission() -> (
    None
):
    events: list[str] = []

    class Resource:
        async def aclose(self) -> None:
            events.append("scope resource closed")

    class Held(TransportAttempt):
        @override
        async def stream(
            self, scope: ProviderAttemptScope
        ) -> AsyncIterator[StreamOutput]:
            _ = scope.retain(Resource())
            await scope.attempt.accept()
            try:
                yield StreamOutput(("a",))
                yield StreamOutput(("b",))
            finally:
                await asyncio.sleep(0)
                events.append("transport cleanup finished")

    outputs = run_attempts(_plan(_RecordingAdmission(), Held))
    assert (await anext(outputs)).frames == ("a",)
    await outputs.aclose()

    assert events == ["transport cleanup finished", "scope resource closed"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("step", "close_early", "state"),
    [
        (Step(frames=("a", "b")), False, ProviderExecutionState.SUCCEEDED),
        (Step(error=_Unfinalized("caller")), False, ProviderExecutionState.FAILED),
        (Step(frames=("a", "b")), True, ProviderExecutionState.ABANDONED),
    ],
)
async def test_loop_owns_the_execution_lifecycle(
    step: Step, close_early: bool, state: ProviderExecutionState
) -> None:
    class Scripted(TransportAttempt):
        @override
        async def stream(
            self, scope: ProviderAttemptScope
        ) -> AsyncIterator[StreamOutput]:
            for frame in step.frames:
                if not scope.attempt.accepted:
                    await scope.attempt.accept()
                yield StreamOutput((frame,))
            if step.error is not None:
                raise step.error

    admission = _RecordingAdmission()
    outputs = run_attempts(_plan(admission, Scripted))
    assert admission.executions == []
    try:
        if close_early:
            await anext(outputs)
            await outputs.aclose()
        else:
            async for _ in outputs:
                pass
    except _Unfinalized:
        pass

    [execution] = admission.executions
    assert (execution.request_id, execution.model) == ("loop", "m")
    assert execution.state is state


@pytest.mark.asyncio
async def test_hidden_stop_accepts_and_never_restarts(record: Record) -> None:
    frames, raised = await _run(
        record,
        Step(error=TIMEOUT, normal_stop=True),
        Step(frames=("ok",)),
        delivery=StreamDeliveryState(),
    )

    assert isinstance(raised, ExecutionFailure)
    assert frames == ["abandoned"]
    assert record.outcomes == ["accepted"]
    assert len(record.bodies) == 1


@pytest.mark.asyncio
async def test_accepted_undelivered_attempt_restarts_cleanly(record: Record) -> None:
    frames, raised = await _run(
        record,
        Step(frames=("a",), error=TIMEOUT),
        Step(frames=("ok",)),
        delivery=StreamDeliveryState(),
    )

    assert (frames, raised) == (["a", "abandoned", "ok"], None)
    assert record.bodies == [BODY] * 2
    assert len(record.events("provider.recovery.early_retry")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("recovered", "frames", "kinds"),
    [
        (
            PublicRecovery({**BODY, "continued": True}),
            ["a", "abandoned", "ok"],
            [ProviderOperationKind.GENERATION, ProviderOperationKind.CONTINUATION],
        ),
        (
            PublicRecovery(),
            ["a", "abandoned", "handoff"],
            [ProviderOperationKind.GENERATION],
        ),
    ],
)
async def test_delivered_content_recovers_publicly(
    monkeypatch: pytest.MonkeyPatch,
    record: Record,
    recovered: PublicRecovery,
    frames: list[str],
    kinds: list[ProviderOperationKind],
) -> None:
    def replace_public_recovery(*_: object, **__: object) -> PublicRecovery:
        return recovered

    monkeypatch.setattr(loop_module, "public_recovery", replace_public_recovery)
    outputs, raised = await _run(
        record,
        Step(frames=("a",), error=TIMEOUT),
        Step(frames=("ok",)),
        delivery=_delivered("a"),
    )

    assert (outputs, raised) == (frames, None)
    assert record.kinds == kinds


@pytest.mark.asyncio
async def test_terminal_report_and_message_trace_are_opt_in(record: Record) -> None:
    reported: list[Exception] = []
    rejected = _failure(400)
    _, raised = await _run(
        record,
        Step(error=rejected),
        reporting=replace(
            _REPORTING, report_terminal_error=reported.append, trace_error_message=True
        ),
    )

    assert isinstance(raised, ExecutionFailure)
    assert reported == [rejected]
    [error] = record.events("provider.response.error")
    assert string_payload(error["error_message"]) != ""


@pytest.mark.asyncio
@pytest.mark.parametrize("upstream_evidence", [False, True])
async def test_upstream_evidence_is_reported_only_when_requested(
    record: Record, upstream_evidence: bool
) -> None:
    rejected = _failure(400)
    attach_upstream_error_body(rejected, '{"type":"error","detail":"evidence"}')
    _, raised = await _run(
        record,
        Step(error=rejected),
        reporting=replace(_REPORTING, upstream_evidence=upstream_evidence),
    )

    assert isinstance(raised, ExecutionFailure)
    assert ('"detail":"evidence"' in raised.message) is upstream_evidence
