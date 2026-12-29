"""The attempt loop every streaming provider transport shares."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import override

import httpx
import pytest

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

    def __init__(self, *, max_attempts: int = PROVIDER_MAX_ATTEMPTS_DEFAULT) -> None:
        super().__init__(
            provider_name="TEST",
            rate_limit=1_000_000,
            rate_window=1.0,
            max_concurrency=1_000,
            max_attempts=max_attempts,
            base_delay=0.0,
            max_delay=0.0,
            jitter=0.0,
        )
        self.executions: list[ProviderExecution] = []

    @override
    def start_execution(
        self,
        *,
        request_id: str | None = None,
        model: str | None = None,
        api_key_number: int = 1,
    ) -> ProviderExecution:
        execution = super().start_execution(
            request_id=request_id, model=model, api_key_number=api_key_number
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


@dataclass(frozen=True)
class Step:
    """How one scripted attempt behaves."""

    prepare_error: Exception | None = None
    frames: tuple[str, ...] = ()
    error: Exception | None = None
    normal_stop: bool = False


@dataclass
class Record:
    traces: list[TraceFields]
    bodies: list[JsonObject] = field(default_factory=list)
    kinds: list[ProviderOperationKind] = field(default_factory=list)
    histories: list[RequestHistory] = field(default_factory=list)
    attempts_at_prepare: list[int] = field(default_factory=list)

    def events(self, name: str) -> list[TraceFields]:
        return [payload for payload in self.traces if payload["event"] == name]

    @property
    def outcomes(self) -> list[str]:
        return [
            string_payload(payload["outcome"])
            for payload in self.events("provider.attempt.resolved")
        ]


@pytest.fixture
def record(traces: list[TraceFields]) -> Record:
    return Record(traces=traces)


_REPORTING = FailureReporting(raise_unfinalized=(_Unfinalized,))


async def _run(
    record: Record,
    *steps: Step,
    correction: CorrectionStep | None = None,
    max_attempts: int = 3,
    delivery: StreamDeliveryState | None = None,
    reporting: FailureReporting = _REPORTING,
) -> tuple[list[str], BaseException | None]:
    admission = _RecordingAdmission(max_attempts=max_attempts)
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
            for frame in self.step.frames:
                if not scope.attempt.accepted:
                    await scope.attempt.accept()
                yield StreamOutput((frame,))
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
        plan = _plan(admission, Scripted, correction, reporting)
        with bind_stream_delivery(delivery) if delivery is not None else nullcontext():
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
) -> AttemptPlan:
    return AttemptPlan(
        body=BODY,
        admission=admission,
        request_id="loop",
        corrector=lambda: RequestCorrector(
            "messages", steps=(correction,) if correction is not None else ()
        ),
        start=start,
        reporting=reporting,
        history_cache=HistoryModeCache(),
        read_timeout_s=30,
        provider_name="TEST",
        transport="messages",
        gateway_model="public",
    )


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


def _teaching(
    rejections: list[Rejection], lesson: _Taught, *, once: bool = True
) -> CorrectionStep:
    def propose(rejection: Rejection) -> Proposal | None:
        error = rejection.error
        if not isinstance(error, ExecutionFailure) or error.status_code != 400:
            return None
        rejections.append(rejection)
        return Proposal({**rejection.body, "n": 1}, "set n", lesson)

    return CorrectionStep("fix", propose, once=once)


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
async def test_corrected_requests_leave_every_try_for_real_failures(
    record: Record,
) -> None:
    _, raised = await _run(
        record,
        *[Step(error=_failure(400))] * 2,
        *[Step(error=_failure(503))] * 3,
        correction=_teaching([], _Taught(), once=False),
        max_attempts=3,
    )

    assert isinstance(raised, ExecutionFailure) and raised.status_code == 503
    assert record.outcomes == ["corrected"] * 2 + ["retryable_failure"] * 3
    assert record.attempts_at_prepare == [0, 1, 2, 3, 4]


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted", [False, True])
async def test_a_single_try_still_sends_a_corrected_request(
    record: Record, accepted: bool
) -> None:
    rejected = ("a",) if accepted else ()

    frames, raised = await _run(
        record,
        Step(frames=rejected, error=_failure(400)),
        Step(frames=("ok",)),
        correction=_teaching([], _Taught()),
        max_attempts=1,
        delivery=StreamDeliveryState(),
    )

    assert (frames, raised) == ([*rejected, "abandoned", "ok"], None)
    assert record.bodies == [BODY, {**BODY, "n": 1}]


@pytest.mark.asyncio
@pytest.mark.parametrize("max_attempts", [1, 3])
@pytest.mark.parametrize("accepted", [False, True])
async def test_corrections_use_tries_after_five_free_ones(
    record: Record, max_attempts: int, accepted: bool
) -> None:
    lesson = _Taught()
    calls = max_attempts + 5

    _, raised = await _run(
        record,
        *[Step(frames=("a",) if accepted else (), error=_failure(400))] * calls,
        correction=_teaching([], lesson, once=False),
        max_attempts=max_attempts,
        delivery=StreamDeliveryState(),
    )

    assert isinstance(raised, ExecutionFailure) and raised.status_code == 400
    assert len(record.bodies) == calls
    assert len(record.events("provider.request.corrected")) == calls - 1
    # The last rejection still teaches, although nothing may be resent.
    assert lesson.applied == calls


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
