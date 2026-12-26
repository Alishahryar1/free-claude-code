"""Provider-owned admission and coordinated recovery contracts."""

import asyncio
import ssl
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import httpx2
import openai
import pytest

from free_claude_code.config.constants import PROVIDER_MAX_ATTEMPTS_DEFAULT
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.stream_delivery import (
    StreamDeliveryState,
    bind_stream_delivery,
)
from free_claude_code.core.trace import TraceFields
from free_claude_code.providers import failure_reporting
from free_claude_code.providers.admission import (
    ProviderAdmissionController,
    ProviderAttempt,
    ProviderCorrectionAction,
    ProviderExecution,
    ProviderExecutionState,
    ProviderOperationKind,
)
from free_claude_code.providers.admission_policy import ProviderAdmissionLimits
from free_claude_code.providers.http import ProviderAttemptScope
from free_claude_code.providers.recovery_errors import ProviderRecoveryExhausted
from free_claude_code.providers.stream_recovery import TruncatedProviderStreamError
from tests.assertions import cancel_and_assert_cancelled
from tests.mock_calls import keyword_arguments
from tests.providers.admission_support import (
    RecoveryClock,
    admission_controller,
    assert_single_slot_available,
    http_status_error,
    open_generation_attempt,
    trace_events,
)
from tests.wire_payload import string_payload


def _controller(
    *,
    provider_name: str = "TEST",
    rate_limit: int = 1_000_000,
    rate_window: float = 1.0,
    max_concurrency: int = 1_000,
    max_attempts: int = PROVIDER_MAX_ATTEMPTS_DEFAULT,
    base_delay: float = 0.0,
    max_delay: float = 0.0,
) -> ProviderAdmissionController:
    return ProviderAdmissionController(
        provider_name=provider_name,
        rate_limit=rate_limit,
        rate_window=rate_window,
        max_concurrency=max_concurrency,
        max_attempts=max_attempts,
        base_delay=base_delay,
        max_delay=max_delay,
        jitter=0.0,
    )


def _status_error(
    status: int, *, retry_after: str | None = None
) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://provider.test/chat/completions")
    headers = {"retry-after": retry_after} if retry_after is not None else None
    response = httpx.Response(status, request=request, headers=headers)
    return httpx.HTTPStatusError(
        f"upstream returned {status}", request=request, response=response
    )


async def _open(execution: ProviderExecution) -> ProviderAttempt:
    return await execution.open_attempt(ProviderOperationKind.GENERATION)


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        (
            lambda: ProviderAdmissionController(provider_name="TEST", rate_limit=0),
            "rate_limit",
        ),
        (
            lambda: ProviderAdmissionController(provider_name="TEST", rate_window=0),
            "rate_window",
        ),
        (
            lambda: ProviderAdmissionController(
                provider_name="TEST", max_concurrency=0
            ),
            "max_concurrency",
        ),
        (
            lambda: ProviderAdmissionController(provider_name="TEST", max_attempts=0),
            "max_attempts",
        ),
        (
            lambda: ProviderAdmissionController(provider_name="TEST", base_delay=-1),
            "base_delay",
        ),
        (
            lambda: ProviderAdmissionController(
                provider_name="TEST", base_delay=2, max_delay=1
            ),
            "max_delay",
        ),
    ],
)
def test_admission_rejects_invalid_configuration(
    factory: Callable[[], ProviderAdmissionController], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = factory()


@pytest.mark.asyncio
async def test_execution_exposes_one_bounded_attempt_budget() -> None:
    execution = admission_controller(max_attempts=2).start_execution()

    assert execution.max_attempts == 2
    assert execution.attempts_started == 0
    assert execution.attempts_remaining == 2
    assert execution.can_attempt
    first = await execution.open_attempt(ProviderOperationKind.GENERATION)
    await first.aclose()
    second = await execution.open_attempt(ProviderOperationKind.GENERATION)
    await second.aclose()
    assert not execution.can_attempt
    assert execution.attempts_remaining == 0
    with pytest.raises(RuntimeError, match="exhausted"):
        await execution.open_attempt(ProviderOperationKind.GENERATION)


@pytest.mark.asyncio
async def test_execution_allows_only_one_active_physical_attempt() -> None:
    execution = admission_controller().start_execution()
    attempt = await open_generation_attempt(execution)

    with pytest.raises(RuntimeError, match="active attempt"):
        await open_generation_attempt(execution)

    await attempt.aclose()


@pytest.mark.asyncio
async def test_queued_opens_cannot_claim_the_same_execution_twice() -> None:
    controller = admission_controller(max_concurrency=2)
    blockers = [
        await open_generation_attempt(controller.start_execution()) for _ in range(2)
    ]
    execution = controller.start_execution()
    pending = [
        asyncio.create_task(open_generation_attempt(execution)) for _ in range(2)
    ]
    await asyncio.sleep(0)
    assert all(not task.done() for task in pending)
    for blocker in blockers:
        await blocker.accept()
        await blocker.aclose()

    async with asyncio.timeout(1):
        results = await asyncio.gather(*pending, return_exceptions=True)
        errors = [result for result in results if isinstance(result, RuntimeError)]
        assert len(errors) == 1 and "active attempt" in str(errors[0])
        (attempt,) = [
            result for result in results if isinstance(result, ProviderAttempt)
        ]
        assert execution.attempts_started == 1
        with pytest.raises(RuntimeError, match="active attempt"):
            await open_generation_attempt(execution)
        # The failed claim must have returned its slot without closing the winner.
        await assert_single_slot_available(controller)
        await attempt.accept()
        await attempt.aclose()


@pytest.mark.asyncio
async def test_attempt_outcome_and_close_are_idempotent() -> None:
    controller = admission_controller(max_concurrency=1)
    execution = controller.start_execution()
    error = http_status_error(400)

    with patch("free_claude_code.providers.admission.trace_event") as trace:
        attempt = await open_generation_attempt(execution)
        first = await attempt.fail(error)
        repeated = await attempt.fail(http_status_error(503))
        await attempt.accept()
        assert await attempt.correct(error) is ProviderCorrectionAction.FINAL
        await attempt.aclose()
        await attempt.aclose()

    assert not first.retryable
    assert not first.retry_allowed
    assert not repeated.retryable
    assert not repeated.retry_allowed
    resolved = [
        call.kwargs
        for call in trace.call_args_list
        if call.kwargs.get("event") == "provider.attempt.resolved"
    ]
    assert len(resolved) == 1
    assert resolved[0]["outcome"] == "rejected"

    replacement = await asyncio.wait_for(
        open_generation_attempt(controller.start_execution()),
        timeout=1,
    )
    await replacement.accept()
    await replacement.aclose()


@pytest.mark.asyncio
async def test_deterministic_correction_is_typed_and_final_at_exhaustion() -> None:
    execution = admission_controller(max_attempts=2).start_execution()
    error = http_status_error(400)

    first = await open_generation_attempt(execution)
    with pytest.raises(RuntimeError, match="active attempt"):
        await open_generation_attempt(execution)
    assert await first.correct(error) is ProviderCorrectionAction.RETRY
    await first.aclose()
    state_after_retry = execution.state
    assert state_after_retry is ProviderExecutionState.ACTIVE
    assert execution.last_failure is error
    assert execution.attempts_remaining == 1

    final = await open_generation_attempt(execution)
    assert await final.correct(error) is ProviderCorrectionAction.FINAL
    await final.aclose()
    assert execution.state is ProviderExecutionState.FAILED
    assert execution.last_failure is error
    assert execution.attempts_remaining == 0


@pytest.mark.asyncio
async def test_model_client_error_circuit_opens_after_three_errors_and_expires(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller(provider_name="NIM", max_attempts=2)
    for status in (404, 404, 404):
        execution = controller.start_execution(model="broken")
        attempt = await _open(execution)
        decision = await attempt.fail(_status_error(status))
        assert not decision.retryable
        await attempt.aclose()

    skipped = controller.start_execution(model="broken")
    with pytest.raises(ExecutionFailure, match="Model skipped") as error:
        await _open(skipped)
    assert error.value.status_code == 404
    assert skipped.attempts_started == 0

    other_model = await _open(controller.start_execution(model="healthy"))
    await other_model.accept()
    await other_model.aclose()

    recovery_clock.now += 300
    recovered = await _open(controller.start_execution(model="broken"))
    await recovered.accept()
    await recovered.aclose()


@pytest.mark.asyncio
async def test_model_client_error_circuit_uses_a_rolling_two_minute_window(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller(provider_name="NIM", max_attempts=2)
    for _ in range(2):
        attempt = await _open(controller.start_execution(model="broken"))
        await attempt.fail(_status_error(404))
        await attempt.aclose()

    recovery_clock.now += 120
    last = await _open(controller.start_execution(model="broken"))
    await last.fail(_status_error(404))
    await last.aclose()

    admitted = await _open(controller.start_execution(model="broken"))
    await admitted.accept()
    await admitted.aclose()


@pytest.mark.asyncio
async def test_nim_request_specific_400_does_not_open_model_circuit() -> None:
    controller = _controller(provider_name="NIM", max_attempts=2)
    for _ in range(5):
        attempt = await _open(controller.start_execution(model="healthy"))
        await attempt.fail(_status_error(400))
        await attempt.aclose()

    admitted = await _open(controller.start_execution(model="healthy"))
    await admitted.accept()
    await admitted.aclose()


@pytest.mark.asyncio
async def test_zero_frame_timeout_retries_immediately_then_uses_two_second_backoff(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller(max_attempts=3, base_delay=2, max_delay=60)
    execution = controller.start_execution(model="primary")
    first = await _open(execution)
    first_decision = await first.fail(
        TimeoutError("no first output"), zero_frame_timeout=True
    )
    assert first_decision.retry_allowed
    await first.aclose()
    episode = controller.recovery_snapshot("primary")
    assert episode is not None
    assert episode.ready_at == recovery_clock.now

    second = await _open(execution)
    second_decision = await second.fail(
        TimeoutError("no first output"), zero_frame_timeout=True
    )
    assert second_decision.retry_allowed
    await second.aclose()
    episode = controller.recovery_snapshot("primary")
    assert episode is not None
    assert episode.ready_at == recovery_clock.now + 2


@pytest.mark.asyncio
async def test_zero_frame_timeout_still_respects_retry_after(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller(max_attempts=2, base_delay=2, max_delay=60)
    execution = controller.start_execution(model="primary")
    attempt = await _open(execution)

    class TimeoutWithRetryAfter(TimeoutError):
        def __init__(self) -> None:
            super().__init__("no first output")
            self.response = SimpleNamespace(headers={"retry-after": "5"})

    error = TimeoutWithRetryAfter()
    decision = await attempt.fail(error, zero_frame_timeout=True)
    assert decision.retry_allowed
    await attempt.aclose()
    episode = controller.recovery_snapshot("primary")
    assert episode is not None
    assert episode.ready_at == recovery_clock.now + 5


@pytest.mark.asyncio
async def test_zero_frame_fast_retry_budget_is_shared_across_fallback_models(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller(
        provider_name="NIM",
        max_attempts=3,
        base_delay=2,
        max_delay=60,
    )
    delivery = StreamDeliveryState()
    with bind_stream_delivery(delivery):
        primary = await _open(
            controller.start_execution(model="primary", fallback_available=True)
        )
        first = await primary.fail(
            TimeoutError("no first output"),
            zero_frame_timeout=True,
            fallback_zero_frame_timeout=True,
        )
        assert first.retryable
        assert not first.retry_allowed
        assert delivery.zero_frame_retry_used
        await primary.aclose()

        fallback_execution = controller.start_execution(model="fallback")
        fallback = await _open(fallback_execution)
        second = await fallback.fail(
            TimeoutError("no first output"),
            zero_frame_timeout=True,
            fallback_zero_frame_timeout=True,
        )
        assert second.retry_allowed
        await fallback.aclose()
        episode = controller.recovery_snapshot("fallback")
        assert episode is not None
        assert episode.ready_at == recovery_clock.now + 2

        recovery_clock.now += 2
        next_attempt = await _open(fallback_execution)
        third = await next_attempt.fail(
            TimeoutError("no first output"),
            zero_frame_timeout=True,
            fallback_zero_frame_timeout=True,
        )
        assert third.retry_allowed
        await next_attempt.aclose()
        episode = controller.recovery_snapshot("fallback")
        assert episode is not None
        assert episode.ready_at == recovery_clock.now + 4


@pytest.mark.asyncio
async def test_zero_frame_timeout_retries_when_no_model_fallback_exists(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller(
        provider_name="NIM",
        max_attempts=3,
        base_delay=2,
        max_delay=60,
    )
    delivery = StreamDeliveryState()
    with bind_stream_delivery(delivery):
        execution = controller.start_execution(model="only-model")
        attempt = await _open(execution)
        decision = await attempt.fail(
            TimeoutError("no first output"),
            zero_frame_timeout=True,
            fallback_zero_frame_timeout=True,
        )

    assert decision.retryable
    assert decision.retry_allowed
    assert delivery.zero_frame_retry_used
    await attempt.aclose()
    episode = controller.recovery_snapshot("only-model")
    assert episode is not None
    assert episode.ready_at == recovery_clock.now


@pytest.mark.asyncio
async def test_free_corrections_do_not_lengthen_the_first_backoff(
    recovery_clock: RecoveryClock, traces: list[TraceFields]
) -> None:
    del recovery_clock
    execution = admission_controller(base_delay=2, max_delay=60).start_execution()

    for _ in range(2):
        attempt = await open_generation_attempt(execution)
        correction = await attempt.correct(http_status_error(400), free=True)
        assert correction is ProviderCorrectionAction.RETRY
        await attempt.aclose()
    assert execution.attempts_remaining == PROVIDER_MAX_ATTEMPTS_DEFAULT

    failed = await open_generation_attempt(execution)
    assert (await failed.fail(http_status_error(503))).retry_allowed
    await failed.aclose()

    [scheduled] = trace_events(traces, "provider.retry.scheduled")
    # The third call is the first try, so it waits the first backoff step.
    assert (scheduled["attempt"], scheduled["delay_s"]) == (3, 2)


@pytest.mark.asyncio
async def test_retry_logs_count_tries_and_not_corrections(
    caplog: pytest.LogCaptureFixture,
) -> None:
    execution = admission_controller(max_attempts=2).start_execution()
    corrected = await open_generation_attempt(execution)
    _ = await corrected.correct(http_status_error(400), free=True)
    await corrected.aclose()

    for _ in range(2):
        failed = await open_generation_attempt(execution)
        _ = await failed.fail(http_status_error(503))
        await failed.aclose()

    assert "attempt 1/2 failed" in caplog.text
    assert "retry exhausted (attempts=2)" in caplog.text


@pytest.mark.asyncio
async def test_successful_run_call_is_terminal() -> None:
    execution = admission_controller().start_execution()

    assert (
        await execution.run_call(
            lambda: asyncio.sleep(0, result="ok"),
            operation_kind=ProviderOperationKind.MODEL_DISCOVERY,
        )
        == "ok"
    )
    assert execution.state is ProviderExecutionState.SUCCEEDED
    assert execution.attempts_remaining == 0
    with pytest.raises(RuntimeError, match="terminal"):
        await open_generation_attempt(execution)


@pytest.mark.asyncio
async def test_proactive_rate_limit_is_a_strict_rolling_window() -> None:
    controller = admission_controller(rate_limit=1, rate_window=0.04)

    first_execution = controller.start_execution()
    first = await first_execution.open_attempt(ProviderOperationKind.GENERATION)
    await first.accept()
    await first.aclose()

    started = time.monotonic()
    second_execution = controller.start_execution()
    second = await second_execution.open_attempt(ProviderOperationKind.GENERATION)
    elapsed = time.monotonic() - started
    await second.accept()
    await second.aclose()

    assert elapsed >= 0.03


@pytest.mark.asyncio
async def test_concurrency_bulkhead_limits_active_attempts() -> None:
    controller = admission_controller(max_concurrency=2)
    first = await controller.start_execution().open_attempt(
        ProviderOperationKind.GENERATION
    )
    second = await controller.start_execution().open_attempt(
        ProviderOperationKind.GENERATION
    )

    third_task = asyncio.create_task(
        controller.start_execution().open_attempt(ProviderOperationKind.GENERATION)
    )
    await asyncio.sleep(0)
    assert not third_task.done()

    await first.accept()
    await first.aclose()
    third = await asyncio.wait_for(third_task, timeout=1)

    await second.accept()
    await second.aclose()
    await third.accept()
    await third.aclose()


@pytest.mark.asyncio
async def test_attempt_cancellation_releases_concurrency() -> None:
    controller = admission_controller(max_concurrency=1)
    entered = asyncio.Event()

    async def never_finishes() -> None:
        entered.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(
        controller.start_execution().run_call(
            never_finishes,
            operation_kind=ProviderOperationKind.GENERATION,
        )
    )
    await entered.wait()
    await cancel_and_assert_cancelled(task)

    assert (
        await asyncio.wait_for(
            controller.start_execution().run_call(
                lambda: asyncio.sleep(0, result="ok"),
                operation_kind=ProviderOperationKind.GENERATION,
            ),
            timeout=1,
        )
        == "ok"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [http_status_error(503), ssl.SSLWantReadError("read would block")],
    ids=["http_503", "tls_want_read"],
)
async def test_run_call_uses_one_attempt_budget(error: Exception) -> None:
    controller = ProviderAdmissionController(
        provider_name="TEST", base_delay=0.0, max_delay=0.0, jitter=0.0
    )
    attempts = 0

    async def fail() -> None:
        nonlocal attempts
        attempts += 1
        raise error

    with pytest.raises(type(error)) as exc_info:
        await controller.start_execution().run_call(
            fail,
            operation_kind=ProviderOperationKind.GENERATION,
        )

    assert attempts == PROVIDER_MAX_ATTEMPTS_DEFAULT
    assert exc_info.value is error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [http_status_error(429), ssl.SSLWantReadError("read would block")],
    ids=["http_429", "tls_want_read"],
)
async def test_run_call_succeeds_without_multiplying_attempts(error: Exception) -> None:
    controller = admission_controller(max_concurrency=1)
    attempts = 0

    async def recover() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < PROVIDER_MAX_ATTEMPTS_DEFAULT:
            raise error
        return "recovered"

    assert (
        await asyncio.wait_for(
            controller.start_execution().run_call(
                recover,
                operation_kind=ProviderOperationKind.GENERATION,
            ),
            timeout=1,
        )
        == "recovered"
    )
    assert attempts == PROVIDER_MAX_ATTEMPTS_DEFAULT


@pytest.mark.asyncio
async def test_recovery_traces_keep_the_logical_request_id() -> None:
    controller = admission_controller(max_attempts=2)
    attempts = 0

    async def recover() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise http_status_error(503)
        return "recovered"

    with patch("free_claude_code.providers.admission.trace_event") as trace:
        result = await controller.start_execution(request_id="req_trace").run_call(
            recover,
            operation_kind=ProviderOperationKind.GENERATION,
        )

    assert result == "recovered"
    recovery_rows = [
        call.kwargs
        for call in trace.call_args_list
        if string_payload(keyword_arguments(call).get("event", "")).startswith(
            "provider.recovery"
        )
        or call.kwargs.get("event") == "provider.retry.scheduled"
    ]
    assert {row["event"] for row in recovery_rows} == {
        "provider.recovery.opened",
        "provider.recovery.probe",
        "provider.recovery.closed",
        "provider.retry.scheduled",
    }
    assert all(row["request_id"] == "req_trace" for row in recovery_rows)
    assert recovery_rows[-1]["outcome"] == "success"


@pytest.mark.asyncio
@pytest.mark.parametrize("slot", [1, 3])
async def test_each_physical_call_has_one_correlated_trace_pair(slot: int) -> None:
    controller = admission_controller(max_attempts=2)
    calls = 0

    async def recover() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise http_status_error(503)
        return "ok"

    execution = controller.for_key(slot).start_execution(request_id="req_attempts")
    with patch("free_claude_code.providers.admission.trace_event") as trace:
        assert (
            await execution.run_call(
                recover,
                operation_kind=ProviderOperationKind.MODEL_DISCOVERY,
            )
            == "ok"
        )

    attempt_rows = [
        call.kwargs
        for call in trace.call_args_list
        if string_payload(keyword_arguments(call).get("event", "")).startswith(
            "provider.attempt."
        )
    ]
    assert [row["event"] for row in attempt_rows] == [
        "provider.attempt.started",
        "provider.attempt.resolved",
        "provider.attempt.started",
        "provider.attempt.resolved",
    ]
    assert [row["attempt"] for row in attempt_rows] == [1, 1, 2, 2]
    assert [row.get("outcome") for row in attempt_rows] == [
        None,
        "retryable_failure",
        None,
        "accepted",
    ]
    assert {row["request_id"] for row in attempt_rows} == {"req_attempts"}
    assert {row["api_key_number"] for row in attempt_rows} == {slot}
    assert {row["operation_kind"] for row in attempt_rows} == {
        ProviderOperationKind.MODEL_DISCOVERY.value
    }
    assert len({row["execution_id"] for row in attempt_rows}) == 1


@pytest.mark.asyncio
async def test_direct_exhaustion_trace_keeps_the_logical_request_id() -> None:
    controller = admission_controller(max_attempts=1)
    error = http_status_error(503)

    async def fail() -> None:
        raise error

    with (
        patch("free_claude_code.providers.admission.trace_event") as trace,
        pytest.raises(httpx.HTTPStatusError),
    ):
        await controller.start_execution(request_id="req_terminal").run_call(
            fail,
            operation_kind=ProviderOperationKind.GENERATION,
        )

    rows = [call.kwargs for call in trace.call_args_list]
    assert {row["event"] for row in rows} == {
        "provider.attempt.started",
        "provider.attempt.resolved",
        "provider.recovery.opened",
        "provider.retry.exhausted",
    }
    assert all(row["request_id"] == "req_terminal" for row in rows)


@pytest.mark.asyncio
async def test_non_retryable_error_is_attempted_once() -> None:
    controller = admission_controller()
    attempts = 0

    async def reject() -> None:
        nonlocal attempts
        attempts += 1
        raise http_status_error(400)

    with pytest.raises(httpx.HTTPStatusError):
        await controller.start_execution().run_call(
            reject,
            operation_kind=ProviderOperationKind.GENERATION,
        )

    assert attempts == 1


@pytest.mark.asyncio
async def test_openai_413_does_not_retry_sleep_or_open_recovery() -> None:
    controller = admission_controller()
    attempts = 0
    request = httpx2.Request("POST", "https://provider.test/chat/completions")
    response = httpx2.Response(
        413,
        request=request,
        headers={"retry-after": "237", "x-should-retry": "false"},
    )
    error = openai.APIStatusError(
        "Request too large for token rate limit",
        response=response,
        body={
            "error": {
                "type": "tokens",
                "code": "rate_limit_exceeded",
                "message": "Request requires 55940 tokens but limit is 8000",
            }
        },
    )

    async def reject() -> None:
        nonlocal attempts
        attempts += 1
        raise error

    sleep = AsyncMock()
    with (
        patch("free_claude_code.providers.admission.asyncio.sleep", sleep),
        patch("free_claude_code.providers.admission.trace_event") as trace,
        pytest.raises(openai.APIStatusError),
    ):
        await controller.start_execution(request_id="req_413").run_call(
            reject,
            operation_kind=ProviderOperationKind.GENERATION,
        )

    assert attempts == 1
    sleep.assert_not_awaited()
    assert all(
        call.kwargs.get("event") != "provider.recovery.opened"
        for call in trace.call_args_list
    )


@pytest.mark.asyncio
async def test_pre_response_protocol_failure_opens_coordinated_recovery() -> None:
    controller = admission_controller()
    execution = controller.start_execution()
    attempt = await execution.open_attempt(ProviderOperationKind.GENERATION)

    decision = await attempt.fail(
        TruncatedProviderStreamError("stream ended before its first chunk")
    )
    assert decision.retryable
    assert decision.retry_allowed
    await attempt.aclose()

    probe = await execution.open_attempt(ProviderOperationKind.GENERATION)
    await probe.accept()
    await probe.aclose()


@pytest.mark.asyncio
async def test_provider_override_can_classify_retryable_semantics() -> None:
    controller = admission_controller()
    attempts = 0

    async def degraded() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise http_status_error(400)
        return "healthy"

    def classify(error: Exception) -> ExecutionFailure | None:
        del error
        return ExecutionFailure(
            kind=FailureKind.OVERLOADED,
            status_code=529,
            message="temporarily degraded",
            retryable=True,
        )

    assert (
        await controller.start_execution().run_call(
            degraded,
            operation_kind=ProviderOperationKind.GENERATION,
            provider_failure_override=classify,
        )
        == "healthy"
    )
    assert attempts == 2


@pytest.mark.asyncio
async def test_discovery_requests_share_recovery_health() -> None:
    controller = admission_controller()
    discovery = controller.start_execution(model=None)
    discovery_attempt = await discovery.open_attempt(
        ProviderOperationKind.MODEL_DISCOVERY
    )

    assert (await discovery_attempt.fail(http_status_error(503))).retry_allowed
    await discovery_attempt.aclose()

    follower = controller.start_execution(model=None)
    discovery_wait = asyncio.create_task(
        follower.open_attempt(ProviderOperationKind.MODEL_DISCOVERY)
    )
    await asyncio.sleep(0)
    assert not discovery_wait.done()

    probe = await discovery.open_attempt(ProviderOperationKind.MODEL_DISCOVERY)
    await probe.accept()
    await probe.aclose()

    follower_attempt = await asyncio.wait_for(discovery_wait, timeout=1)
    await follower_attempt.accept()
    await follower_attempt.aclose()


@pytest.mark.asyncio
async def test_fallback_skips_model_waiting_for_its_recovery_probe(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller(provider_name="NIM", base_delay=20, max_delay=20)
    leader_execution = controller.start_execution(model="primary")
    leader = await _open(leader_execution)
    assert (await leader.fail(_status_error(503))).retry_allowed
    await leader.aclose()
    episode = controller.recovery_snapshot("primary")
    assert episode is not None
    assert episode.ready_at == recovery_clock.now + 20

    fallback_execution = controller.start_execution(
        model="primary", fallback_available=True
    )
    with (
        patch("free_claude_code.providers.admission.trace_event") as trace,
        pytest.raises(ExecutionFailure, match="recovery is gated"),
    ):
        await _open(fallback_execution)

    assert fallback_execution.state is ProviderExecutionState.FAILED
    assert episode.leader is leader_execution
    assert fallback_execution not in episode.waiters
    assert any(
        call.kwargs.get("event") == "provider.recovery.fallback_skip"
        for call in trace.call_args_list
    )
    leader_execution.succeed()
    controller.close()


@pytest.mark.asyncio
async def test_one_leader_backs_off_while_followers_coalesce(
    recovery_clock: RecoveryClock,
) -> None:
    controller = admission_controller(base_delay=2.0, max_delay=60.0)
    leader_execution = controller.start_execution()
    follower_execution = controller.start_execution()
    leader = await open_generation_attempt(leader_execution)
    follower = await open_generation_attempt(follower_execution)
    error = http_status_error(429)

    assert (await leader.fail(error)).retry_allowed
    assert (await follower.fail(error)).retry_allowed
    await leader.aclose()
    await follower.aclose()

    leader_probe_task = asyncio.create_task(open_generation_attempt(leader_execution))
    follower_attempt_task = asyncio.create_task(
        open_generation_attempt(follower_execution)
    )
    await asyncio.sleep(0)
    assert not leader_probe_task.done()
    assert not follower_attempt_task.done()

    recovery_clock.now += 2
    leader_probe = await asyncio.wait_for(leader_probe_task, timeout=1)
    assert not follower_attempt_task.done()

    await leader_probe.accept()
    await leader_probe.aclose()
    resumed_follower = await asyncio.wait_for(follower_attempt_task, timeout=1)

    await resumed_follower.accept()
    await resumed_follower.aclose()


@pytest.mark.asyncio
async def test_cancelled_follower_leaves_recovery_episode() -> None:
    controller = admission_controller(max_attempts=2)
    leader_execution = controller.start_execution()
    follower_execution = controller.start_execution()
    leader = await open_generation_attempt(leader_execution)
    follower = await open_generation_attempt(follower_execution)

    assert (await leader.fail(http_status_error(503))).retry_allowed
    assert (await follower.fail(http_status_error(503))).retry_allowed
    await leader.aclose()
    await follower.aclose()

    follower_wait = asyncio.create_task(open_generation_attempt(follower_execution))
    await asyncio.sleep(0)
    assert not follower_wait.done()

    await cancel_and_assert_cancelled(follower_wait)

    async with await open_generation_attempt(leader_execution) as probe:
        error = http_status_error(429)
        assert not (await probe.fail(error)).retry_allowed
    # Exhaustion terminalizes every attached follower.
    assert follower_execution.can_attempt


@pytest.mark.asyncio
async def test_cancelled_backoff_leader_transfers_to_a_waiter(
    recovery_clock: RecoveryClock,
) -> None:
    controller = admission_controller(base_delay=2.0, max_delay=60.0)
    leader_execution = controller.start_execution()
    follower_execution = controller.start_execution()
    leader = await open_generation_attempt(leader_execution)
    follower = await open_generation_attempt(follower_execution)

    assert (await leader.fail(http_status_error(503))).retry_allowed
    assert (await follower.fail(http_status_error(503))).retry_allowed
    await leader.aclose()
    await follower.aclose()

    leader_task = asyncio.create_task(open_generation_attempt(leader_execution))
    follower_task = asyncio.create_task(open_generation_attempt(follower_execution))
    await asyncio.sleep(0)

    await cancel_and_assert_cancelled(leader_task)

    await asyncio.sleep(0)
    assert not follower_task.done()
    recovery_clock.now += 2
    probe = await asyncio.wait_for(follower_task, timeout=1)

    await probe.accept()
    await probe.aclose()


@pytest.mark.asyncio
async def test_stale_in_flight_success_cannot_close_recovery_episode() -> None:
    controller = admission_controller()
    leader_execution = controller.start_execution()
    stale_execution = controller.start_execution()
    leader = await open_generation_attempt(leader_execution)
    stale = await open_generation_attempt(stale_execution)

    assert (await leader.fail(http_status_error(503))).retry_allowed
    await leader.aclose()
    await stale.accept()
    await stale.aclose()

    waiting = asyncio.create_task(open_generation_attempt(controller.start_execution()))
    await asyncio.sleep(0)
    assert not waiting.done()

    probe = await open_generation_attempt(leader_execution)
    await probe.accept()
    await probe.aclose()
    resumed = await asyncio.wait_for(waiting, timeout=1)
    await resumed.accept()
    await resumed.aclose()


@pytest.mark.asyncio
async def test_abandoned_probe_transfers_leadership() -> None:
    controller = admission_controller()
    leader_execution = controller.start_execution()
    follower_execution = controller.start_execution()
    leader = await open_generation_attempt(leader_execution)
    follower = await open_generation_attempt(follower_execution)

    assert (await leader.fail(http_status_error(503))).retry_allowed
    assert (await follower.fail(http_status_error(503))).retry_allowed
    await leader.aclose()
    await follower.aclose()

    abandoned_probe = await open_generation_attempt(leader_execution)
    follower_probe_task = asyncio.create_task(
        open_generation_attempt(follower_execution)
    )
    await asyncio.sleep(0)
    assert not follower_probe_task.done()

    await abandoned_probe.aclose()
    follower_probe = await asyncio.wait_for(follower_probe_task, timeout=1)
    await follower_probe.accept()
    await follower_probe.aclose()


@pytest.mark.asyncio
async def test_cancelled_probe_capacity_wait_remains_abandonable(
    traces: list[TraceFields],
) -> None:
    controller = admission_controller(max_concurrency=1)
    leader_execution = controller.start_execution()
    leader = await open_generation_attempt(leader_execution)
    assert (await leader.fail(http_status_error(503))).retry_allowed
    await leader.aclose()

    blocker = await open_generation_attempt(controller.start_execution(model="other"))
    queued = asyncio.create_task(open_generation_attempt(leader_execution))
    await asyncio.sleep(0)
    assert not queued.done()
    assert len(trace_events(traces, "provider.recovery.probe")) == 1
    await cancel_and_assert_cancelled(queued)
    await blocker.aclose()

    replacement = await asyncio.wait_for(
        open_generation_attempt(controller.start_execution()), 1
    )
    await replacement.accept()
    await replacement.aclose()
    await assert_single_slot_available(controller)


@pytest.mark.asyncio
async def test_cancelled_probe_close_releases_slot_and_transfers_leadership() -> None:
    controller = admission_controller(max_concurrency=1)
    leader_execution = controller.start_execution()
    leader = await open_generation_attempt(leader_execution)
    assert (await leader.fail(http_status_error(503))).retry_allowed
    await leader.aclose()
    closing = asyncio.Event()

    class Resource:
        async def aclose(self) -> None:
            closing.set()
            await asyncio.Event().wait()

    probe = await open_generation_attempt(leader_execution)
    scope = ProviderAttemptScope(probe, provider_name="TEST", request_id=None)
    _ = scope.retain(Resource())
    follower = asyncio.create_task(
        open_generation_attempt(controller.start_execution())
    )
    close = asyncio.create_task(scope.aclose(active_error=None))
    await asyncio.wait_for(closing.wait(), 1)
    await cancel_and_assert_cancelled(close)
    await probe.aclose()
    replacement = await asyncio.wait_for(follower, 1)
    await replacement.accept()
    await replacement.aclose()
    await assert_single_slot_available(controller)


@pytest.mark.asyncio
async def test_non_retryable_probe_closes_episode_and_only_rejects_leader() -> None:
    controller = admission_controller()
    leader_execution = controller.start_execution()
    follower_execution = controller.start_execution()
    leader = await open_generation_attempt(leader_execution)
    follower = await open_generation_attempt(follower_execution)

    assert (await leader.fail(http_status_error(503))).retry_allowed
    assert (await follower.fail(http_status_error(503))).retry_allowed
    await leader.aclose()
    await follower.aclose()

    probe = await open_generation_attempt(leader_execution)
    follower_task = asyncio.create_task(open_generation_attempt(follower_execution))
    await asyncio.sleep(0)
    assert not follower_task.done()

    decision = await probe.fail(http_status_error(400))
    assert not decision.retryable
    assert not decision.retry_allowed
    await probe.aclose()
    resumed = await asyncio.wait_for(follower_task, timeout=1)
    await resumed.accept()
    await resumed.aclose()


@pytest.mark.asyncio
async def test_probe_exhaustion_fails_waiters_and_opens_after_cooldown(
    recovery_clock: RecoveryClock,
) -> None:
    controller = admission_controller(
        max_attempts=2,
        base_delay=0.02,
        max_delay=0.02,
    )
    leader_execution = controller.start_execution()
    follower_execution = controller.start_execution()
    leader = await open_generation_attempt(leader_execution)
    follower = await open_generation_attempt(follower_execution)
    error = http_status_error(429)

    assert (await leader.fail(error)).retry_allowed
    assert (await follower.fail(error)).retry_allowed
    await leader.aclose()
    await follower.aclose()

    follower_wait = asyncio.create_task(open_generation_attempt(follower_execution))
    recovery_clock.now += 0.02
    probe = await open_generation_attempt(leader_execution)
    assert not (await probe.fail(error)).retry_allowed
    await probe.aclose()

    with pytest.raises(ProviderRecoveryExhausted) as waiter_error:
        await follower_wait
    assert waiter_error.value.last_error is error

    with pytest.raises(ProviderRecoveryExhausted):
        await open_generation_attempt(controller.start_execution())

    recovery_clock.now += 0.03
    recovery = await open_generation_attempt(controller.start_execution())
    await recovery.accept()
    await recovery.aclose()


@pytest.mark.asyncio
async def test_exhausted_waiter_cannot_join_a_later_recovery_generation() -> None:
    controller = admission_controller(
        max_attempts=2,
        base_delay=0.01,
        max_delay=0.01,
    )
    leader_execution = controller.start_execution()
    delayed_waiter_execution = controller.start_execution()
    leader = await open_generation_attempt(leader_execution)
    delayed_waiter = await open_generation_attempt(delayed_waiter_execution)
    error = http_status_error(503)

    assert (await leader.fail(error)).retry_allowed
    assert (await delayed_waiter.fail(error)).retry_allowed
    await leader.aclose()
    await delayed_waiter.aclose()

    probe = await open_generation_attempt(leader_execution)
    assert not (await probe.fail(error)).retry_allowed
    await probe.aclose()

    await asyncio.sleep(0.02)
    later = await open_generation_attempt(controller.start_execution())
    await later.accept()
    await later.aclose()

    with pytest.raises(ProviderRecoveryExhausted) as exc_info:
        await open_generation_attempt(delayed_waiter_execution)
    assert exc_info.value.last_error is error


@pytest.mark.asyncio
async def test_late_in_flight_failure_keeps_exhausted_generation_outcome(
    recovery_clock: RecoveryClock,
) -> None:
    controller = admission_controller(
        max_attempts=2,
        base_delay=0.01,
        max_delay=0.01,
    )
    leader_execution = controller.start_execution()
    stale_execution = controller.start_execution()
    leader = await open_generation_attempt(leader_execution)
    stale = await open_generation_attempt(stale_execution)
    error = http_status_error(503)

    assert (await leader.fail(error)).retry_allowed
    await leader.aclose()
    recovery_clock.now += 0.01
    probe = await open_generation_attempt(leader_execution)
    assert not (await probe.fail(error)).retry_allowed
    await probe.aclose()

    stale_decision = await stale.fail(http_status_error(503))
    assert stale_decision.retryable
    assert not stale_decision.retry_allowed
    await stale.aclose()
    await asyncio.sleep(0.02)

    with pytest.raises(ProviderRecoveryExhausted) as exc_info:
        await open_generation_attempt(stale_execution)
    assert exc_info.value.last_error is error


@pytest.mark.asyncio
@pytest.mark.parametrize("hint", ["7", "60", "invalid", None])
async def test_retry_after_within_ceiling_keeps_coordinated_backoff(
    hint: str | None, recovery_clock: RecoveryClock
) -> None:
    controller = admission_controller(max_attempts=2, base_delay=1, max_delay=60)
    execution = controller.start_execution()
    attempt = await open_generation_attempt(execution)
    assert (await attempt.fail(http_status_error(429, retry_after=hint))).retry_allowed
    await attempt.aclose()

    delay = float(hint) if hint in {"7", "60"} else 1.0
    pending = asyncio.create_task(open_generation_attempt(execution))
    await asyncio.sleep(0)
    recovery_clock.now += delay - 0.5
    await asyncio.sleep(0)
    assert not pending.done()

    recovery_clock.now += 0.5
    probe = await asyncio.wait_for(pending, timeout=1)
    await probe.accept()
    await probe.aclose()


@pytest.mark.asyncio
async def test_long_http_date_stops_retry_and_reopens_at_deadline(
    recovery_clock: RecoveryClock,
) -> None:
    controller = admission_controller(max_delay=60)
    future = format_datetime(datetime.now(UTC) + timedelta(hours=1), usegmt=True)
    error = http_status_error(503, retry_after=future)

    async def fail() -> None:
        raise error

    execution = controller.start_execution(model="primary")
    with pytest.raises(ProviderRecoveryExhausted) as exc_info:
        await asyncio.wait_for(
            execution.run_call(fail, operation_kind=ProviderOperationKind.GENERATION),
            timeout=1,
        )
    assert execution.attempts_started == 1
    assert exc_info.value.last_error is error
    deadline = exc_info.value.retry_not_before
    assert deadline is not None
    assert 3598 <= deadline - recovery_clock.now <= 3600

    recovery_clock.now = deadline - 0.5
    denied = controller.start_execution(model="primary")
    with pytest.raises(ProviderRecoveryExhausted) as blocked:
        await open_generation_attempt(denied)
    assert blocked.value.retry_not_before == deadline
    assert denied.attempts_started == 0

    recovery_clock.now = deadline
    admitted = await open_generation_attempt(
        controller.start_execution(model="primary")
    )
    await admitted.accept()
    await admitted.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("leader_wait", ["backoff", "capacity", "in_flight"])
async def test_long_hint_supersedes_short_recovery_and_releases_waiters(
    leader_wait: str, recovery_clock: RecoveryClock
) -> None:
    controller = admission_controller(max_concurrency=3, base_delay=10, max_delay=60)
    leader = controller.start_execution(model="primary")
    first = await open_generation_attempt(leader)
    long_source = await open_generation_attempt(
        controller.start_execution(model="primary")
    )
    shorter_source = await open_generation_attempt(
        controller.start_execution(model="primary")
    )

    assert (await first.fail(http_status_error(503))).retry_allowed
    await first.aclose()
    holder = None
    leader_task = None
    probe = None
    if leader_wait == "capacity":
        holder = await open_generation_attempt(
            controller.start_execution(model="other")
        )
    if leader_wait != "backoff":
        recovery_clock.now += 10
    if leader_wait == "in_flight":
        probe = await open_generation_attempt(leader)
    else:
        leader_task = asyncio.create_task(open_generation_attempt(leader))

    follower = controller.start_execution(model="primary")
    follower_task = asyncio.create_task(open_generation_attempt(follower))
    await asyncio.sleep(0)
    assert not follower_task.done()
    if leader_task is not None:
        assert not leader_task.done()

    error = http_status_error(429, retry_after="3600")
    decision = await long_source.fail(error)
    assert decision.retryable and not decision.retry_allowed
    deadline = recovery_clock.now + 3600
    for task in (follower_task, leader_task):
        if task is not None:
            with pytest.raises(ProviderRecoveryExhausted) as blocked:
                await asyncio.wait_for(task, timeout=1)
            assert blocked.value.last_error is error
            assert blocked.value.retry_not_before == deadline

    shorter = await shorter_source.fail(http_status_error(503, retry_after="120"))
    assert not shorter.retry_allowed
    assert isinstance(shorter.error, ProviderRecoveryExhausted)
    assert shorter.error.last_error is error
    assert shorter.error.retry_not_before == deadline
    if probe is not None:
        await probe.accept()
        await probe.aclose()

    with pytest.raises(ProviderRecoveryExhausted) as blocked:
        await open_generation_attempt(controller.start_execution(model="primary"))
    assert blocked.value.last_error is error
    assert blocked.value.retry_not_before == deadline

    await long_source.aclose()
    await shorter_source.aclose()
    if holder is not None:
        await holder.accept()
        await holder.aclose()
    healthy = [
        await asyncio.wait_for(
            open_generation_attempt(controller.start_execution(model="other")), 1
        )
        for _ in range(3)
    ]
    for attempt in healthy:
        await attempt.accept()
        await attempt.aclose()
    controller.close()


@pytest.mark.parametrize("elapsed", [0, 30, 120, 3600])
@pytest.mark.asyncio
async def test_terminal_waiters_keep_captured_failure(
    elapsed: int, recovery_clock: RecoveryClock
) -> None:
    controller = admission_controller(base_delay=10, max_delay=60)
    queued_execution = controller.start_execution(model="primary")
    between_attempts = controller.start_execution(model="primary")
    leader = await open_generation_attempt(controller.start_execution(model="primary"))
    follower = await open_generation_attempt(between_attempts)
    shorter = await open_generation_attempt(controller.start_execution(model="primary"))
    longer = await open_generation_attempt(controller.start_execution(model="primary"))
    try:
        assert (await leader.fail(http_status_error(503))).retry_allowed
        assert (await follower.fail(http_status_error(503))).retry_allowed
        await leader.aclose()
        await follower.aclose()

        queued = asyncio.create_task(open_generation_attempt(queued_execution))
        await asyncio.sleep(0)
        assert not queued.done()

        original_error = http_status_error(429, retry_after="120")
        original_deadline = recovery_clock.now + 120
        original_decision = await shorter.fail(original_error)
        assert isinstance(original_decision.error, ProviderRecoveryExhausted)
        assert original_decision.error.retry_not_before == recovery_clock.now + 120
        later_error = http_status_error(503, retry_after="3600")
        await longer.fail(later_error)
        deadline = recovery_clock.now + 3600
        await shorter.aclose()
        await longer.aclose()
        with pytest.raises(ProviderRecoveryExhausted) as current:
            await open_generation_attempt(controller.start_execution(model="primary"))
        assert current.value.last_error is later_error
        assert current.value.retry_not_before == deadline

        recovery_clock.now += elapsed
        if elapsed == 3600:
            new_attempt = await open_generation_attempt(
                controller.start_execution(model="primary")
            )
            await new_attempt.fail(http_status_error(429, retry_after="120"))
            await new_attempt.aclose()
        else:
            with pytest.raises(ProviderRecoveryExhausted) as still_blocked:
                await open_generation_attempt(
                    controller.start_execution(model="primary")
                )
            assert still_blocked.value.last_error is later_error
            assert still_blocked.value.retry_not_before == deadline

        with pytest.raises(ProviderRecoveryExhausted) as waiting:
            await asyncio.wait_for(queued, 1)
        assert queued_execution.attempts_started == 0

        async def unexpected_call() -> None:
            pytest.fail("a terminal waiter started another upstream call")

        with pytest.raises(ProviderRecoveryExhausted) as coalesced:
            await between_attempts.run_call(
                unexpected_call, operation_kind=ProviderOperationKind.GENERATION
            )
        assert between_attempts.attempts_started == 1

        for failure in (original_decision.error, waiting.value, coalesced.value):
            assert failure.last_error is original_error
            assert failure.retry_not_before == original_deadline
            classified = failure_reporting.finalize_provider_failure(
                failure, provider_name="TEST", read_timeout_s=None, request_id=None
            )
            assert "HTTP 429" in classified.message
            if elapsed >= 120:
                assert "Retry this provider route" not in classified.message
            else:
                assert f"{120 - elapsed} seconds" in classified.message
    finally:
        controller.close()


@pytest.mark.parametrize("late_budget", [1, 2])
@pytest.mark.parametrize("long_first", [False, True])
@pytest.mark.asyncio
async def test_terminal_episode_selects_late_attempt_failure(
    recovery_clock: RecoveryClock, late_budget: int, long_first: bool
) -> None:
    controller = admission_controller(max_attempts=late_budget, max_delay=60)
    late = controller.start_execution(model="primary")
    controller.reconfigure(ProviderAdmissionLimits(1000, 1, 5, 2))
    leader = controller.start_execution(model="primary")
    first = await open_generation_attempt(leader)
    late_attempt = await open_generation_attempt(late)
    extending = await open_generation_attempt(
        controller.start_execution(model="primary")
    )
    try:
        await first.fail(http_status_error(503))
        await first.aclose()
        recovery_clock.now += 60
        probe = await open_generation_attempt(leader)
        ordinary = http_status_error(503, retry_after="2")
        cooldown = http_status_error(429, retry_after="3600")
        if long_first:
            await extending.fail(cooldown)
        else:
            await probe.fail(ordinary)
        decision = await late_attempt.fail(http_status_error(502))
        assert not decision.retry_allowed
        assert isinstance(decision.error, ProviderRecoveryExhausted)
        assert decision.error is late.last_failure
        assert decision.error.last_error is (cooldown if long_first else ordinary)
        assert decision.error.retry_not_before == (
            recovery_clock.now + 3600 if long_first else None
        )
        if long_first:
            await probe.fail(ordinary)
        else:
            await extending.fail(cooldown)
        await probe.aclose()
        await extending.aclose()
        await late_attempt.aclose()
        # Repeated failure reporting and cleanup cannot replace the terminal cause.
        repeated = await late_attempt.fail(http_status_error(400))
        assert repeated.error is decision.error
        assert decision.error.last_error is (cooldown if long_first else ordinary)
        with pytest.raises(ProviderRecoveryExhausted) as blocked:
            await open_generation_attempt(controller.start_execution(model="primary"))
        assert blocked.value.last_error is cooldown
    finally:
        controller.close()


@pytest.mark.asyncio
async def test_gate_rejection_stays_terminal_after_route_reopens(
    recovery_clock: RecoveryClock,
) -> None:
    controller = admission_controller(max_delay=60)
    source = await open_generation_attempt(controller.start_execution(model="primary"))
    try:
        error = http_status_error(429, retry_after="120")
        await source.fail(error)
        await source.aclose()
        rejected = controller.start_execution(model="primary")
        with pytest.raises(ProviderRecoveryExhausted) as first:
            await open_generation_attempt(rejected)
        assert rejected.state is ProviderExecutionState.FAILED
        assert rejected.attempts_started == 0
        assert rejected.last_failure is first.value
        recovery_clock.now += 120
        with pytest.raises(ProviderRecoveryExhausted) as repeated:
            await open_generation_attempt(rejected)
        assert repeated.value.last_error is error
        assert repeated.value.retry_not_before == first.value.retry_not_before
        assert rejected.attempts_started == 0
        fresh = await open_generation_attempt(
            controller.start_execution(model="primary")
        )
        await fresh.accept()
        await fresh.aclose()
    finally:
        controller.close()


@pytest.mark.asyncio
async def test_failed_scope_rechecks_retry_after_cleanup_and_releases_capacity_once() -> (
    None
):
    controller = admission_controller(max_concurrency=3, base_delay=2, max_delay=60)
    closing = asyncio.Event()
    release = asyncio.Event()
    close_count = 0

    class Resource:
        async def aclose(self) -> None:
            nonlocal close_count
            close_count += 1
            closing.set()
            await release.wait()

    leader, follower, extending = [
        await open_generation_attempt(controller.start_execution(model="primary"))
        for _ in range(3)
    ]
    scope = ProviderAttemptScope(follower, provider_name="TEST", request_id=None)
    _ = scope.retain(Resource())
    assert (await leader.fail(http_status_error(503))).retry_allowed
    await leader.aclose()

    async with asyncio.timeout(1), asyncio.TaskGroup() as tasks:
        pending = tasks.create_task(scope.fail(http_status_error(503)))
        await closing.wait()
        try:
            cooldown = http_status_error(429, retry_after="3600")
            await extending.fail(cooldown)
            await extending.aclose()
            controller.reconfigure(ProviderAdmissionLimits(1000, 1, 1, 3))
            queued = tasks.create_task(
                open_generation_attempt(controller.start_execution(model="other"))
            )
            await asyncio.sleep(0)
            assert not queued.done()
        finally:
            release.set()

    failure = pending.result()
    assert failure.retryable and not failure.retry_allowed
    assert isinstance(failure.error, ProviderRecoveryExhausted)
    assert failure.error.last_error is cooldown
    await scope.aclose(active_error=None)
    assert close_count == 1
    async with queued.result() as admitted:
        await admitted.accept()
        waiting = asyncio.create_task(assert_single_slot_available(controller))
        await asyncio.sleep(0)
        assert not waiting.done()
    await waiting
    controller.close()


@pytest.mark.asyncio
async def test_provider_controllers_do_not_share_recovery_state() -> None:
    first = admission_controller(provider_name="FIRST")
    second = admission_controller(provider_name="SECOND")
    first_execution = first.start_execution()
    first_attempt = await open_generation_attempt(first_execution)

    assert (await first_attempt.fail(http_status_error(503))).retry_allowed
    await first_attempt.aclose()

    independent = await asyncio.wait_for(
        open_generation_attempt(second.start_execution()),
        timeout=1,
    )
    await independent.accept()
    await independent.aclose()

    probe = await open_generation_attempt(first_execution)
    await probe.accept()
    await probe.aclose()
