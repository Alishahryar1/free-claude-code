"""Recovery owns live coordination, not an unbounded history of requests."""

import asyncio
import gc
import weakref
from contextvars import ContextVar
from typing import Never

import pytest

from free_claude_code.config.constants import PROVIDER_MAX_ATTEMPTS_DEFAULT
from free_claude_code.core.trace import TraceFields
from free_claude_code.providers.admission import (
    ProviderAdmissionController,
    ProviderOperationKind,
)
from free_claude_code.providers.admission_policy import ProviderAdmissionLimits
from free_claude_code.providers.admission_registry import ProviderAdmissionRegistry
from free_claude_code.providers.http import ProviderAttemptScope
from free_claude_code.providers.recovery_errors import ProviderRecoveryExhausted
from tests.assertions import cancel_and_assert_cancelled
from tests.providers.admission_support import (
    RecoveryClock,
    admission_controller,
    assert_single_slot_available,
    capture_timers,
    http_status_error,
    open_generation_attempt,
    trace_events,
)
from tests.wire_payload import int_payload


class Payload:
    pass


async def exhaust(
    controller: ProviderAdmissionController, model: str
) -> weakref.ReferenceType[Payload]:
    payload = Payload()

    async def request() -> Never:
        assert payload is not None
        raise TimeoutError("upstream unavailable")

    with pytest.raises(TimeoutError):
        await controller.start_execution(model=model).run_call(
            request, operation_kind=ProviderOperationKind.GENERATION
        )
    return weakref.ref(payload)


@pytest.mark.asyncio
async def test_expired_requests_are_collected_without_more_traffic() -> None:
    controller = admission_controller(max_attempts=1, base_delay=0.03, max_delay=0.03)
    refs = [await exhaust(controller, str(i)) for i in range(8)]
    _ = gc.collect()
    assert any(ref() is not None for ref in refs)
    await asyncio.sleep(0.06)
    _ = gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.asyncio
async def test_idle_abandonment_preserves_backoff_then_expires(
    recovery_clock: RecoveryClock,
) -> None:
    controller = admission_controller(base_delay=2, max_delay=2)
    execution = controller.start_execution(model="a")
    async with await open_generation_attempt(execution) as attempt:
        await attempt.fail(http_status_error(503))
    execution.abandon()
    pending = asyncio.create_task(
        open_generation_attempt(controller.start_execution(model="a"))
    )
    recovery_clock.now += 1
    await asyncio.sleep(0)
    assert not pending.done()
    recovery_clock.now += 1
    async with await asyncio.wait_for(pending, 1) as probe:
        await probe.accept()


@pytest.mark.asyncio
async def test_cancel_between_resolved_attempts_releases_leader(
    traces: list[TraceFields],
) -> None:
    controller = admission_controller(max_concurrency=1)
    entered = asyncio.Event()

    class ClosingResource:
        async def aclose(self) -> None:
            entered.set()
            await asyncio.Event().wait()

    async def request() -> None:
        execution = controller.start_execution(model="a")
        scope = ProviderAttemptScope(
            await open_generation_attempt(execution),
            provider_name="TEST",
            request_id=None,
        )
        _ = scope.retain(ClosingResource())
        try:
            await scope.attempt.fail(http_status_error(503))
        finally:
            try:
                await scope.aclose(active_error=None)
            finally:
                execution.abandon()

    task = asyncio.create_task(request())
    await asyncio.wait_for(entered.wait(), 1)
    await cancel_and_assert_cancelled(task)
    next_attempt = await asyncio.wait_for(
        open_generation_attempt(controller.start_execution(model="a")), 1
    )
    await next_attempt.accept()
    await next_attempt.aclose()
    assert trace_events(traces, "provider.attempt.started")[-1]["probe"] is False
    await assert_single_slot_available(controller)


@pytest.mark.asyncio
async def test_terminal_waiter_detaches_before_opening_next_attempt() -> None:
    controller = admission_controller()
    leader = controller.start_execution(model="a")
    follower = controller.start_execution(model="a")
    first = await open_generation_attempt(leader)
    second = await open_generation_attempt(follower)
    await first.fail(http_status_error(503))
    await first.aclose()
    error = http_status_error(503)
    await second.fail(error)
    await second.aclose()
    # Only the follower's recovery state should retain this particular error.
    released = weakref.ref(error)
    del error, second
    assert released() is not None
    follower.abandon()
    del follower
    _ = gc.collect()
    assert released() is None
    leader.abandon()
    async with await open_generation_attempt(
        controller.start_execution(model="a")
    ) as fresh:
        await fresh.accept()


@pytest.mark.asyncio
async def test_timer_does_not_capture_request_context() -> None:
    controller = admission_controller(max_attempts=1, base_delay=60, max_delay=60)
    context = ContextVar("request_payload")
    payload = Payload()
    ref = weakref.ref(payload)
    token = context.set(payload)
    with capture_timers() as timers:
        await exhaust(controller, "a")
    context.reset(token)
    del payload
    # Retain a cancelled handle: asyncio may leave it in its timer heap.
    handle = timers.pop().handle
    controller.close()
    _ = gc.collect()
    assert handle.cancelled()
    assert ref() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("custom", [False, True])
async def test_registry_retirement_releases_scheduled_controller(custom: bool) -> None:
    registry = ProviderAdmissionRegistry(ProviderAdmissionLimits(1000, 60, 5, 1))
    controller = registry.get("custom_test" if custom else "groq")
    with capture_timers() as timers:
        await exhaust(controller, "a")
    handle = timers.pop().handle
    ref = weakref.ref(controller)
    if custom:
        registry.retain_custom(())
    else:
        registry.close()
    del controller
    _ = gc.collect()
    assert handle.cancelled()
    assert ref() is None


@pytest.mark.asyncio
async def test_expiry_allows_concurrent_fresh_attempts() -> None:
    controller = admission_controller(max_attempts=1, base_delay=0.03, max_delay=0.03)
    await exhaust(controller, "a")
    await asyncio.sleep(0.06)
    first, second = await asyncio.wait_for(
        asyncio.gather(
            open_generation_attempt(controller.start_execution(model="a")),
            open_generation_attempt(controller.start_execution(model="a")),
        ),
        1,
    )
    await first.accept()
    await second.accept()
    await first.aclose()
    await second.aclose()


@pytest.mark.asyncio
async def test_live_members_and_reserved_probes_survive_deadlines(
    recovery_clock: RecoveryClock,
    traces: list[TraceFields],
) -> None:
    controller = admission_controller(base_delay=1, max_delay=1)
    leader = controller.start_execution(model="a")
    follower = controller.start_execution(model="a")
    attempts = [
        await open_generation_attempt(execution) for execution in (leader, follower)
    ]
    for attempt in attempts:
        await attempt.fail(http_status_error(503))
        await attempt.aclose()
    (opened,) = trace_events(traces, "provider.recovery.opened")
    recovery_clock.now += 10

    # Reserve the follower's probe while another model occupies capacity.
    controller.reconfigure(
        ProviderAdmissionLimits(1000, 60, 1, PROVIDER_MAX_ATTEMPTS_DEFAULT)
    )
    blocker = await open_generation_attempt(controller.start_execution(model="b"))
    leader.abandon()
    queued = asyncio.create_task(open_generation_attempt(follower))
    await asyncio.sleep(0)
    (reserved,) = trace_events(traces, "provider.recovery.probe")
    assert reserved["generation"] == opened["generation"]
    recovery_clock.now += 10
    assert not queued.done()
    await blocker.aclose()
    probe = await asyncio.wait_for(queued, 1)
    assert (
        trace_events(traces, "provider.attempt.started")[-1]["recovery_generation"]
        == opened["generation"]
    )
    follower.abandon()
    pending = asyncio.create_task(
        open_generation_attempt(controller.start_execution(model="b"))
    )
    await asyncio.sleep(0)
    assert not pending.done()
    await probe.aclose()
    await probe.aclose()
    async with await asyncio.wait_for(pending, 1) as other:
        await other.accept()
    async with await open_generation_attempt(
        controller.start_execution(model="a")
    ) as fresh:
        assert trace_events(traces, "provider.attempt.started")[-1]["probe"] is False
        await fresh.accept()


@pytest.mark.asyncio
@pytest.mark.parametrize("probe", [False, True])
async def test_terminal_execution_cannot_open_queued_attempt(
    probe: bool, traces: list[TraceFields]
) -> None:
    controller = admission_controller(max_concurrency=1)
    execution = controller.start_execution(model="a")
    if probe:
        attempt = await open_generation_attempt(execution)
        await attempt.fail(http_status_error(503))
        await attempt.aclose()
    blocker = await open_generation_attempt(controller.start_execution(model="b"))
    queued = asyncio.create_task(open_generation_attempt(execution))
    await asyncio.sleep(0)
    execution.abandon()
    with pytest.raises(RuntimeError, match="terminal"):
        await asyncio.wait_for(queued, 1)
    await blocker.aclose()
    assert execution.attempts_started == int(probe)
    async with await open_generation_attempt(
        controller.start_execution(model="a")
    ) as fresh:
        assert trace_events(traces, "provider.attempt.started")[-1]["probe"] is False
        await fresh.accept()


@pytest.mark.asyncio
async def test_exhausted_waiters_keep_their_failure_after_expiry(
    recovery_clock: RecoveryClock,
) -> None:
    controller = admission_controller(max_attempts=2, base_delay=1, max_delay=1)
    leader = controller.start_execution(model="a")
    followers = [controller.start_execution(model="a") for _ in range(3)]
    attempts = [
        await open_generation_attempt(execution) for execution in [leader, *followers]
    ]
    for attempt in attempts:
        await attempt.fail(http_status_error(503))
        await attempt.aclose()
    waiting = [
        asyncio.create_task(open_generation_attempt(execution))
        for execution in followers
    ]
    await asyncio.sleep(0)
    recovery_clock.now += 1
    probe = await open_generation_attempt(leader)
    error = http_status_error(429)
    await probe.fail(error)
    await probe.aclose()
    recovery_clock.now += 1
    async with await open_generation_attempt(
        controller.start_execution(model="a")
    ) as fresh:
        await fresh.accept()
    outcomes = await asyncio.wait_for(
        asyncio.gather(*waiting, return_exceptions=True), 1
    )
    for outcome, execution in zip(outcomes, followers, strict=True):
        assert isinstance(outcome, ProviderRecoveryExhausted)
        assert outcome.last_error is error
        assert isinstance(execution.last_failure, ProviderRecoveryExhausted)
        assert execution.last_failure.last_error is error
        assert execution.attempts_started == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("expired", [False, True])
async def test_late_normal_failure_obeys_current_cooldown(
    recovery_clock: RecoveryClock, expired: bool, traces: list[TraceFields]
) -> None:
    controller = admission_controller(max_attempts=2, base_delay=1, max_delay=1)
    leader = controller.start_execution(model="a")
    late = controller.start_execution(model="a")
    first, normal = (
        await open_generation_attempt(leader),
        await open_generation_attempt(late),
    )
    await first.fail(http_status_error(503))
    await first.aclose()
    recovery_clock.now += 1
    probe = await open_generation_attempt(leader)
    old_error = http_status_error(429)
    await probe.fail(old_error)
    await probe.aclose()
    if expired:
        # No timer callback. Failure lookup must prune due state.
        recovery_clock.now += 1
    new_error = http_status_error(503)
    decision = await normal.fail(new_error)
    await normal.aclose()
    assert decision.retry_allowed is expired
    if expired:
        assert late.last_failure is new_error
    else:
        assert isinstance(late.last_failure, ProviderRecoveryExhausted)
        assert late.last_failure.last_error is old_error
        assert decision.error is late.last_failure
    openings = trace_events(traces, "provider.recovery.opened")
    assert len(openings) == (2 if expired else 1)
    if expired:
        assert int_payload(openings[-1]["generation"]) > int_payload(
            openings[0]["generation"]
        )
    late.abandon()
    controller.close()


@pytest.mark.asyncio
async def test_one_timer_tracks_multiple_deadlines_and_current_state(
    recovery_clock: RecoveryClock,
) -> None:
    controller = admission_controller(max_attempts=1, base_delay=1, max_delay=1)
    with capture_timers() as timers:
        first_a = await exhaust(controller, "a")
        recovery_clock.now += 0.5
        b = await exhaust(controller, "b")
        (first_timer,) = timers
        assert not first_timer.handle.cancelled()
        recovery_clock.now += 0.5
        first_timer.fire()
        _ = gc.collect()
        assert first_a() is None and b() is not None
        assert first_timer.handle.cancelled()
        second_timer = timers[-1].handle
        assert not second_timer.cancelled()

        # A stale callback must recheck the replacement generation's deadline.
        new_a = await exhaust(controller, "a")
        first_timer.fire()
        _ = gc.collect()
        assert b() is not None and new_a() is not None
        assert second_timer.cancelled()
        recovery_clock.now += 0.5
        timers[-1].fire()
        _ = gc.collect()
        assert b() is None and new_a() is not None
        recovery_clock.now += 0.5
        timers[-1].fire()
        _ = gc.collect()
        assert new_a() is None
        controller.close()
        controller.close()
        first_timer.fire()
        assert all(timer.handle.cancelled() for timer in timers)


@pytest.mark.asyncio
async def test_zero_delay_expiry_preserves_occupied_capacity_and_rate_history(
    recovery_clock: RecoveryClock, traces: list[TraceFields]
) -> None:
    controller = admission_controller(
        max_attempts=1, max_concurrency=1, rate_limit=2, rate_window=60
    )
    attempt = await open_generation_attempt(controller.start_execution(model="a"))
    with capture_timers() as timers:
        await attempt.fail(http_status_error(503))
    assert timers == []
    queued = asyncio.create_task(
        open_generation_attempt(controller.start_execution(model="a"))
    )
    await asyncio.sleep(0)
    assert not queued.done()
    await attempt.aclose()
    fresh = await asyncio.wait_for(queued, 1)
    await fresh.accept()
    await fresh.aclose()
    assert trace_events(traces, "provider.attempt.started")[-1]["probe"] is False
    third = asyncio.create_task(
        open_generation_attempt(controller.start_execution(model="a"))
    )
    await asyncio.sleep(0)
    assert not third.done()
    recovery_clock.now += 60
    async with await asyncio.wait_for(third, 1) as resumed:
        await resumed.accept()


@pytest.mark.asyncio
async def test_old_backoff_cancellation_cannot_detach_replacement_leader(
    recovery_clock: RecoveryClock,
    traces: list[TraceFields],
) -> None:
    controller = admission_controller(base_delay=1, max_delay=1)
    leader = controller.start_execution(model="a")
    follower = controller.start_execution(model="a")
    attempts = [
        await open_generation_attempt(execution) for execution in (leader, follower)
    ]
    for attempt in attempts:
        await attempt.fail(http_status_error(503))
        await attempt.aclose()
    sleeping = asyncio.create_task(open_generation_attempt(leader))
    await asyncio.sleep(0)
    leader.abandon()
    recovery_clock.now += 1
    replacement = await open_generation_attempt(follower)
    await cancel_and_assert_cancelled(sleeping)
    waiting = asyncio.create_task(
        open_generation_attempt(controller.start_execution(model="a"))
    )
    await asyncio.sleep(0)
    assert not waiting.done()
    await replacement.accept()
    await replacement.aclose()
    async with await asyncio.wait_for(waiting, 1) as fresh:
        assert trace_events(traces, "provider.attempt.started")[-1]["probe"] is False
        await fresh.accept()
