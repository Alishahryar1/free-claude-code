"""What one retryable failure does to its model's recovery episode."""

import asyncio
from collections.abc import Mapping
from unittest.mock import patch

import pytest
from httpx import HTTPStatusError

from free_claude_code.providers import admission
from free_claude_code.providers.admission import (
    ProviderAdmissionController,
    ProviderAttempt,
    ProviderExecution,
    ProviderExecutionState,
    ProviderFailureDecision,
    ProviderOperationKind,
)
from free_claude_code.providers.admission_policy import ProviderAdmissionLimits
from free_claude_code.providers.recovery_errors import ProviderRecoveryExhausted
from tests.mock_calls import keyword_arguments
from tests.providers.admission_support import RecoveryClock, http_status_error

_RECOVERY_EVENTS = {
    "provider.recovery.opened",
    "provider.recovery.cooldown",
    "provider.retry.scheduled",
    "provider.retry.coalesced",
    "provider.retry.exhausted",
}


def _controller(*, max_attempts: int = 3) -> ProviderAdmissionController:
    return ProviderAdmissionController(
        provider_name="TEST",
        max_attempts=max_attempts,
        base_delay=2.0,
        max_delay=60.0,
        jitter=0.0,
    )


async def _attempt(execution: ProviderExecution) -> ProviderAttempt:
    return await execution.open_attempt(ProviderOperationKind.GENERATION)


async def _fail(
    attempt: ProviderAttempt, error: HTTPStatusError
) -> tuple[ProviderFailureDecision, list[Mapping[str, object]]]:
    """Fail one attempt and return its decision and the recovery traces it made."""
    with patch.object(admission, "trace_event") as trace:
        decision = await attempt.fail(error)
    await attempt.aclose()
    rows = [
        row
        for row in map(keyword_arguments, trace.call_args_list)
        if row["event"] in _RECOVERY_EVENTS
    ]
    return decision, rows


async def _recover_at(
    execution: ProviderExecution,
    clock: RecoveryClock,
    ready_at: float,
    generation: object,
) -> None:
    clock.now = ready_at - 0.5
    with patch.object(admission, "trace_event") as trace:
        pending = asyncio.create_task(_attempt(execution))
        await asyncio.sleep(0)
        assert not pending.done()
        clock.now = ready_at
        async with await asyncio.wait_for(pending, 1) as probe:
            await probe.accept()
    (started,) = (
        row
        for row in map(keyword_arguments, trace.call_args_list)
        if row["event"] == "provider.attempt.started"
    )
    assert started["probe"] is True
    assert started["recovery_generation"] == generation
    execution.succeed()


async def _assert_exhausted_until(
    controller: ProviderAdmissionController,
    clock: RecoveryClock,
    deadline: float,
    error: HTTPStatusError,
) -> None:
    clock.now = deadline - 0.5
    with pytest.raises(ProviderRecoveryExhausted) as blocked:
        await _attempt(controller.start_execution(model="m"))
    assert blocked.value.last_error is error
    assert blocked.value.retry_not_before is None
    clock.now = deadline
    async with await _attempt(controller.start_execution(model="m")) as fresh:
        await fresh.accept()


@pytest.mark.asyncio
async def test_first_failure_opens_an_episode_led_by_the_failing_execution(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller()
    execution = controller.start_execution(model="m")
    error = http_status_error(503)

    decision, rows = await _fail(await _attempt(execution), error)

    assert decision.retry_allowed
    assert [row["event"] for row in rows] == [
        "provider.recovery.opened",
        "provider.retry.scheduled",
    ]
    assert rows[1]["delay_s"] == 2.0
    assert execution.last_failure is error
    await _recover_at(execution, recovery_clock, 102.0, rows[0]["generation"])


@pytest.mark.asyncio
async def test_failed_probe_schedules_the_next_probe_with_more_backoff(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller()
    execution = controller.start_execution(model="m")
    _, opened = await _fail(await _attempt(execution), http_status_error(503))
    recovery_clock.now = 102.0
    probe = await _attempt(execution)
    error = http_status_error(429)

    decision, rows = await _fail(probe, error)

    assert decision.retry_allowed
    assert [row["event"] for row in rows] == ["provider.retry.scheduled"]
    assert rows[0]["delay_s"] == 4.0
    assert execution.last_failure is error
    await _recover_at(execution, recovery_clock, 106.0, opened[0]["generation"])


@pytest.mark.asyncio
async def test_failure_outside_the_probe_waits_for_the_leader(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller()
    leader = controller.start_execution(model="m")
    follower = controller.start_execution(model="m")
    first = await _attempt(leader)
    second = await _attempt(follower)
    _, opened = await _fail(first, http_status_error(503))

    decision, rows = await _fail(second, http_status_error(502))

    assert decision.retry_allowed
    assert [row["event"] for row in rows] == ["provider.retry.coalesced"]
    pending = asyncio.create_task(_attempt(follower))
    await asyncio.sleep(0)
    assert not pending.done()
    await _recover_at(leader, recovery_clock, 102.0, opened[0]["generation"])
    async with await asyncio.wait_for(pending, 1) as resumed:
        await resumed.accept()


@pytest.mark.asyncio
async def test_last_attempt_without_an_episode_opens_an_exhausted_one(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller(max_attempts=1)
    execution = controller.start_execution(model="m", request_id="req")
    error = http_status_error(503)

    decision, rows = await _fail(await _attempt(execution), error)

    assert not decision.retry_allowed
    assert decision.error is error
    assert [row["event"] for row in rows] == [
        "provider.recovery.opened",
        "provider.retry.exhausted",
    ]
    assert rows[0]["request_id"] == "req"
    assert rows[1]["episode_exhausted"] is True
    await _assert_exhausted_until(controller, recovery_clock, 102.0, error)
    assert execution.state is ProviderExecutionState.FAILED


@pytest.mark.asyncio
async def test_last_probe_exhausts_the_episode_and_fails_its_waiters(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller(max_attempts=2)
    leader = controller.start_execution(model="m")
    follower = controller.start_execution(model="m")
    first = await _attempt(leader)
    second = await _attempt(follower)
    await _fail(first, http_status_error(503))
    await _fail(second, http_status_error(503))
    recovery_clock.now = 102.0
    probe = await _attempt(leader)
    error = http_status_error(429)

    decision, rows = await _fail(probe, error)

    assert not decision.retry_allowed
    assert [row["event"] for row in rows] == ["provider.retry.exhausted"]
    assert rows[0]["episode_exhausted"] is True
    await _assert_exhausted_until(controller, recovery_clock, 106.0, error)
    assert isinstance(follower.last_failure, ProviderRecoveryExhausted)
    assert follower.last_failure.last_error is error
    assert follower.last_failure.retry_not_before is None


@pytest.mark.asyncio
async def test_last_attempt_outside_the_probe_leaves_the_episode_alone(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller(max_attempts=1)
    other = controller.start_execution(model="m")
    # Only the new execution receives a second attempt.
    controller.reconfigure(ProviderAdmissionLimits(40, 60, 5, 2))
    leader = controller.start_execution(model="m")
    first = await _attempt(leader)
    second = await _attempt(other)
    leader_error = http_status_error(503)
    _, opened = await _fail(first, leader_error)
    error = http_status_error(502)

    decision, rows = await _fail(second, error)

    assert not decision.retry_allowed
    assert decision.error is error
    assert [row["event"] for row in rows] == ["provider.retry.exhausted"]
    assert rows[0]["episode_exhausted"] is False
    assert leader.last_failure is leader_error
    retry = next(row for row in opened if row["event"] == "provider.retry.scheduled")
    delay = retry["delay_s"]
    assert isinstance(delay, int | float)
    await _recover_at(
        leader,
        recovery_clock,
        recovery_clock.now + float(delay) + 0.01,
        opened[0]["generation"],
    )


@pytest.mark.asyncio
async def test_failure_after_the_episode_closed_takes_the_episode_failure(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller(max_attempts=2)
    leader = controller.start_execution(model="m")
    stale = controller.start_execution(model="m")
    first = await _attempt(leader)
    late = await _attempt(stale)
    error = http_status_error(503)
    await _fail(first, error)
    recovery_clock.now = 102.0
    await _fail(await _attempt(leader), error)

    decision, rows = await _fail(late, http_status_error(502, retry_after="1"))

    assert not decision.retry_allowed
    assert rows == []
    assert isinstance(decision.error, ProviderRecoveryExhausted)
    assert decision.error.last_error is error


@pytest.mark.asyncio
async def test_long_retry_after_starts_a_reported_cooldown(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller()
    execution = controller.start_execution(model="m", request_id="req")
    error = http_status_error(429, retry_after="3600")

    decision, rows = await _fail(await _attempt(execution), error)

    assert not decision.retry_allowed
    assert [row["event"] for row in rows] == [
        "provider.recovery.opened",
        "provider.recovery.cooldown",
    ]
    assert rows[0]["request_id"] == "req"
    assert rows[1]["delay_s"] == 3600.0
    assert isinstance(decision.error, ProviderRecoveryExhausted)
    assert decision.error.last_error is error
    assert decision.error.retry_not_before == 3700.0


@pytest.mark.asyncio
async def test_retry_after_at_the_ceiling_still_backs_off(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller()
    execution = controller.start_execution(model="m")

    decision, rows = await _fail(
        await _attempt(execution), http_status_error(429, retry_after="60")
    )

    assert decision.retry_allowed
    assert rows[-1]["event"] == "provider.retry.scheduled"
    assert rows[-1]["delay_s"] == 60.0


@pytest.mark.asyncio
@pytest.mark.parametrize("leader_in_flight", [False, True])
async def test_cooldown_over_an_open_episode_fails_only_an_idle_leader(
    recovery_clock: RecoveryClock, leader_in_flight: bool
) -> None:
    controller = _controller()
    leader = controller.start_execution(model="m")
    other = controller.start_execution(model="m")
    first = await _attempt(leader)
    source = await _attempt(other)
    _, opened = await _fail(first, http_status_error(503))
    probe = None
    if leader_in_flight:
        recovery_clock.now = 102.0
        probe = await _attempt(leader)
    error = http_status_error(429, retry_after="600")

    decision, rows = await _fail(source, error)

    assert [row["event"] for row in rows] == ["provider.recovery.cooldown"]
    assert rows[0]["generation"] == opened[0]["generation"]
    assert isinstance(decision.error, ProviderRecoveryExhausted)
    assert decision.error.retry_not_before == recovery_clock.now + 600
    if probe is not None:
        assert leader.state is ProviderExecutionState.ACTIVE
        await probe.accept()
        await probe.aclose()
    else:
        assert isinstance(leader.last_failure, ProviderRecoveryExhausted)
        assert leader.last_failure.last_error is error


@pytest.mark.asyncio
async def test_longer_cooldown_extends_an_earlier_one(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller()
    first = await _attempt(controller.start_execution(model="m"))
    second = await _attempt(controller.start_execution(model="m"))
    await _fail(first, http_status_error(429, retry_after="120"))
    error = http_status_error(429, retry_after="600")

    decision, rows = await _fail(second, error)

    assert [row["event"] for row in rows] == ["provider.recovery.cooldown"]
    assert isinstance(decision.error, ProviderRecoveryExhausted)
    assert decision.error.last_error is error
    assert decision.error.retry_not_before == 700.0


@pytest.mark.asyncio
async def test_shorter_cooldown_takes_the_covering_one(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller()
    first = await _attempt(controller.start_execution(model="m"))
    second = await _attempt(controller.start_execution(model="m"))
    error = http_status_error(429, retry_after="600")
    await _fail(first, error)

    decision, rows = await _fail(second, http_status_error(429, retry_after="120"))

    assert rows == []
    assert isinstance(decision.error, ProviderRecoveryExhausted)
    assert decision.error.last_error is error
    assert decision.error.retry_not_before == 700.0


@pytest.mark.asyncio
async def test_retry_after_extends_past_the_capped_backoff(
    recovery_clock: RecoveryClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller = ProviderAdmissionController(
        provider_name="TEST",
        max_attempts=1,
        base_delay=60.0,
        max_delay=60.0,
        jitter=10.0,
    )

    def replace_uniform(low: float, high: float) -> float:
        del low
        return high

    monkeypatch.setattr(admission.random, "uniform", replace_uniform)
    first = await _attempt(controller.start_execution(model="m"))
    second = await _attempt(controller.start_execution(model="m"))
    exhausted_error = http_status_error(503)
    await _fail(first, exhausted_error)
    episode = controller.recovery_snapshot("m")
    assert episode is not None
    assert episode.terminal_until == 160.0

    cooldown_error = http_status_error(429, retry_after="65")
    decision, rows = await _fail(second, cooldown_error)

    assert [row["event"] for row in rows] == ["provider.recovery.cooldown"]
    assert rows[0]["delay_s"] == 65.0
    episode = controller.recovery_snapshot("m")
    assert episode is not None
    assert episode.terminal_until == 165.0
    assert episode.reports_cooldown
    assert episode.last_error is cooldown_error
    assert isinstance(decision.error, ProviderRecoveryExhausted)
    assert decision.error.retry_not_before == 165.0


@pytest.mark.asyncio
async def test_cooldown_inside_an_exhausted_window_reports_that_window(
    recovery_clock: RecoveryClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller = ProviderAdmissionController(
        provider_name="TEST",
        max_attempts=1,
        base_delay=60.0,
        max_delay=60.0,
        jitter=10.0,
    )

    def replace_uniform(low: object, high: float) -> float:
        return high

    monkeypatch.setattr(admission.random, "uniform", replace_uniform)
    first = await _attempt(controller.start_execution(model="m"))
    second = await _attempt(controller.start_execution(model="m"))
    exhausted_error = http_status_error(503)
    await _fail(first, exhausted_error)
    with pytest.raises(ProviderRecoveryExhausted) as blocked:
        await _attempt(controller.start_execution(model="m"))
    assert blocked.value.last_error is exhausted_error
    assert blocked.value.retry_not_before is None

    cooldown_error = http_status_error(429, retry_after="65")
    decision, rows = await _fail(second, cooldown_error)

    assert [row["event"] for row in rows] == ["provider.recovery.cooldown"]
    assert rows[0]["delay_s"] == 65.0
    assert isinstance(decision.error, ProviderRecoveryExhausted)
    assert decision.error.last_error is cooldown_error
    assert decision.error.retry_not_before == 165.0


@pytest.mark.asyncio
async def test_transitions_finish_without_yielding(
    recovery_clock: RecoveryClock,
) -> None:
    controller = _controller()
    execution = controller.start_execution(model="m")
    attempt = await _attempt(execution)
    task = asyncio.ensure_future(attempt.fail(http_status_error(503)))
    await asyncio.sleep(0)
    assert task.done()
    await attempt.aclose()
