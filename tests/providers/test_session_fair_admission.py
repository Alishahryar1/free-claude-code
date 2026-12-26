import asyncio
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import pytest
from loguru import logger

from free_claude_code.config.settings import Settings
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.providers.admission import (
    ProviderAdmissionController,
    ProviderAttempt,
    ProviderExecution,
    ProviderOperationKind,
)
from free_claude_code.providers.admission_capacity import (
    ProviderCapacityLimiter,
    hash_session_id,
)
from free_claude_code.providers.admission_policy import ProviderAdmissionLimits

if TYPE_CHECKING:
    from loguru import Message


def _private_attribute(value: object, name: str) -> object:
    return getattr(value, name)


def _controller(*, max_concurrency: int = 1) -> ProviderAdmissionController:
    return ProviderAdmissionController(
        provider_name="nvidia_nim",
        rate_limit=1000,
        rate_window=60,
        max_concurrency=max_concurrency,
        session_fair_queue_enabled=True,
    )


async def _open(
    controller: ProviderAdmissionController,
    request_id: str,
    session_id: str,
) -> tuple[ProviderExecution, ProviderAttempt]:
    execution = controller.start_execution(
        request_id=request_id, model="test-model", session_id=session_id
    )
    attempt = await execution.open_attempt(ProviderOperationKind.MODEL_DISCOVERY)
    return execution, attempt


async def _wait_queued(
    controller: ProviderAdmissionController,
    session_id: str,
    count: int,
) -> None:
    session_hash = hash_session_id(session_id)
    capacity = cast(
        ProviderCapacityLimiter, _private_attribute(controller, "_capacity")
    )
    session_queues = cast(
        dict[str, list[object]],
        _private_attribute(capacity, "_session_queues"),
    )
    assert session_hash is not None
    for _ in range(100):
        queued = session_queues.get(session_hash, ())
        if len(queued) >= count:
            return
        await asyncio.sleep(0)
    raise AssertionError(f"session {session_id!r} did not queue {count} requests")


def test_fair_scheduler_setting_defaults_off() -> None:
    limits = ProviderAdmissionLimits.from_settings(Settings())
    assert limits.nim_session_fair_scheduler is False


def test_fair_scheduler_flag_only_enables_nim_capacity() -> None:
    settings = Settings.model_validate({"NIM_SESSION_FAIR_SCHEDULER": True})
    limits = ProviderAdmissionLimits.from_settings(settings)
    nim_capacity = ProviderCapacityLimiter(limits, provider_name="nvidia_nim")
    openai_capacity = ProviderCapacityLimiter(limits, provider_name="openai")
    assert cast(bool, _private_attribute(nim_capacity, "_fair_queue_enabled"))
    assert not cast(bool, _private_attribute(openai_capacity, "_fair_queue_enabled"))


def test_expired_ticket_metrics_are_removed_but_live_session_metrics_remain() -> None:
    capacity = ProviderCapacityLimiter(
        ProviderAdmissionLimits(
            rate_limit=100,
            rate_window=60,
            max_concurrency=1,
            max_attempts=1,
            nim_session_fair_scheduler=True,
        ),
        provider_name="nvidia_nim",
    )
    now = 1000.0
    ticket_orders = cast(
        dict[tuple[str, str], tuple[int, float]],
        _private_attribute(capacity, "_ticket_orders"),
    )
    wait_samples = cast(
        dict[str, deque[float]],
        _private_attribute(capacity, "_session_wait_samples"),
    )
    starvation_events = cast(
        dict[str, int],
        _private_attribute(capacity, "_starvation_events"),
    )
    purge = cast(
        Callable[[float], None], _private_attribute(capacity, "_purge_old_tickets")
    )
    ticket_orders[("expired", "old-ticket")] = (
        1,
        now - 3601,
    )
    wait_samples["expired"] = deque([0.5])
    starvation_events["expired"] = 2
    ticket_orders[("active", "new-ticket")] = (2, now - 1)
    wait_samples["active"] = deque([0.25])
    starvation_events["active"] = 1

    purge(now)

    assert ("expired", "old-ticket") not in ticket_orders
    assert "expired" not in wait_samples
    assert "expired" not in starvation_events
    assert "active" in wait_samples
    assert "active" in starvation_events


@pytest.mark.asyncio
async def test_round_robin_serves_other_session_before_second_queued_request() -> None:
    controller = _controller()
    _, active = await _open(controller, "active", "session-a")
    a2_task = asyncio.create_task(_open(controller, "a2", "session-a"))
    a3_task = asyncio.create_task(_open(controller, "a3", "session-a"))
    b1_task = asyncio.create_task(_open(controller, "b1", "session-b"))
    await _wait_queued(controller, "session-a", 2)
    await _wait_queued(controller, "session-b", 1)

    await active.aclose()
    a2_execution, a2 = await asyncio.wait_for(a2_task, 1)
    await a2.aclose()
    b1_execution, b1 = await asyncio.wait_for(b1_task, 1)
    await b1.aclose()
    a3_execution, a3 = await asyncio.wait_for(a3_task, 1)
    await a3.aclose()

    for execution in (a2_execution, b1_execution, a3_execution):
        execution.succeed()
    controller.close()


@pytest.mark.asyncio
async def test_queue_metrics_use_hashed_session_id_and_include_wait_summary() -> None:
    controller = _controller()
    _, active = await _open(controller, "active", "session-blocker")
    metrics: list[tuple[str, int, int, int, float, float, float]] = []

    def sink(message: Message) -> None:
        extra = message.record["extra"]
        event = extra.get("event")
        if not isinstance(event, str) or event != "provider.session_queue.metrics":
            return
        session_hash = extra.get("session_id_hash")
        sample_count = extra.get("sample_count")
        queue_depth = extra.get("queue_depth")
        starvation_events = extra.get("starvation_events")
        median = extra.get("median_queue_wait_ms")
        p95 = extra.get("p95_queue_wait_ms")
        maximum = extra.get("max_queue_wait_ms")
        if (
            isinstance(session_hash, str)
            and isinstance(sample_count, int)
            and isinstance(queue_depth, int)
            and isinstance(starvation_events, int)
            and isinstance(median, (int, float))
            and isinstance(p95, (int, float))
            and isinstance(maximum, (int, float))
        ):
            metrics.append(
                (
                    session_hash,
                    sample_count,
                    queue_depth,
                    starvation_events,
                    float(median),
                    float(p95),
                    float(maximum),
                )
            )

    handle = logger.add(sink, level="INFO")
    try:
        queued = asyncio.create_task(_open(controller, "queued", "private-session-id"))
        await _wait_queued(controller, "private-session-id", 1)
        await active.aclose()
        execution, attempt = await asyncio.wait_for(queued, 1)
        await attempt.aclose()
        execution.succeed()
    finally:
        logger.remove(handle)
        await active.aclose()
        controller.close()

    assert len(metrics) == 1
    session_hash, count, depth, starvation, median, p95, maximum = metrics[0]
    assert session_hash == hash_session_id("private-session-id")
    assert session_hash != "private-session-id"
    assert count == 1
    assert depth == 0
    assert starvation == 0
    assert median >= 0
    assert p95 >= 0
    assert maximum >= median


@pytest.mark.asyncio
async def test_all_full_session_queues_drain_without_deadlock() -> None:
    controller = _controller()
    _, active = await _open(controller, "blocker", "session-z")

    async def finish_request(request_id: str, session_id: str) -> str:
        execution, attempt = await _open(controller, request_id, session_id)
        await attempt.aclose()
        execution.succeed()
        return request_id

    queued = [
        asyncio.create_task(finish_request(f"{session}-{index}", session))
        for session in ("session-a", "session-b")
        for index in range(8)
    ]
    await _wait_queued(controller, "session-a", 8)
    await _wait_queued(controller, "session-b", 8)
    await active.aclose()

    completed = await asyncio.wait_for(asyncio.gather(*queued), 2)
    assert len(completed) == 16
    capacity = cast(
        ProviderCapacityLimiter, _private_attribute(controller, "_capacity")
    )
    session_queues = cast(
        dict[str, list[object]],
        _private_attribute(capacity, "_session_queues"),
    )
    assert len(session_queues) == 0
    controller.close()


@pytest.mark.asyncio
async def test_dynamic_session_cap_shrinks_as_sessions_become_active() -> None:
    controller = _controller(max_concurrency=8)
    a1_execution, a1 = await _open(controller, "a1", "session-a")
    a2_execution, a2 = await _open(controller, "a2", "session-a")
    other_sessions = [
        await _open(controller, f"{session}-1", session)
        for session in ("session-b", "session-c", "session-d")
    ]

    a3_task = asyncio.create_task(_open(controller, "a3", "session-a"))
    await _wait_queued(controller, "session-a", 1)
    capacity = cast(
        ProviderCapacityLimiter, _private_attribute(controller, "_capacity")
    )
    session_concurrency_limit = cast(
        Callable[[], int],
        _private_attribute(capacity, "_session_concurrency_limit"),
    )
    assert session_concurrency_limit() == 2
    assert not a3_task.done()

    e1_execution, e1 = await asyncio.wait_for(_open(controller, "e1", "session-e"), 1)
    e2_execution, e2 = await asyncio.wait_for(_open(controller, "e2", "session-e"), 1)
    assert session_concurrency_limit() == 2
    assert not a3_task.done()

    await a1.aclose()
    a1_execution.succeed()
    a3_execution, a3 = await asyncio.wait_for(a3_task, 1)

    for execution, attempt in [
        (a2_execution, a2),
        *other_sessions,
        (e1_execution, e1),
        (e2_execution, e2),
        (a3_execution, a3),
    ]:
        await attempt.aclose()
        execution.succeed()
    controller.close()


@pytest.mark.asyncio
async def test_cancelled_waiter_is_removed_and_does_not_deadlock_queue() -> None:
    controller = _controller()
    _, active = await _open(controller, "active", "session-a")
    cancelled = asyncio.create_task(_open(controller, "cancelled", "session-b"))
    await _wait_queued(controller, "session-b", 1)
    _ = cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    capacity = cast(
        ProviderCapacityLimiter, _private_attribute(controller, "_capacity")
    )
    session_queues = cast(
        dict[str, list[object]],
        _private_attribute(capacity, "_session_queues"),
    )
    session_hash = hash_session_id("session-b")
    assert session_hash is not None
    assert len(session_queues.get(session_hash, ())) == 0

    next_execution_task = asyncio.create_task(_open(controller, "next", "session-b"))
    await _wait_queued(controller, "session-b", 1)
    await active.aclose()
    next_execution, next_attempt = await asyncio.wait_for(next_execution_task, 1)
    await next_attempt.aclose()
    next_execution.succeed()
    controller.close()


@pytest.mark.asyncio
async def test_queue_overflow_fails_fast_and_retry_keeps_original_fifo_order() -> None:
    controller = _controller()
    parent_execution, parent_attempt = await _open(controller, "parent", "session-a")
    await parent_attempt.aclose()
    blocker_execution, blocker = await _open(controller, "blocker", "session-z")

    sibling = asyncio.create_task(_open(controller, "sibling", "session-a"))
    await _wait_queued(controller, "session-a", 1)
    parent_retry = asyncio.create_task(_open(controller, "parent", "session-a"))
    await _wait_queued(controller, "session-a", 2)
    overflow_tasks = []
    for index in range(3, 10):
        task = asyncio.create_task(_open(controller, f"overflow-{index}", "session-a"))
        overflow_tasks.append(task)
        if index < 9:
            await _wait_queued(controller, "session-a", index - 1)
    with pytest.raises(ExecutionFailure, match="queue is full"):
        await asyncio.wait_for(overflow_tasks[-1], 1)

    await blocker.aclose()
    retry_execution, retry = await asyncio.wait_for(parent_retry, 1)
    await retry.aclose()
    sibling_execution, sibling_attempt = await asyncio.wait_for(sibling, 1)
    await sibling_attempt.aclose()
    retry_execution.succeed()
    sibling_execution.succeed()

    for task in overflow_tasks[:-1]:
        execution, attempt = await asyncio.wait_for(task, 1)
        await attempt.aclose()
        execution.succeed()
    parent_execution.succeed()
    blocker_execution.succeed()
    controller.close()
