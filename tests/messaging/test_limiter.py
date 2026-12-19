import asyncio
import time
from collections.abc import AsyncIterator
from typing import Never
from unittest.mock import call, patch

import pytest
import pytest_asyncio

from free_claude_code.core.rate_limit import StrictSlidingWindowLimiter
from free_claude_code.messaging.delivery_failures import PlatformRateLimited
from free_claude_code.messaging.limiter import MessagingRateLimiter
from tests.assertions import cancel_and_assert_cancelled


class _Limiters:
    def __init__(self) -> None:
        self.instances: list[MessagingRateLimiter] = []

    def create(self, *, rate_limit: int, rate_window: float) -> MessagingRateLimiter:
        limiter = MessagingRateLimiter(rate_limit=rate_limit, rate_window=rate_window)
        limiter.start()
        self.instances.append(limiter)
        return limiter


@pytest_asyncio.fixture
async def limiters() -> AsyncIterator[_Limiters]:
    pool = _Limiters()
    yield pool
    for limiter in reversed(pool.instances):
        await limiter.shutdown(timeout=0.1)


class TestMessagingRateLimiter:
    """Tests for MessagingRateLimiter."""

    @pytest.mark.asyncio
    async def test_instances_are_independent(self, limiters: _Limiters) -> None:
        """Each messaging runtime receives independent limiter state."""
        with patch(
            "free_claude_code.messaging.limiter.SlidingWindowLimiter",
            wraps=StrictSlidingWindowLimiter,
        ) as create_window:
            limiter1 = limiters.create(rate_limit=1, rate_window=0.5)
            limiter2 = limiters.create(rate_limit=99, rate_window=99.0)
        assert create_window.call_args_list == [call(1, 0.5), call(99, 99.0)]
        assert limiter1.limiter is not limiter2.limiter

        await limiter1.shutdown(timeout=0.1)

        async def succeed() -> str:
            return "still running"

        assert await limiter2.enqueue(succeed) == "still running"

    @pytest.mark.asyncio
    async def test_start_is_required_and_shutdown_is_idempotent(self) -> None:
        limiter = MessagingRateLimiter(rate_limit=1, rate_window=1.0)

        async def succeed() -> str:
            return "ok"

        with pytest.raises(RuntimeError, match="has not been started"):
            await limiter.enqueue(succeed)

        limiter.start()
        limiter.start()
        assert await limiter.enqueue(succeed) == "ok"
        await limiter.shutdown(timeout=0.1)
        await limiter.shutdown(timeout=0.1)

        with pytest.raises(RuntimeError, match="is closed"):
            await limiter.enqueue(succeed)

    @pytest.mark.asyncio
    async def test_compaction(self, limiters: _Limiters) -> None:
        """Queued edits with the same key deliver only the latest content."""
        limiter = limiters.create(rate_limit=10, rate_window=1.0)
        delivered = asyncio.Event()

        edits = []

        async def mock_edit(msg_id: str, content: str) -> str:
            edits.append((msg_id, content))
            delivered.set()
            return f"done_{content}"

        # Submit the whole burst before yielding to the worker.
        for i in range(5):
            limiter.fire_and_forget(
                lambda i=i: mock_edit("msg1", f"update_{i}"), dedup_key="edit:msg1"
            )

        await asyncio.wait_for(delivered.wait(), timeout=2)
        await limiter.enqueue(lambda: asyncio.sleep(0), dedup_key="next")
        assert edits == [("msg1", "update_4")]

    @pytest.mark.asyncio
    async def test_new_edit_keeps_first_queue_position(
        self, limiters: _Limiters
    ) -> None:
        limiter = limiters.create(rate_limit=10, rate_window=1.0)
        delivered: list[str] = []

        async def send(text: str) -> str:
            delivered.append(text)
            return text

        results = await asyncio.gather(
            limiter.enqueue(lambda: send("old"), "a"),
            limiter.enqueue(lambda: send("second"), "b"),
            limiter.enqueue(lambda: send("updated"), "a"),
        )

        assert delivered == ["updated", "second"]
        assert results == ["updated", "second", "updated"]

    @pytest.mark.asyncio
    async def test_compaction_and_futures_resolution(self, limiters: _Limiters) -> None:
        """
        Verify that even when compacted, all futures resolve to the result of the LAST execution.
        Logic ported from verify_limiter_v2.py
        """
        limiter = limiters.create(rate_limit=1, rate_window=0.5)

        call_counts = {}
        msg_id = "test_msg_hang"

        async def mock_edit(mid: str, content: str) -> str:
            call_counts[mid] = call_counts.get(mid, 0) + 1
            return f"result_{content}"

        async def task(i: int) -> object:
            return await limiter.enqueue(
                lambda i=i: mock_edit(msg_id, f"v{i}"), dedup_key=f"edit:{msg_id}"
            )

        # Enqueue 3 tasks concurrently
        results = await asyncio.wait_for(
            asyncio.gather(task(1), task(2), task(3)), timeout=2.0
        )

        # All results should be the LAST one executed
        for res in results:
            assert res == "result_v3", f"Expected result_v3, got {res}"

        # Calls should be compacted
        assert call_counts[msg_id] <= 2, f"Too many actual calls: {call_counts[msg_id]}"

    @pytest.mark.asyncio
    async def test_platform_rate_limit_pauses_the_worker(
        self, limiters: _Limiters
    ) -> None:
        """The platform cooldown delays the next call even with spare local capacity."""
        limiter = limiters.create(rate_limit=2, rate_window=1.0)

        async def limited() -> Never:
            raise PlatformRateLimited(1)

        with pytest.raises(PlatformRateLimited):
            await limiter.enqueue(limited, dedup_key="key1")

        started = time.monotonic()
        assert (
            await limiter.enqueue(
                lambda: asyncio.sleep(0, result="success"), dedup_key="key2"
            )
            == "success"
        )
        assert time.monotonic() - started >= 0.9

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            Exception("Flood wait: retry after 2 seconds"),
            ValueError("some regular error"),
        ],
    )
    async def test_untyped_failure_does_not_pause_the_next_message(
        self, limiters: _Limiters, error: Exception
    ) -> None:
        limiter = limiters.create(rate_limit=2, rate_window=1.0)

        async def fail() -> Never:
            raise error

        with pytest.raises(type(error)) as raised:
            await limiter.enqueue(fail)
        assert raised.value is error
        async with asyncio.timeout(1):
            assert (
                await limiter.enqueue(lambda: asyncio.sleep(0, result="sent")) == "sent"
            )

    @pytest.mark.asyncio
    async def test_proactive_strict_sliding_window(self, limiters: _Limiters) -> None:
        """
        Proactive limiter should enforce a strict sliding window:
        for any i, t[i+rate_limit] - t[i] >= rate_window (within tolerance).
        """
        limiter = limiters.create(rate_limit=2, rate_window=0.5)

        async def acquire(i: int) -> float:
            async def _do() -> float:
                return time.monotonic()

            result = await limiter.enqueue(_do, dedup_key=f"strict:{i}")
            assert isinstance(result, float)
            return result

        acquired = await asyncio.gather(*(acquire(i) for i in range(5)))
        acquired.sort()

        rate_limit = 2
        rate_window = 0.5
        tolerance = 0.05
        for i in range(len(acquired) - rate_limit):
            assert acquired[i + rate_limit] - acquired[i] >= rate_window - tolerance, (
                f"Sliding window violated at i={i}: "
                f"dt={acquired[i + rate_limit] - acquired[i]:.3f}s"
            )

    @pytest.mark.asyncio
    async def test_compaction_last_task_fails_all_futures_get_exception(
        self, limiters: _Limiters
    ) -> None:
        """When compacted task's last func fails, all futures get the exception."""
        limiter = limiters.create(rate_limit=1, rate_window=1.0)

        async def ok_task() -> str:
            return "ok"

        async def fail_task() -> Never:
            raise RuntimeError("last task failed")

        future1 = asyncio.create_task(limiter.enqueue(ok_task, dedup_key="fail_key"))
        future2 = asyncio.create_task(limiter.enqueue(fail_task, dedup_key="fail_key"))

        with pytest.raises(RuntimeError, match="last task failed"):
            await future1
        with pytest.raises(RuntimeError, match="last task failed"):
            await future2

    @pytest.mark.asyncio
    async def test_fire_and_forget_failure_logged(
        self,
        limiters: _Limiters,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """fire_and_forget logs its own failure and does not re-raise."""
        limiter = limiters.create(rate_limit=1, rate_window=1.0)
        attempted = asyncio.Event()

        async def failing_enqueue(func: object, dedup_key: object = None) -> Never:
            attempted.set()
            raise ValueError("secret upstream detail")

        async def task() -> None:
            return None

        # Fail before the worker sees the task, so only fire_and_forget can log.
        monkeypatch.setattr(limiter, "enqueue", failing_enqueue)
        limiter.fire_and_forget(task, dedup_key="fire_fail")
        await asyncio.wait_for(attempted.wait(), timeout=2)

        errors = [r.message for r in caplog.records if r.levelname == "ERROR"]
        assert any("fire_fail" in m and "ValueError" in m for m in errors)
        joined = " ".join(r.message for r in caplog.records)
        assert "secret upstream detail" not in joined

    @pytest.mark.asyncio
    async def test_fire_and_forget_runs_failed_task_once(
        self, limiters: _Limiters
    ) -> None:
        """A failed background task is not replayed; platform adapters own retries."""
        limiter = limiters.create(rate_limit=10, rate_window=1.0)
        calls = 0
        attempted = asyncio.Event()

        async def fail_task() -> Never:
            nonlocal calls
            calls += 1
            attempted.set()
            raise ConnectionError("connect failed")

        limiter.fire_and_forget(fail_task, dedup_key="edit:1:2")
        await asyncio.wait_for(attempted.wait(), timeout=2)
        await limiter.enqueue(lambda: asyncio.sleep(0))

        assert calls == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cancel_shutdown", [False, True])
    async def test_shutdown_blocks_new_work_and_settles_pending_deliveries(
        self, limiters: _Limiters, cancel_shutdown: bool
    ) -> None:
        limiter = limiters.create(rate_limit=10, rate_window=1.0)
        started = asyncio.Event()
        closing = asyncio.Event()
        release = asyncio.Event()

        async def active_operation() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                closing.set()
                await release.wait()
                raise

        async def queued_operation() -> None:
            pytest.fail("Queued work must never run during shutdown")

        active = asyncio.create_task(limiter.enqueue(active_operation, "active"))
        await started.wait()
        queued = asyncio.create_task(limiter.enqueue(queued_operation, "queued"))
        before = asyncio.all_tasks()
        limiter.fire_and_forget(queued_operation, "background")
        (background,) = asyncio.all_tasks() - before
        await asyncio.sleep(0)

        shutdown = asyncio.create_task(limiter.shutdown())
        try:
            await asyncio.wait_for(closing.wait(), timeout=2)
            with pytest.raises(RuntimeError, match="is closed"):
                await limiter.enqueue(queued_operation)
            with pytest.raises(RuntimeError, match="is closed"):
                limiter.fire_and_forget(queued_operation)
            if cancel_shutdown:
                await cancel_and_assert_cancelled(shutdown)
        finally:
            release.set()
        if not cancel_shutdown:
            await shutdown
        await limiter.shutdown(timeout=0.1)

        assert active.cancelled()
        assert queued.cancelled()
        assert background.cancelled()

    @pytest.mark.asyncio
    async def test_cancelled_operation_does_not_stop_owned_worker(
        self, limiters: _Limiters
    ) -> None:
        limiter = limiters.create(rate_limit=3, rate_window=1.0)

        async def cancelled_operation() -> None:
            raise asyncio.CancelledError

        async def successful_operation() -> str:
            return "delivered"

        first = asyncio.create_task(
            limiter.enqueue(cancelled_operation, dedup_key="cancelled")
        )
        second = asyncio.create_task(
            limiter.enqueue(successful_operation, dedup_key="next")
        )
        results = await asyncio.gather(first, second, return_exceptions=True)

        assert isinstance(results[0], asyncio.CancelledError)
        assert results[1] == "delivered"
        async with asyncio.timeout(2):
            assert await limiter.enqueue(successful_operation) == "delivered"
