import asyncio
import contextlib
import time
from collections.abc import AsyncIterator
from typing import Never

import pytest
import pytest_asyncio

from free_claude_code.messaging.delivery_failures import PlatformRateLimited
from free_claude_code.messaging.limiter import MessagingRateLimiter
from tests.assertions import cancel_and_assert_cancelled, cancel_pending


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
        limiter1 = limiters.create(rate_limit=1, rate_window=0.5)
        limiter2 = limiters.create(rate_limit=99, rate_window=99.0)

        assert limiter1 is not limiter2
        assert limiter1.limiter._rate_limit == 1
        assert limiter1.limiter._rate_window == 0.5
        assert limiter2.limiter._rate_limit == 99
        assert limiter2.limiter._rate_window == 99.0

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
        limiter = limiters.create(rate_limit=1, rate_window=1.0)

        edits = []

        async def mock_edit(msg_id: str, content: str) -> str:
            edits.append((msg_id, content))
            return f"done_{content}"

        # Submit the whole burst before yielding to the worker.
        for i in range(5):
            limiter.fire_and_forget(
                lambda i=i: mock_edit("msg1", f"update_{i}"), dedup_key="edit:msg1"
            )

        await asyncio.wait_for(asyncio.gather(*limiter._background_tasks), timeout=2.0)
        assert edits == [("msg1", "update_4")]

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
        """A platform rate limit holds later work for its retry_after."""
        limiter = limiters.create(rate_limit=1, rate_window=1.0)
        call_count = 0

        async def mock_fail() -> Never:
            nonlocal call_count
            call_count += 1
            raise PlatformRateLimited(1)

        async def mock_success() -> str:
            nonlocal call_count
            call_count += 1
            return "success"

        with contextlib.suppress(PlatformRateLimited):
            await limiter.enqueue(mock_fail, dedup_key="key1")

        assert limiter._paused_until > 0

        start = time.time()
        await limiter.enqueue(mock_success, dedup_key="key2")
        duration = time.time() - start

        assert duration >= 0.9, (
            f"Should have waited for the rate limit, but took {duration:.2f}s"
        )
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_flood_wording_alone_does_not_pause(
        self, limiters: _Limiters
    ) -> None:
        """Only a typed platform rate limit pauses; error text does not."""
        limiter = limiters.create(rate_limit=1, rate_window=1.0)

        async def mock_flood() -> Never:
            raise Exception("Flood wait: retry after 2 seconds")

        with contextlib.suppress(Exception):
            await limiter.enqueue(mock_flood, dedup_key="retry_parse")

        assert limiter._paused_until == 0

    @pytest.mark.asyncio
    async def test_non_flood_exception_no_pause(self, limiters: _Limiters) -> None:
        """Non-flood exception doesn't trigger pause."""
        limiter = limiters.create(rate_limit=1, rate_window=1.0)

        async def mock_error() -> Never:
            raise ValueError("some regular error")

        with contextlib.suppress(ValueError):
            await limiter.enqueue(mock_error, dedup_key="non_flood")

        # Should NOT have paused since it's not a flood error
        assert limiter._paused_until == 0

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

        async def failing_enqueue(func: object, dedup_key: object = None) -> Never:
            raise ValueError("secret upstream detail")

        async def task() -> None:
            return None

        # Fail before the worker sees the task, so only fire_and_forget can log.
        monkeypatch.setattr(limiter, "enqueue", failing_enqueue)
        limiter.fire_and_forget(task, dedup_key="fire_fail")
        await asyncio.wait_for(asyncio.gather(*limiter._background_tasks), timeout=2.0)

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

        async def fail_task() -> Never:
            nonlocal calls
            calls += 1
            raise ConnectionError("connect failed")

        limiter.fire_and_forget(fail_task, dedup_key="edit:1:2")
        await asyncio.wait_for(asyncio.gather(*limiter._background_tasks), timeout=5.0)

        assert calls == 1

    @pytest.mark.asyncio
    async def test_shutdown_settles_active_queued_and_background_work(
        self, limiters: _Limiters
    ) -> None:
        limiter = limiters.create(rate_limit=1, rate_window=60.0)
        active_started = asyncio.Event()
        never_finish = asyncio.Event()

        async def active_operation() -> None:
            active_started.set()
            await never_finish.wait()

        active = asyncio.create_task(
            limiter.enqueue(active_operation, dedup_key="active")
        )
        await active_started.wait()

        async def queued_operation() -> None:
            await never_finish.wait()

        queued = asyncio.create_task(
            limiter.enqueue(queued_operation, dedup_key="queued")
        )
        limiter.fire_and_forget(queued_operation, dedup_key="background")
        await asyncio.sleep(0)

        await limiter.shutdown(timeout=0.1)
        results = await asyncio.gather(active, queued, return_exceptions=True)

        assert all(isinstance(result, asyncio.CancelledError) for result in results)
        assert limiter._background_tasks == set()
        assert limiter._queue_map == {}
        assert len(limiter._queue_list) == 0

    @pytest.mark.asyncio
    async def test_enqueue_cannot_enter_after_shutdown_begins(
        self, limiters: _Limiters
    ) -> None:
        limiter = limiters.create(rate_limit=1, rate_window=1.0)
        await limiter._condition.acquire()

        async def succeed() -> str:
            return "unexpected"

        enqueue_task = asyncio.create_task(
            limiter.enqueue(succeed, dedup_key="shutdown-race")
        )
        await asyncio.sleep(0)
        shutdown_task = asyncio.create_task(limiter.shutdown(timeout=0.1))
        await asyncio.sleep(0)
        assert limiter._closed is True

        limiter._condition.release()
        await shutdown_task

        with pytest.raises(RuntimeError, match="is closed"):
            await enqueue_task

    @pytest.mark.asyncio
    async def test_shutdown_preserves_external_cancellation(
        self, limiters: _Limiters
    ) -> None:
        limiter = limiters.create(rate_limit=1, rate_window=1.0)
        release = asyncio.Event()

        async def cancellation_resistant_worker() -> None:
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()

        worker_task = limiter._worker_task
        assert worker_task is not None
        await asyncio.sleep(0)
        cancel_pending(worker_task)
        await asyncio.gather(worker_task, return_exceptions=True)
        limiter._worker_task = asyncio.create_task(cancellation_resistant_worker())
        shutdown_task = asyncio.create_task(limiter.shutdown(timeout=1.0))
        await asyncio.sleep(0)

        cancel_pending(shutdown_task)
        release.set()

        with pytest.raises(asyncio.CancelledError):
            await shutdown_task

    @pytest.mark.asyncio
    async def test_cancelled_shutdown_retries_queued_future_settlement(
        self, limiters: _Limiters
    ) -> None:
        limiter = limiters.create(rate_limit=1, rate_window=60.0)
        active_started = asyncio.Event()
        never_finish = asyncio.Event()

        async def active_operation() -> None:
            active_started.set()
            await never_finish.wait()

        active = asyncio.create_task(
            limiter.enqueue(active_operation, dedup_key="active")
        )
        await active_started.wait()

        async def queued_operation() -> None:
            await never_finish.wait()

        queued = asyncio.create_task(
            limiter.enqueue(queued_operation, dedup_key="queued")
        )
        while "queued" not in limiter._queue_map:
            await asyncio.sleep(0)

        await limiter._condition.acquire()
        shutdown_task = asyncio.create_task(limiter.shutdown())
        await asyncio.sleep(0)
        assert limiter._closed is True

        await cancel_and_assert_cancelled(shutdown_task)
        limiter._condition.release()

        await limiter.shutdown(timeout=0.1)
        results = await asyncio.gather(active, queued, return_exceptions=True)

        assert all(isinstance(result, asyncio.CancelledError) for result in results)
        assert limiter._queue_map == {}
        assert len(limiter._queue_list) == 0
        assert limiter._worker_task is None

    @pytest.mark.asyncio
    async def test_cancelled_operation_does_not_stop_owned_worker(
        self, limiters: _Limiters
    ) -> None:
        limiter = limiters.create(rate_limit=2, rate_window=1.0)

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
        assert limiter._worker_task is not None
        assert not limiter._worker_task.done()
