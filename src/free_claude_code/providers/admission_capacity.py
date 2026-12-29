"""Provider capacity shared by clients with independent credential recovery."""

import asyncio
import hashlib
import math
import statistics
import time
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass

from loguru import logger

from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.providers.admission_policy import ProviderAdmissionLimits

_SESSION_QUEUE_LIMIT = 8
_SESSION_QUEUE_AGE_SECONDS = 5.0
_SESSION_STARVATION_SECONDS = 30.0
_SESSION_WAIT_SAMPLE_LIMIT = 256
_TICKET_RETENTION_SECONDS = 3600.0


def hash_session_id(session_id: str | None) -> str | None:
    """Return a short, non-reversible identifier for session telemetry."""
    if session_id is None or session_id == "":
        return None
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]


@dataclass(slots=True)
class _QueuedRequest:
    ticket_id: str
    session_hash: str
    order: int
    enqueued_at: float


class ProviderCapacityLimiter:
    """Own one provider's rate history, active slots, and capacity waiters."""

    def __init__(
        self,
        limits: ProviderAdmissionLimits,
        *,
        provider_name: str | None = None,
    ) -> None:
        self._limits = limits
        self._provider_name = provider_name
        self._fair_queue_enabled = (
            provider_name == "nvidia_nim" and limits.nim_session_fair_scheduler
        )
        self._admission_times: deque[float] = deque()
        self._last_discarded_at: float | None = None
        self._active_attempts = 0
        self._active_by_session: dict[str, int] = {}
        self._session_queues: dict[str, list[_QueuedRequest]] = {}
        self._session_rotation: deque[str] = deque()
        self._ticket_orders: dict[tuple[str, str], tuple[int, float]] = {}
        self._active_tickets: set[tuple[str, str]] = set()
        self._next_ticket_order = 0
        self._session_wait_samples: dict[str, deque[float]] = {}
        self._starvation_events: dict[str, int] = {}
        self._changed = asyncio.Event()

    def reconfigure(self, limits: ProviderAdmissionLimits) -> None:
        """Update limits without resetting occupancy or admission history."""
        if limits != self._limits:
            was_enabled = self._fair_queue_enabled
            self._limits = limits
            self._fair_queue_enabled = (
                self._provider_name == "nvidia_nim"
                and limits.nim_session_fair_scheduler
            )
            if was_enabled != self._fair_queue_enabled:
                self._clear_queued_requests()
            self.wake_waiters()

    def wake_waiters(self) -> None:
        changed = self._changed
        self._changed = asyncio.Event()
        changed.set()

    async def acquire(
        self,
        permit_is_current: Callable[[], bool],
        *,
        session_hash: str | None = None,
        ticket_id: str | None = None,
    ) -> bool:
        """Charge capacity only while the caller's recovery permit is valid."""
        if (
            self._fair_queue_enabled
            and session_hash is not None
            and session_hash != ""
            and ticket_id is not None
            and ticket_id != ""
        ):
            return await self._acquire_fair(
                permit_is_current, session_hash=session_hash, ticket_id=ticket_id
            )
        return await self._acquire_shared(permit_is_current, session_hash=session_hash)

    async def _acquire_shared(
        self,
        permit_is_current: Callable[[], bool],
        *,
        session_hash: str | None = None,
    ) -> bool:
        while permit_is_current():
            changed = self._changed
            now = time.monotonic()
            ready_at = self._capacity_ready_at(now)
            if self._active_attempts < self._limits.max_concurrency and ready_at <= now:
                self._admission_times.append(now)
                self._active_attempts += 1
                if session_hash is not None:
                    self._active_by_session[session_hash] = (
                        self._active_by_session.get(session_hash, 0) + 1
                    )
                return True

            delay = (
                max(0.0, ready_at - now)
                if self._active_attempts < self._limits.max_concurrency
                else None
            )
            try:
                async with asyncio.timeout(delay):
                    await changed.wait()
            except TimeoutError:
                pass
        return False

    async def _acquire_fair(
        self,
        permit_is_current: Callable[[], bool],
        *,
        session_hash: str,
        ticket_id: str,
    ) -> bool:
        if not permit_is_current():
            return False

        now = time.monotonic()
        self._purge_old_tickets(now)
        ticket_key = (session_hash, ticket_id)
        ticket = self._ticket_orders.get(ticket_key)
        session_queue = self._session_queues.setdefault(session_hash, [])
        if len(session_queue) >= _SESSION_QUEUE_LIMIT and ticket is None:
            if len(session_queue) == 0:
                _ = self._session_queues.pop(session_hash, None)
            logger.bind(
                event="provider.session_queue.rejected",
                provider=self._provider_name,
                session_id_hash=session_hash,
                queue_depth=len(session_queue),
                queue_limit=_SESSION_QUEUE_LIMIT,
            ).warning("Provider session queue is full")
            raise ExecutionFailure(
                kind=FailureKind.RATE_LIMIT,
                status_code=429,
                message="The session request queue is full; retry shortly.",
                retryable=False,
            )

        if ticket is None:
            ticket = (self._next_ticket_order, now)
            self._next_ticket_order += 1
            self._ticket_orders[ticket_key] = ticket
        waiter = _QueuedRequest(ticket_id, session_hash, ticket[0], now)
        was_empty = len(session_queue) == 0
        session_queue.append(waiter)
        session_queue.sort(key=lambda queued: queued.order)
        if was_empty:
            self._session_rotation.append(session_hash)

        did_log_queued = False
        try:
            while permit_is_current():
                changed = self._changed
                now = time.monotonic()
                ready_at = self._capacity_ready_at(now)
                next_session = self._next_session(now)
                at_head = (
                    bool(self._session_queues.get(session_hash))
                    and self._session_queues[session_hash][0] is waiter
                )
                if (
                    next_session == session_hash
                    and at_head
                    and self._active_attempts < self._limits.max_concurrency
                    and self._active_by_session.get(session_hash, 0)
                    < self._session_concurrency_limit()
                    and ready_at <= now
                ):
                    self._admission_times.append(now)
                    self._active_attempts += 1
                    self._active_by_session[session_hash] = (
                        self._active_by_session.get(session_hash, 0) + 1
                    )
                    self._active_tickets.add(ticket_key)
                    self._remove_waiter(waiter, rotate=True)
                    self._record_session_wait(waiter, now)
                    self.wake_waiters()
                    return True

                if not self._fair_queue_enabled:
                    self._remove_waiter(waiter)
                    return await self._acquire_shared(
                        permit_is_current, session_hash=session_hash
                    )

                if not did_log_queued:
                    did_log_queued = True
                    logger.bind(
                        event="provider.session.state",
                        state="queued",
                        provider=self._provider_name,
                        session_id_hash=session_hash,
                        request_id=ticket_id,
                        queue_depth=len(self._session_queues.get(session_hash, ())),
                    ).info("Session request queued for provider capacity")

                delay = None
                if (
                    self._active_attempts < self._limits.max_concurrency
                    and next_session is not None
                ):
                    if ready_at > now:
                        delay = ready_at - now
                    else:
                        age_delay = self._next_age_delay(now)
                        delay = age_delay
                try:
                    async with asyncio.timeout(delay):
                        await changed.wait()
                except TimeoutError:
                    pass
        except asyncio.CancelledError:
            self._remove_waiter(waiter)
            self.wake_waiters()
            raise

        self._remove_waiter(waiter)
        self.wake_waiters()
        return False

    def _capacity_ready_at(self, now: float) -> float:
        limits = self._limits
        cutoff = now - limits.rate_window
        while len(self._admission_times) > 0 and self._admission_times[0] <= cutoff:
            self._last_discarded_at = self._admission_times.popleft()

        ready_at = now
        if self._last_discarded_at is not None:
            ready_at = max(ready_at, self._last_discarded_at + limits.rate_window)
        if len(self._admission_times) >= limits.rate_limit:
            ready_at = max(
                ready_at,
                self._admission_times[-limits.rate_limit] + limits.rate_window,
            )
        return ready_at

    def _session_concurrency_limit(self) -> int:
        active_sessions = len(
            self._active_by_session.keys() | self._session_queues.keys()
        )
        if active_sessions == 0:
            return self._limits.max_concurrency
        return max(1, math.ceil(self._limits.max_concurrency / active_sessions))

    def _next_session(self, now: float) -> str | None:
        eligible = [
            (session, queue[0])
            for session in self._session_rotation
            if (queue := self._session_queues.get(session)) is not None
            and len(queue) > 0
            and self._active_by_session.get(session, 0)
            < self._session_concurrency_limit()
        ]
        if len(eligible) == 0:
            return None
        aged = [
            (session, waiter)
            for session, waiter in eligible
            if now - waiter.enqueued_at >= _SESSION_QUEUE_AGE_SECONDS
        ]
        if len(aged) > 0:
            return min(aged, key=lambda item: item[1].order)[0]
        return eligible[0][0]

    def _next_age_delay(self, now: float) -> float | None:
        pending = [
            waiter
            for session, queue in self._session_queues.items()
            if len(queue) > 0
            and self._active_by_session.get(session, 0)
            < self._session_concurrency_limit()
            for waiter in (queue[0],)
            if now - waiter.enqueued_at < _SESSION_QUEUE_AGE_SECONDS
        ]
        if len(pending) == 0:
            return None
        return max(
            0.0,
            min(waiter.enqueued_at for waiter in pending)
            + _SESSION_QUEUE_AGE_SECONDS
            - now,
        )

    def _remove_waiter(self, waiter: _QueuedRequest, *, rotate: bool = False) -> None:
        queue = self._session_queues.get(waiter.session_hash)
        if queue is None:
            return
        try:
            queue.remove(waiter)
        except ValueError:
            return
        if len(queue) == 0:
            _ = self._session_queues.pop(waiter.session_hash, None)
            with suppress(ValueError):
                self._session_rotation.remove(waiter.session_hash)
            # Evict per-session wait-sample / starvation telemetry once the
            # session queue drains so finished sessions do not accumulate forever.
            _ = self._session_wait_samples.pop(waiter.session_hash, None)
            _ = self._starvation_events.pop(waiter.session_hash, None)
        elif rotate:
            with suppress(ValueError):
                self._session_rotation.remove(waiter.session_hash)
            self._session_rotation.append(waiter.session_hash)

    def _record_session_wait(self, waiter: _QueuedRequest, now: float) -> None:
        wait_s = max(0.0, now - waiter.enqueued_at)
        samples = self._session_wait_samples.setdefault(
            waiter.session_hash, deque(maxlen=_SESSION_WAIT_SAMPLE_LIMIT)
        )
        samples.append(wait_s)
        if wait_s >= _SESSION_STARVATION_SECONDS:
            self._starvation_events[waiter.session_hash] = (
                self._starvation_events.get(waiter.session_hash, 0) + 1
            )
            logger.bind(
                event="provider.session_queue.starved",
                provider=self._provider_name,
                session_id_hash=waiter.session_hash,
                request_id=waiter.ticket_id,
                queue_wait_ms=round(wait_s * 1000, 2),
            ).warning("Session request exceeded the starvation threshold")

        ordered = sorted(samples)
        p95_index = max(0, math.ceil(len(ordered) * 0.95) - 1)
        logger.bind(
            event="provider.session_queue.metrics",
            provider=self._provider_name,
            session_id_hash=waiter.session_hash,
            request_id=waiter.ticket_id,
            queue_wait_ms=round(wait_s * 1000, 2),
            median_queue_wait_ms=round(statistics.median(ordered) * 1000, 2),
            p95_queue_wait_ms=round(ordered[p95_index] * 1000, 2),
            max_queue_wait_ms=round(ordered[-1] * 1000, 2),
            sample_count=len(ordered),
            queue_depth=len(self._session_queues.get(waiter.session_hash, ())),
            starvation_events=self._starvation_events.get(waiter.session_hash, 0),
        ).info("Provider session queue metrics")

    def _purge_old_tickets(self, now: float) -> None:
        cutoff = now - _TICKET_RETENTION_SECONDS
        expired_sessions: set[str] = set()
        for key, (_, created_at) in tuple(self._ticket_orders.items()):
            if (
                created_at < cutoff
                and key not in self._active_tickets
                and not any(
                    waiter.ticket_id == key[1]
                    for waiter in self._session_queues.get(key[0], ())
                )
            ):
                _ = self._ticket_orders.pop(key, None)
                expired_sessions.add(key[0])

        if len(expired_sessions) > 0:
            retained_sessions = {
                session_hash for session_hash, _ticket_id in self._ticket_orders
            }
            retained_sessions.update(self._active_by_session)
            retained_sessions.update(self._session_queues)
            for session_hash in expired_sessions - retained_sessions:
                _ = self._session_wait_samples.pop(session_hash, None)
                _ = self._starvation_events.pop(session_hash, None)

    def _clear_queued_requests(self) -> None:
        self._session_queues.clear()
        self._session_rotation.clear()

    def release(
        self, session_hash: str | None = None, ticket_id: str | None = None
    ) -> None:
        self._active_attempts -= 1
        if session_hash is not None:
            active = self._active_by_session.get(session_hash, 0) - 1
            if active > 0:
                self._active_by_session[session_hash] = active
            else:
                _ = self._active_by_session.pop(session_hash, None)
            if ticket_id is not None:
                ticket_key = (session_hash, ticket_id)
                self._active_tickets.discard(ticket_key)
                if ticket_key in self._ticket_orders:
                    order, _ = self._ticket_orders[ticket_key]
                    self._ticket_orders[ticket_key] = (order, time.monotonic())
        self.wake_waiters()
