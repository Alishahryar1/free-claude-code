"""Provider-owned admission, concurrency, and coordinated retry lifecycle."""

import asyncio
import random
import time
import uuid
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from contextvars import Context, ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from functools import partial
from typing import Literal, Protocol, TypeVar

from loguru import logger

from free_claude_code.config.constants import PROVIDER_MAX_ATTEMPTS_DEFAULT
from free_claude_code.core.diagnostics import reported_http_status
from free_claude_code.core.json_types import is_wire_mapping
from free_claude_code.core.stream_delivery import (
    StreamDeliveryState,
    current_stream_delivery,
)
from free_claude_code.core.trace import trace_event
from free_claude_code.providers.admission_capacity import ProviderCapacityLimiter
from free_claude_code.providers.admission_policy import ProviderAdmissionLimits
from free_claude_code.providers.canonical_failures import ProviderFailureOverride
from free_claude_code.providers.endpoint import RequestEndpoint
from free_claude_code.providers.endpoint_types import HttpEndpoint
from free_claude_code.providers.failure_classification import classify
from free_claude_code.providers.recovery_errors import ProviderRecoveryExhausted
from free_claude_code.providers.recovery_policy import (
    EpisodeView,
    Exhaust,
    FailedAttempt,
    FailFromEpisode,
    GiveUp,
    OpenEpisode,
    RearmProbe,
    RecoveryTiming,
    StartCooldown,
    Wait,
    on_failure,
    retry_after_seconds,
)

T = TypeVar("T")

DEFAULT_UPSTREAM_BASE_DELAY = 2.0
DEFAULT_UPSTREAM_MAX_DELAY = 60.0
DEFAULT_UPSTREAM_JITTER = 1.0

_quiet_discovery = ContextVar("quiet_discovery_recovery_logs", default=False)


@contextmanager
def quiet_discovery_recovery_logs(enabled: bool) -> Generator[None]:
    """Keep optional probe retries at debug level without silencing other tasks."""
    token = _quiet_discovery.set(enabled)
    try:
        yield
    finally:
        _quiet_discovery.reset(token)


def _log_recovery(message: str, *args: object) -> None:
    log = logger.debug if _quiet_discovery.get() else logger.warning
    log(message, *args)


# Corrected requests past this many use the request's tries.
_MAX_FREE_CORRECTIONS = 5


class ProviderOperationKind(StrEnum):
    """Safe trace category for one physical provider call."""

    MODEL_DISCOVERY = "model_discovery"
    GENERATION = "generation"
    CONTINUATION = "continuation"


class ProviderExecutionState(StrEnum):
    """Terminal state of one logical provider operation."""

    ACTIVE = "active"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    ABANDONED = "abandoned"


class ProviderCorrectionAction(StrEnum):
    """Whether one deterministic request correction may consume another attempt."""

    RETRY = "retry"
    FINAL = "final"


@dataclass(frozen=True, slots=True)
class ProviderFailureDecision:
    """Immutable provider qualification and execution-budget decision."""

    retryable: bool
    retry_allowed: bool
    error: Exception


@dataclass(frozen=True, slots=True)
class _AttemptClaim:
    execution_id: str
    ordinal: int
    operation_kind: ProviderOperationKind


class ProviderAdmission(Protocol):
    """The operations a provider client can start on its selected key."""

    def start_execution(
        self, *, request_id: str | None = None, model: str | None = None
    ) -> ProviderExecution: ...


@dataclass(frozen=True, slots=True)
class _ClientAdmission:
    """A credential can occupy different slots in overlapping settings generations."""

    _controller: ProviderAdmissionController
    _api_key_number: int

    def start_execution(
        self, *, request_id: str | None = None, model: str | None = None
    ) -> ProviderExecution:
        return self._controller.start_execution(
            request_id=request_id, model=model, api_key_number=self._api_key_number
        )


class ProviderExecution:
    """Own one logical provider operation and its physical-attempt budget."""

    def __init__(
        self,
        gate: _RecoveryGate,
        *,
        max_attempts: int,
        request_id: str | None,
        model: str | None,
        api_key_number: int,
    ) -> None:
        self._gate = gate
        self._execution_id = str(uuid.uuid4())
        self._max_attempts = max_attempts
        self._request_id = request_id
        self._model = model
        self._api_key_number = api_key_number
        self._attempts_started = 0
        self._free_corrections = 0
        self._active_claim: _AttemptClaim | None = None
        self._failure: Exception | None = None
        self._state = ProviderExecutionState.ACTIVE
        self._delivery = current_stream_delivery()
        self._resolved_epoch: int | None = None

    @property
    def delivery(self) -> StreamDeliveryState | None:
        return self._delivery

    @property
    def execution_id(self) -> str:
        return self._execution_id

    @property
    def max_attempts(self) -> int:
        return self._max_attempts

    @property
    def request_id(self) -> str | None:
        return self._request_id

    @property
    def model(self) -> str | None:
        return self._model

    @property
    def api_key_number(self) -> int:
        return self._api_key_number

    @property
    def attempts_started(self) -> int:
        """Physical calls opened, which numbers each one in traces."""
        return self._attempts_started

    @property
    def tries_used(self) -> int:
        """Calls that count toward the limit and the backoff."""
        return self._attempts_started - self._free_corrections

    @property
    def can_attempt(self) -> bool:
        return (
            self._state is ProviderExecutionState.ACTIVE
            and self.tries_used < self._max_attempts
        )

    @property
    def attempts_remaining(self) -> int:
        if self._state is not ProviderExecutionState.ACTIVE:
            return 0
        return max(0, self._max_attempts - self.tries_used)

    @property
    def state(self) -> ProviderExecutionState:
        return self._state

    @property
    def last_failure(self) -> Exception | None:
        return self._failure

    @property
    def terminal_failure(self) -> Exception | None:
        """A retryable failure only becomes terminal once the execution has failed."""
        return self._failure if self._state is ProviderExecutionState.FAILED else None

    @property
    def has_active_attempt(self) -> bool:
        return self._active_claim is not None

    @property
    def resolved_recovery_epoch(self) -> int | None:
        """Recovery epoch recorded when the credential was last resolved."""
        return self._resolved_epoch

    async def resolve_credential(self, endpoint: RequestEndpoint) -> HttpEndpoint:
        """Resolve the endpoint token, remembering the recovery epoch it belongs to.

        A credential resolved before an OAuth reconnect keeps its old epoch, so
        a late 429 from it does not cool down the new account.
        """
        self._resolved_epoch = self._gate.recovery_epoch
        return await endpoint.resolve()

    async def open_attempt(
        self,
        operation_kind: ProviderOperationKind,
    ) -> ProviderAttempt:
        """Open the sole active physical call for this execution."""
        delivering = operation_kind in {
            ProviderOperationKind.GENERATION,
            ProviderOperationKind.CONTINUATION,
        }
        if delivering and self._delivery is None:
            raise RuntimeError("Generation requires a response delivery context")
        if not isinstance(operation_kind, ProviderOperationKind):
            raise TypeError("operation_kind must be a ProviderOperationKind")
        self._check_can_attempt()
        permit = await self._gate.acquire(self)
        claim: _AttemptClaim | None = None
        try:
            # Another task may have claimed this execution while capacity was full.
            self._check_can_attempt()
            self._attempts_started += 1
            claim = _AttemptClaim(
                self._execution_id, self._attempts_started, operation_kind
            )
            self._active_claim = claim
            attempt = ProviderAttempt(self._gate, self, permit, claim)
            trace_event(
                stage="provider",
                event="provider.attempt.started",
                source="provider",
                provider=self._gate.provider_name,
                api_key_number=self.api_key_number,
                request_id=self.request_id,
                model=self.model,
                execution_id=self.execution_id,
                operation_kind=operation_kind.value,
                attempt=claim.ordinal,
                max_attempts=self.max_attempts,
                probe=permit.probe,
                recovery_generation=permit.generation,
            )
            if delivering and self._delivery is not None:
                self._delivery.begin_attempt()
            return attempt
        except BaseException:
            if claim is not None:
                self.close_attempt(claim)
            self._gate.capacity.release()
            await self._gate.abandon_probe(self, permit)
            raise

    async def run_call(
        self,
        fn: Callable[[], Awaitable[T]],
        *,
        operation_kind: ProviderOperationKind,
        provider_failure_override: ProviderFailureOverride | None = None,
    ) -> T:
        """Run a callable that performs exactly one provider call per invocation."""
        try:
            while self.can_attempt:
                attempt = await self.open_attempt(operation_kind)
                try:
                    result = await fn()
                except Exception as error:
                    decision = await attempt.fail(
                        error,
                        provider_failure_override=provider_failure_override,
                    )
                    if not decision.retry_allowed:
                        if decision.error is not error:
                            raise decision.error from error
                        raise
                else:
                    await attempt.accept()
                    self.succeed()
                    return result
                finally:
                    await attempt.aclose()
        except asyncio.CancelledError as cancelled:
            self.abandon()
            # A discovery deadline can interrupt retry backoff. Retain the
            # provider failure so diagnostics can distinguish absence from DNS,
            # TLS or HTTP failures while cancellation still propagates.
            if (
                operation_kind is ProviderOperationKind.MODEL_DISCOVERY
                and (last_failure := self.last_failure) is not None
            ):
                raise cancelled from last_failure
            raise
        except Exception as error:
            self.fail(error)
            raise

        if (last_failure := self.last_failure) is not None:
            self.fail(last_failure)
            raise last_failure
        self.abandon()
        raise RuntimeError("provider execution ended without an attempt outcome")

    def succeed(self) -> None:
        """Mark the complete logical provider operation successful."""
        if self._state is ProviderExecutionState.ACTIVE:
            self._state = ProviderExecutionState.SUCCEEDED
            self._gate.detach(self)

    def fail(self, error: Exception) -> None:
        """Mark the complete logical provider operation failed."""
        if self._state is ProviderExecutionState.ACTIVE:
            self._failure = error
            self._state = ProviderExecutionState.FAILED
            self._gate.detach(self)

    def abandon(self) -> None:
        """Mark an unfinished logical provider operation abandoned."""
        if self._state is ProviderExecutionState.ACTIVE:
            self._state = ProviderExecutionState.ABANDONED
            self._gate.detach(self)

    def _check_can_attempt(self) -> None:
        if (terminal_error := self.terminal_failure) is not None:
            raise terminal_error
        if not self.can_attempt:
            raise RuntimeError("provider execution is terminal or exhausted")
        if self.has_active_attempt:
            raise RuntimeError("provider execution already has an active attempt")

    def close_attempt(self, claim: _AttemptClaim) -> None:
        """Release the active attempt if this claim still owns it."""
        if self._active_claim == claim:
            self._active_claim = None
            if self._state is not ProviderExecutionState.ACTIVE:
                self._gate.detach(self)

    def allow_correction(self) -> bool:
        """Count a rejected request as free while any remain, then ask for a try."""
        if self._free_corrections < _MAX_FREE_CORRECTIONS:
            self._free_corrections += 1
        return self.can_attempt

    def record_failure(self, error: Exception) -> None:
        """Remember the latest attempt failure while the operation is active."""
        if self._state is ProviderExecutionState.ACTIVE:
            self._failure = error


@dataclass(frozen=True, slots=True)
class _GatePermit:
    generation: int | None
    probe: bool
    recovery_epoch: int


@dataclass(slots=True)
class _RecoveryEpisode:
    generation: int
    leader: ProviderExecution | None
    ready_at: float
    last_error: Exception
    waiters: set[ProviderExecution] = field(default_factory=set)
    probe_active: bool = False
    terminal_until: float | None = None
    reports_cooldown: bool = False

    def failure(self) -> ProviderRecoveryExhausted:
        return ProviderRecoveryExhausted(
            self.last_error,
            retry_not_before=self.terminal_until if self.reports_cooldown else None,
        )


class ProviderAttempt:
    """One admitted upstream attempt and its held concurrency slot."""

    def __init__(
        self,
        gate: _RecoveryGate,
        execution: ProviderExecution,
        permit: _GatePermit,
        claim: _AttemptClaim,
    ) -> None:
        self._gate = gate
        self._execution = execution
        self._permit = permit
        self._claim = claim
        self._resolved = False
        self._accepted = False
        self._closed = False

    @property
    def accepted(self) -> bool:
        """Return whether upstream acceptance has resolved this attempt."""
        return self._accepted

    async def __aenter__(self) -> ProviderAttempt:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object | None,
    ) -> None:
        del exc_type, exc, traceback
        await self.aclose()

    async def accept(self) -> None:
        """Record a valid upstream response and close a recovery episode if probing."""
        if self._resolved or self._closed:
            return
        self._gate.finish_probe(self._execution, self._permit, outcome="success")
        self._resolve("accepted", accepted=True)

    async def correct(
        self, error: Exception, *, free: bool = False
    ) -> ProviderCorrectionAction:
        """Resolve one deterministic repair without provider backoff.

        A ``free`` repair uses a try only after the free corrections run out.
        """
        if self._resolved or self._closed:
            return ProviderCorrectionAction.FINAL
        self._execution.record_failure(error)
        status = reported_http_status(error)
        if self._execution.allow_correction() if free else self._execution.can_attempt:
            self._gate.correct_probe(self._execution, self._permit)
            self._resolve("corrected", status=status, error=error)
            return ProviderCorrectionAction.RETRY
        self._gate.finish_probe(self._execution, self._permit, outcome="rejected")
        self._execution.fail(error)
        self._resolve("rejected", status=status, error=error)
        return ProviderCorrectionAction.FINAL

    async def fail(
        self,
        error: Exception,
        *,
        provider_failure_override: ProviderFailureOverride | None = None,
    ) -> ProviderFailureDecision:
        """Classify one failure and return its immutable retry decision."""
        if self._resolved or self._closed:
            return ProviderFailureDecision(False, False, self._final_error(error))
        effective_error = (
            provider_failure_override(error)
            if provider_failure_override is not None
            else None
        )
        if effective_error is None:
            effective_error = error
        verdict = classify(effective_error)
        status = verdict.transient_status
        retryable = verdict.retryable
        self._execution.record_failure(error)
        if not retryable:
            self._gate.finish_probe(self._execution, self._permit, outcome="rejected")
            self._execution.fail(error)
            self._resolve("rejected", status=status, error=effective_error)
            return ProviderFailureDecision(False, False, self._final_error(error))
        self._gate.retryable_failure(
            self._execution,
            self._permit,
            error=error,
            status=status,
        )
        retry_allowed = self._execution.can_attempt
        if not retry_allowed:
            self._execution.fail(error)
            error = self._final_error(error)
        self._resolve(
            "retryable_failure",
            status=status,
            error=effective_error,
            retry_allowed=retry_allowed,
        )
        return ProviderFailureDecision(
            retryable=True,
            retry_allowed=retry_allowed,
            error=error,
        )

    def _final_error(self, error: Exception) -> Exception:
        terminal = self._execution.terminal_failure
        return terminal if terminal is not None else error

    def failure_after_cleanup(
        self, decision: ProviderFailureDecision
    ) -> ProviderFailureDecision:
        """Honor recovery that terminalized the execution during cleanup."""
        if (
            decision.retry_allowed
            and (error := self._execution.terminal_failure) is not None
        ):
            return ProviderFailureDecision(decision.retryable, False, error)
        return decision

    async def aclose(self) -> None:
        """Release attempt ownership and its concurrency slot exactly once."""
        if self._closed:
            return
        self._closed = True
        try:
            if not self._resolved:
                try:
                    await asyncio.shield(
                        self._gate.abandon_probe(
                            self._execution,
                            self._permit,
                        )
                    )
                finally:
                    self._resolve("abandoned")
        finally:
            self._execution.close_attempt(self._claim)
            self._gate.capacity.release()

    def _resolve(
        self,
        outcome: str,
        *,
        accepted: bool = False,
        status: int | None = None,
        error: BaseException | None = None,
        retry_allowed: bool | None = None,
    ) -> None:
        if self._resolved:
            return
        self._resolved = True
        self._accepted = accepted
        trace_event(
            stage="provider",
            event="provider.attempt.resolved",
            source="provider",
            provider=self._gate.provider_name,
            api_key_number=self._execution.api_key_number,
            request_id=self._execution.request_id,
            model=self._execution.model,
            execution_id=self._execution.execution_id,
            operation_kind=self._claim.operation_kind.value,
            attempt=self._claim.ordinal,
            max_attempts=self._execution.max_attempts,
            probe=self._permit.probe,
            recovery_generation=self._permit.generation,
            outcome=outcome,
            status_code=status,
            exc_type=(None if error is None else type(error).__name__),
            retry_allowed=retry_allowed,
        )


class ProviderAdmissionController:
    """Coordinate per-model recovery for one credential within provider capacity.

    Normal attempts pass through a strict sliding window and concurrency bulkhead.
    The first shared transient failure opens a recovery episode for its model. One
    logical execution owns its half-open probes; concurrent callers wait for that
    episode instead of starting independent retry loops.
    """

    def __init__(
        self,
        *,
        provider_name: str,
        rate_limit: int = 40,
        rate_window: float = 60.0,
        max_concurrency: int = 5,
        max_attempts: int = PROVIDER_MAX_ATTEMPTS_DEFAULT,
        base_delay: float = DEFAULT_UPSTREAM_BASE_DELAY,
        max_delay: float = DEFAULT_UPSTREAM_MAX_DELAY,
        jitter: float = DEFAULT_UPSTREAM_JITTER,
        capacity: ProviderCapacityLimiter | None = None,
    ) -> None:
        limits = ProviderAdmissionLimits(
            rate_limit, rate_window, max_concurrency, max_attempts
        )
        self._max_attempts = max_attempts
        self._gate = _RecoveryGate(
            provider_name,
            capacity if capacity is not None else ProviderCapacityLimiter(limits),
            RecoveryTiming(base_delay, max_delay, jitter),
        )
        logger.info(
            "Provider admission initialized for {} ({} req / {}s, "
            "max_concurrency={}, max_attempts={})",
            provider_name,
            rate_limit,
            rate_window,
            max_concurrency,
            max_attempts,
        )

    @property
    def provider_name(self) -> str:
        return self._gate.provider_name

    def for_key(self, api_key_number: int) -> ProviderAdmission:
        """Bind the client's slot while retaining this credential's recovery state."""
        return _ClientAdmission(self, api_key_number)

    def start_execution(
        self,
        *,
        request_id: str | None = None,
        model: str | None = None,
        api_key_number: int = 1,
    ) -> ProviderExecution:
        """Own one operation, with None reserved for model discovery recovery."""
        return ProviderExecution(
            self._gate,
            max_attempts=self._max_attempts,
            request_id=request_id,
            model=model,
            api_key_number=api_key_number,
        )

    def reset_recovery(self) -> None:
        """Discard stale recovery after a successful interactive credential replacement."""
        self._gate.reset_recovery()

    def close(self) -> None:
        self._gate.close()

    def reconfigure(self, limits: ProviderAdmissionLimits) -> None:
        """Update limits without resetting occupancy, history, or recovery.

        Executions already started keep the attempt budget they began with.
        """
        self._max_attempts = limits.max_attempts
        self._gate.capacity.reconfigure(limits)


class _RecoveryGate:
    """Coordinate one credential's recovery and reserve shared provider capacity."""

    def __init__(
        self,
        provider_name: str,
        capacity: ProviderCapacityLimiter,
        timing: RecoveryTiming,
    ) -> None:
        self.provider_name = provider_name
        self.capacity = capacity
        self._timing = timing
        self._changed = asyncio.Event()
        self._expiry_timer: asyncio.TimerHandle | None = None
        self._expiry_deadline: float | None = None
        self._closed = False
        self._episodes: dict[str | None, _RecoveryEpisode] = {}
        self._next_generation = 1
        self._recovery_epoch = 0

    @property
    def recovery_epoch(self) -> int:
        """Epoch bumped whenever stale recovery is discarded."""
        return self._recovery_epoch

    async def acquire(self, execution: ProviderExecution) -> _GatePermit:
        """Only consume capacity for a permit that is still current."""
        while True:
            permit = await self._wait_for_gate(execution)
            try:
                if await self.capacity.acquire(
                    partial(self._permit_is_current, execution, permit)
                ):
                    return permit
            except BaseException:
                await self.abandon_probe(execution, permit)
                raise
            await self.abandon_probe(execution, permit)

    async def _wait_for_gate(self, execution: ProviderExecution) -> _GatePermit:
        logged_episode: _RecoveryEpisode | None = None
        while True:
            self._maintain_idle_episodes()
            if self._closed:
                raise RuntimeError("provider admission controller is closed")
            if (terminal_error := execution.terminal_failure) is not None:
                raise terminal_error
            if not execution.can_attempt:
                raise RuntimeError("provider execution is terminal or exhausted")
            changed = self._changed
            episode = self._episodes.get(execution.model)
            if episode is None:
                return _GatePermit(
                    generation=None, probe=False, recovery_epoch=self._recovery_epoch
                )
            if episode.terminal_until is not None:
                failure = episode.failure()
                execution.fail(failure)
                raise failure

            if episode.leader is None:
                episode.leader = execution
                episode.waiters.discard(execution)
                self._maintain_idle_episodes()
            if episode.leader is execution and not episode.probe_active:
                delay = max(0.0, episode.ready_at - time.monotonic())
                if delay > 0 and logged_episode is not episode:
                    logged_episode = episode
                    _log_recovery(
                        "Provider {} recovery active, waiting {:.1f}s for one probe",
                        self.provider_name,
                        delay,
                    )
                try:
                    if delay > 0:
                        async with asyncio.timeout(delay):
                            await changed.wait()
                except TimeoutError:
                    pass
                except asyncio.CancelledError:
                    if (
                        self._episodes.get(execution.model) is episode
                        and episode.leader is execution
                        and not episode.probe_active
                    ):
                        episode.leader = None
                        self._notify_recovery_waiters()
                    raise
                # A notification can arrive before the original probe deadline.
                if (
                    self._episodes.get(execution.model) is episode
                    and episode.leader is execution
                    and episode.terminal_until is None
                    and not episode.probe_active
                    and execution.can_attempt
                    and episode.ready_at <= time.monotonic()
                ):
                    episode.probe_active = True
                    return self._probe_permit(execution, episode)
                continue

            if episode.leader is not execution:
                episode.waiters.add(execution)
            try:
                await changed.wait()
            except asyncio.CancelledError:
                if self._episodes.get(execution.model) is episode:
                    episode.waiters.discard(execution)
                    self._notify_recovery_waiters()
                raise

    def _probe_permit(
        self,
        execution: ProviderExecution,
        episode: _RecoveryEpisode,
    ) -> _GatePermit:
        trace_event(
            stage="provider",
            event="provider.recovery.probe",
            source="provider",
            provider=self.provider_name,
            request_id=execution.request_id,
            model=execution.model,
            generation=episode.generation,
            attempt=execution.attempts_started + 1,
            max_attempts=execution.max_attempts,
        )
        return _GatePermit(
            generation=episode.generation,
            probe=True,
            recovery_epoch=self._recovery_epoch,
        )

    def _permit_is_current(
        self,
        execution: ProviderExecution,
        permit: _GatePermit,
    ) -> bool:
        if self._closed or not execution.can_attempt:
            return False
        episode = self._episodes.get(execution.model)
        if not permit.probe:
            return episode is None
        return (
            episode is not None
            and episode.generation == permit.generation
            and episode.terminal_until is None
            and episode.leader is execution
            and episode.probe_active
        )

    def finish_probe(
        self,
        execution: ProviderExecution,
        permit: _GatePermit,
        *,
        outcome: Literal["success", "rejected"],
    ) -> None:
        if self._matching_probe(execution, permit) is None:
            return
        del self._episodes[execution.model]
        self._notify_recovery_waiters()
        trace_event(
            stage="provider",
            event="provider.recovery.closed",
            source="provider",
            provider=self.provider_name,
            request_id=execution.request_id,
            model=execution.model,
            generation=permit.generation,
            attempt=execution.attempts_started,
            outcome=outcome,
        )

    def correct_probe(
        self,
        execution: ProviderExecution,
        permit: _GatePermit,
    ) -> None:
        episode = self._matching_probe(execution, permit)
        if episode is None:
            return
        episode.probe_active = False
        episode.ready_at = time.monotonic()
        self._notify_recovery_waiters()

    async def abandon_probe(
        self,
        execution: ProviderExecution,
        permit: _GatePermit,
    ) -> None:
        episode = self._matching_probe(execution, permit)
        if episode is None:
            return
        episode.leader = None
        episode.probe_active = False
        episode.ready_at = time.monotonic()
        self._notify_recovery_waiters()

    def retryable_failure(
        self,
        execution: ProviderExecution,
        permit: _GatePermit,
        *,
        error: Exception,
        status: int | None,
    ) -> None:
        """Apply what recovery policy decides about one retryable failure."""
        # A 429 for a token resolved before a reconnect must not open recovery
        # for the new account; a failure of a current-epoch token still cools down.
        epoch = execution.resolved_recovery_epoch
        if epoch is None:
            epoch = permit.recovery_epoch
        if epoch != self._recovery_epoch:
            return
        self._maintain_idle_episodes()
        episode = self._episodes.get(execution.model)
        probing = self._matching_probe(execution, permit) is not None
        now = time.monotonic()
        transition = on_failure(
            FailedAttempt(
                attempt=execution.tries_used,
                can_retry=execution.can_attempt,
                retry_after=retry_after_seconds(
                    _retry_after_header(error), now=datetime.now(UTC)
                ),
            ),
            None
            if episode is None
            else EpisodeView(
                terminal_until=episode.terminal_until,
                reports_cooldown=episode.reports_cooldown,
                probing=probing,
                leader_idle=episode.leader is not None
                and not episode.leader.has_active_attempt,
            ),
            now=now,
            timing=self._timing,
            noise=random.uniform(0, self._timing.jitter),
        )
        label = self._failure_label(status, error)
        match transition:
            case FailFromEpisode():
                assert episode is not None
                execution.fail(episode.failure())
            case StartCooldown():
                self._start_cooldown(execution, episode, error, transition, now)
            case OpenEpisode(ready_at=ready_at, delay=delay):
                _ = self._start_recovery_episode(
                    model=execution.model,
                    leader=execution,
                    ready_at=ready_at,
                    last_error=error,
                )
                self._notify_recovery_waiters()
                self._trace_retry_scheduled(execution, label, status, error, delay)
            case RearmProbe(ready_at=ready_at, delay=delay):
                assert episode is not None
                episode.last_error = error
                episode.probe_active = False
                episode.ready_at = ready_at
                self._notify_recovery_waiters()
                self._trace_retry_scheduled(execution, label, status, error, delay)
            case Wait():
                assert episode is not None
                episode.waiters.add(execution)
                self._notify_recovery_waiters()
                trace_event(
                    stage="provider",
                    event="provider.retry.coalesced",
                    source="provider",
                    provider=self.provider_name,
                    request_id=execution.request_id,
                    model=execution.model,
                    status_code=status,
                    exc_type=type(error).__name__,
                    attempt=execution.attempts_started,
                    max_attempts=execution.max_attempts,
                )
            case Exhaust(until=until, open_episode=open_episode):
                if open_episode:
                    episode = self._start_recovery_episode(
                        model=execution.model,
                        leader=None,
                        ready_at=now,
                        last_error=error,
                        request_id=execution.request_id,
                    )
                assert episode is not None
                self._finish_recovery_episode(episode, error, until)
                self._trace_retry_exhausted(
                    execution, label, status, error, episode_exhausted=True
                )
            case GiveUp():
                self._trace_retry_exhausted(
                    execution, label, status, error, episode_exhausted=False
                )

    def _start_cooldown(
        self,
        execution: ProviderExecution,
        episode: _RecoveryEpisode | None,
        error: Exception,
        cooldown: StartCooldown,
        now: float,
    ) -> None:
        if cooldown.open_episode:
            episode = self._start_recovery_episode(
                model=execution.model,
                leader=None,
                ready_at=now,
                last_error=error,
                request_id=execution.request_id,
            )
        assert episode is not None
        if cooldown.keep_episode_error:
            error = episode.last_error
        if cooldown.fail_idle_leader:
            assert episode.leader is not None
            episode.waiters.add(episode.leader)
        self._finish_recovery_episode(
            episode, error, cooldown.until, reports_cooldown=True
        )
        execution.fail(episode.failure())
        _log_recovery(
            "Provider {} model {} deferred for {:.1f}s after Retry-After",
            self.provider_name,
            execution.model,
            cooldown.until - now,
        )
        trace_event(
            stage="provider",
            event="provider.recovery.cooldown",
            source="provider",
            provider=self.provider_name,
            request_id=execution.request_id,
            model=execution.model,
            generation=episode.generation,
            delay_s=round(cooldown.until - now, 3),
        )

    def _trace_retry_scheduled(
        self,
        execution: ProviderExecution,
        label: str,
        status: int | None,
        error: Exception,
        delay: float,
    ) -> None:
        _log_recovery(
            "{}, attempt {}/{} failed; one provider recovery probe in {:.1f}s",
            label,
            execution.tries_used,
            execution.max_attempts,
            delay,
        )
        trace_event(
            stage="provider",
            event="provider.retry.scheduled",
            source="provider",
            provider=self.provider_name,
            request_id=execution.request_id,
            model=execution.model,
            status_code=status,
            exc_type=type(error).__name__,
            attempt=execution.attempts_started,
            max_attempts=execution.max_attempts,
            delay_s=round(delay, 3),
            coordinated=True,
        )

    def _trace_retry_exhausted(
        self,
        execution: ProviderExecution,
        label: str,
        status: int | None,
        error: Exception,
        *,
        episode_exhausted: bool,
    ) -> None:
        _log_recovery(
            "{} retry exhausted (attempts={})",
            label,
            execution.tries_used,
        )
        trace_event(
            stage="provider",
            event="provider.retry.exhausted",
            source="provider",
            provider=self.provider_name,
            request_id=execution.request_id,
            model=execution.model,
            status_code=status,
            exc_type=type(error).__name__,
            attempts=execution.attempts_started,
            episode_exhausted=episode_exhausted,
        )

    def _finish_recovery_episode(
        self,
        episode: _RecoveryEpisode,
        error: Exception,
        deadline: float,
        *,
        reports_cooldown: bool = False,
    ) -> None:
        episode.last_error = error
        episode.leader = None
        episode.probe_active = False
        episode.terminal_until = deadline
        episode.reports_cooldown = reports_cooldown
        waiters = tuple(episode.waiters)
        episode.waiters.clear()
        for waiter in waiters:
            waiter.fail(episode.failure())
        self._notify_recovery_waiters()

    def _start_recovery_episode(
        self,
        *,
        model: str | None,
        leader: ProviderExecution | None,
        ready_at: float,
        last_error: Exception,
        request_id: str | None = None,
    ) -> _RecoveryEpisode:
        episode = _RecoveryEpisode(
            generation=self._next_generation,
            leader=leader,
            ready_at=ready_at,
            last_error=last_error,
        )
        self._next_generation += 1
        self._episodes[model] = episode
        trace_event(
            stage="provider",
            event="provider.recovery.opened",
            source="provider",
            provider=self.provider_name,
            request_id=(leader.request_id if leader is not None else request_id),
            model=model,
            generation=episode.generation,
        )
        return episode

    def _matching_probe(
        self,
        execution: ProviderExecution,
        permit: _GatePermit,
    ) -> _RecoveryEpisode | None:
        if not permit.probe:
            return None
        episode = self._episodes.get(execution.model)
        if (
            episode is None
            or episode.generation != permit.generation
            or episode.leader is not execution
            or not episode.probe_active
        ):
            return None
        return episode

    def detach(self, execution: ProviderExecution) -> None:
        episode = self._episodes.get(execution.model)
        if episode is not None:
            episode.waiters.discard(execution)
            if episode.leader is execution and (
                not episode.probe_active or not execution.has_active_attempt
            ):
                episode.leader = None
                episode.probe_active = False
        self._notify_recovery_waiters()

    def _maintain_idle_episodes(self) -> None:
        """Expire idle state and schedule one context-free maintenance callback."""
        if self._closed:
            return
        now = time.monotonic()
        deadline = None
        removed = False
        for model, episode in tuple(self._episodes.items()):
            if (
                episode.leader is not None
                or len(episode.waiters) > 0
                or episode.probe_active
            ):
                continue
            expires_at = (
                episode.terminal_until
                if episode.terminal_until is not None
                else episode.ready_at
            )
            if expires_at <= now:
                del self._episodes[model]
                removed = True
            elif deadline is None or expires_at < deadline:
                deadline = expires_at
        if deadline != self._expiry_deadline:
            if self._expiry_timer is not None:
                self._expiry_timer.cancel()
            self._expiry_timer = None
            self._expiry_deadline = deadline
            if deadline is not None:
                self._expiry_timer = asyncio.get_running_loop().call_later(
                    max(0.0, deadline - time.monotonic()),
                    self._expire_idle_episodes,
                    context=Context(),
                )
        if removed:
            self._wake_recovery_waiters()

    def _expire_idle_episodes(self) -> None:
        if self._expiry_timer is not None:
            self._expiry_timer.cancel()
        self._expiry_timer = None
        self._expiry_deadline = None
        self._maintain_idle_episodes()

    def reset_recovery(self) -> None:
        """Discard stale recovery after a successful interactive credential replacement."""
        # Bumping the epoch marks every token resolved before this point stale.
        self._recovery_epoch += 1
        self._episodes.clear()
        self._notify_recovery_waiters()

    def close(self) -> None:
        """Release recovery state after the controller's runtimes have drained."""
        self._closed = True
        if self._expiry_timer is not None:
            self._expiry_timer.cancel()
        self._expiry_timer = None
        self._expiry_deadline = None
        self._episodes.clear()
        self._wake_recovery_waiters()

    def _notify_recovery_waiters(self) -> None:
        self._maintain_idle_episodes()
        self._wake_recovery_waiters()

    def _wake_recovery_waiters(self) -> None:
        changed = self._changed
        self._changed = asyncio.Event()
        changed.set()
        self.capacity.wake_waiters()

    @staticmethod
    def _failure_label(status: int | None, error: Exception) -> str:
        if status == 429:
            return "Rate limited (429)"
        if status is not None:
            return f"Upstream server error ({status})"
        return f"Provider transient error ({type(error).__name__})"


def _retry_after_header(error: Exception) -> object:
    response = getattr(error, "response", None)
    headers: object = getattr(response, "headers", None)
    return headers.get("retry-after") if is_wire_mapping(headers) else None
