"""Provider admission and recovery scenarios."""

import asyncio
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import Context
from dataclasses import dataclass
from functools import partial
from unittest.mock import patch

import httpx

from free_claude_code.config.constants import PROVIDER_MAX_ATTEMPTS_DEFAULT
from free_claude_code.core.trace import TraceFields
from free_claude_code.providers.admission import (
    ProviderAdmission,
    ProviderAdmissionController,
    ProviderAttempt,
    ProviderExecution,
    ProviderOperationKind,
)
from tests.wire_payload import string_payload


@dataclass
class RecoveryClock:
    now: float = 100.0

    def monotonic(self) -> float:
        return self.now


@dataclass(frozen=True)
class ScheduledTimer:
    handle: asyncio.TimerHandle
    fire: Callable[[], None]


@contextmanager
def capture_timers() -> Generator[list[ScheduledTimer]]:
    """Observe timers scheduled during an admission transition on the real loop."""
    loop = asyncio.get_running_loop()
    call_later = loop.call_later
    timers: list[ScheduledTimer] = []

    def schedule(
        delay: float,
        callback: Callable[..., None],
        *args: object,
        context: Context | None = None,
    ) -> asyncio.TimerHandle:
        handle = call_later(delay, callback, *args, context=context)
        timers.append(ScheduledTimer(handle, partial(callback, *args)))
        return handle

    with patch.object(loop, "call_later", schedule):
        yield timers


@dataclass(frozen=True)
class ClientBinding:
    controller: ProviderAdmissionController
    admission: ProviderAdmission


@contextmanager
def capture_bindings(provider_id: str | None = None) -> Generator[list[ClientBinding]]:
    """Record real credential bindings when the runtime assembles its clients."""
    bindings: list[ClientBinding] = []
    for_key = ProviderAdmissionController.for_key

    def bind(
        controller: ProviderAdmissionController, api_key_number: int
    ) -> ProviderAdmission:
        admission = for_key(controller, api_key_number)
        if provider_id is None or controller.provider_name == provider_id:
            bindings.append(ClientBinding(controller, admission))
        return admission

    with patch.object(ProviderAdmissionController, "for_key", bind):
        yield bindings


def admission_controller(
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


def http_status_error(
    status: int,
    *,
    retry_after: str | None = None,
) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://provider.test/chat/completions")
    headers = {"retry-after": retry_after} if retry_after is not None else None
    response = httpx.Response(status, request=request, headers=headers)
    return httpx.HTTPStatusError(
        f"upstream returned {status}",
        request=request,
        response=response,
    )


async def open_generation_attempt(execution: ProviderExecution) -> ProviderAttempt:
    return await execution.open_attempt(ProviderOperationKind.GENERATION)


def trace_events(traces: list[TraceFields], name: str) -> list[TraceFields]:
    return [payload for payload in traces if payload["event"] == name]


def attempt_outcomes(traces: list[TraceFields]) -> list[tuple[str, str]]:
    return [
        (string_payload(payload["operation_kind"]), string_payload(payload["outcome"]))
        for payload in trace_events(traces, "provider.attempt.resolved")
    ]


async def assert_single_slot_available(controller: ProviderAdmissionController) -> None:
    """A fresh call must be able to use the controller's only slot."""
    async with asyncio.timeout(2):
        await controller.start_execution(model="other").run_call(
            lambda: asyncio.sleep(0),
            operation_kind=ProviderOperationKind.MODEL_DISCOVERY,
        )
