"""Request-scoped diagnostic fields shared by routing and HTTP delivery."""

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field

from .failures import find_execution_failure


@dataclass
class RequestOutcome:
    """Mutable fields shared with the request's response and cleanup tasks."""

    provider_id: str | None = None
    model: str | None = None
    failure_reason: str | None = None
    on_route: Callable[[str, str], None] | None = field(default=None, repr=False)
    on_failure: Callable[[str], None] | None = field(default=None, repr=False)
    on_state: Callable[[str], None] | None = field(default=None, repr=False)


current_request_outcome: ContextVar[RequestOutcome | None] = ContextVar(
    "request_outcome", default=None
)


def record_request_route(provider_id: str, model: str) -> None:
    outcome = current_request_outcome.get()
    if outcome is not None:
        outcome.provider_id = provider_id
        outcome.model = model
        if outcome.on_route is not None:
            outcome.on_route(provider_id, model)


def record_request_state(state: str) -> None:
    outcome = current_request_outcome.get()
    if outcome is not None and outcome.on_state is not None:
        outcome.on_state(state)


def record_request_failure(reason: str) -> None:
    outcome = current_request_outcome.get()
    if outcome is not None and outcome.failure_reason is None:
        outcome.failure_reason = reason
        if outcome.on_failure is not None:
            outcome.on_failure(reason)


def record_request_exception(error: BaseException) -> None:
    failure = find_execution_failure(error)
    record_request_failure(
        failure.kind.value if failure is not None else type(error).__name__
    )
