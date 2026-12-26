"""Request-scoped diagnostic fields shared by routing and HTTP delivery."""

from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime

from .failures import find_execution_failure
from .json_types import JsonObject


@dataclass(slots=True)
class LastFallback:
    """The newest model fallback that answered, kept only in memory for Admin."""

    snapshot: JsonObject | None = None


@dataclass
class RequestOutcome:
    """Mutable fields shared with the request's response and cleanup tasks."""

    provider_id: str | None = None
    model: str | None = None
    failure_reason: str | None = None
    last_fallback: LastFallback | None = None
    pending_fallback: JsonObject | None = None


current_request_outcome: ContextVar[RequestOutcome | None] = ContextVar(
    "request_outcome", default=None
)


def record_request_route(provider_id: str, model: str) -> None:
    outcome = current_request_outcome.get()
    if outcome is not None:
        outcome.provider_id = provider_id
        outcome.model = model


def record_request_fallback(
    *,
    request_id: str,
    from_model: str,
    from_key_number: int,
    to_model: str,
    to_key_number: int,
    answered: bool,
) -> None:
    """Record a fallback; keys are named by position, never value.

    Until it has ``answered`` the client, it waits for the request to succeed.
    """
    outcome = current_request_outcome.get()
    if outcome is not None:
        outcome.pending_fallback = {
            "from": {"model": from_model, "api_key_number": from_key_number},
            "to": {"model": to_model, "api_key_number": to_key_number},
            "request_id": request_id,
        }
        if answered:
            publish_pending_fallback(outcome)


def publish_pending_fallback(outcome: RequestOutcome) -> None:
    if outcome.last_fallback is not None and outcome.pending_fallback is not None:
        # Stamped here, so a late publication never shows an earlier time.
        outcome.last_fallback.snapshot = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            **outcome.pending_fallback,
        }
        outcome.pending_fallback = None


def record_request_failure(reason: str) -> None:
    outcome = current_request_outcome.get()
    if outcome is not None and outcome.failure_reason is None:
        outcome.failure_reason = reason


def record_request_exception(error: BaseException) -> None:
    failure = find_execution_failure(error)
    record_request_failure(
        failure.kind.value if failure is not None else type(error).__name__
    )
