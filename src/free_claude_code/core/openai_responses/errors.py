"""Errors and error envelopes for OpenAI Responses compatibility."""

from free_claude_code.core.diagnostics import redact_sensitive_error_text
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.json_types import JsonObject

_FAILURE_ERROR_TYPES = {
    FailureKind.INVALID_REQUEST: "invalid_request_error",
    FailureKind.CONTEXT_WINDOW_EXCEEDED: "invalid_request_error",
    FailureKind.AUTHENTICATION: "authentication_error",
    FailureKind.PERMISSION: "permission_error",
    FailureKind.RATE_LIMIT: "rate_limit_error",
    FailureKind.OVERLOADED: "overloaded_error",
    FailureKind.TIMEOUT: "api_error",
    FailureKind.UPSTREAM: "api_error",
    FailureKind.UNAVAILABLE: "api_error",
}


class ResponsesConversionError(ValueError):
    """Raised when a Responses request cannot be converted deterministically."""


def openai_error_type_for_failure(
    failure: FailureKind | ExecutionFailure,
) -> str:
    """Map neutral failure semantics to an OpenAI-compatible error type."""
    if isinstance(failure, ExecutionFailure):
        if failure.kind == FailureKind.PERMISSION and failure.status_code == 402:
            return "billing_error"
        if failure.kind == FailureKind.INVALID_REQUEST:
            if failure.status_code == 404:
                return "not_found_error"
            if failure.status_code == 413:
                return "request_too_large"
        if failure.kind == FailureKind.TIMEOUT and failure.status_code == 504:
            return "timeout_error"
        kind = failure.kind
    else:
        kind = failure
    return _FAILURE_ERROR_TYPES[kind]


def openai_error_payload(
    *,
    message: str,
    error_type: str,
    code: str | None = None,
) -> JsonObject:
    """Return an OpenAI-compatible error envelope."""

    return {"error": _openai_error(message=message, error_type=error_type, code=code)}


def openai_error_from_failure(failure: ExecutionFailure) -> JsonObject:
    """Return the inner OpenAI error object for a canonical failure."""
    return _openai_error(
        message=failure.message,
        error_type=openai_error_type_for_failure(failure),
        code=(
            "context_length_exceeded"
            if failure.kind is FailureKind.CONTEXT_WINDOW_EXCEEDED
            else None
        ),
    )


def _openai_error(*, message: str, error_type: str, code: str | None) -> JsonObject:
    return {
        "message": redact_sensitive_error_text(message),
        "type": error_type,
        "param": None,
        "code": code,
    }


def openai_failure_payload(failure: ExecutionFailure) -> JsonObject:
    """Return an OpenAI-compatible envelope for a canonical failure."""
    return {"error": openai_error_from_failure(failure)}
