"""Deterministic application and readiness errors."""

from collections.abc import Iterable
from typing import ClassVar

from free_claude_code.core.failures import FailureKind


class ApplicationError(Exception):
    """Base for request/readiness failures, not finalized upstream failures."""

    kind: ClassVar[FailureKind]
    status_code: ClassVar[int]

    def __init__(self, message: str, *, error_code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code


class InvalidRequestError(ApplicationError):
    """The accepted request cannot be executed deterministically."""

    kind = FailureKind.INVALID_REQUEST
    status_code = 400


class UnknownProviderError(InvalidRequestError):
    """The configured provider identifier is not registered."""

    @classmethod
    def for_provider(
        cls, provider_id: str, supported_provider_ids: Iterable[str]
    ) -> UnknownProviderError:
        supported = "', '".join(supported_provider_ids)
        return cls(f"Unknown provider_type: '{provider_id}'. Supported: '{supported}'")


class ApplicationUnavailableError(ApplicationError):
    """The application cannot currently provide a request runtime."""

    kind = FailureKind.UNAVAILABLE
    status_code = 503
