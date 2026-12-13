"""How long a model waits before its next recovery probe."""

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class RecoveryTiming:
    """Exponential backoff bounds, plus the most jitter one delay may add."""

    base_delay: float
    max_delay: float
    jitter: float

    def __post_init__(self) -> None:
        if self.base_delay < 0:
            raise ValueError("base_delay must be >= 0")
        if self.max_delay < self.base_delay:
            raise ValueError("max_delay must be >= base_delay")
        if self.jitter < 0:
            raise ValueError("jitter must be >= 0")


def retry_delay(
    attempt: int,
    retry_after: float | None,
    timing: RecoveryTiming,
    *,
    noise: float,
) -> float:
    """Back off from attempt ``attempt``; a Retry-After hint can only lengthen it.

    ``noise`` is the caller's jitter draw, between 0 and ``timing.jitter``.
    """
    exponent = max(0, attempt - 1)
    backoff = min(timing.base_delay * (2.0**exponent), timing.max_delay)
    return max(backoff + noise, retry_after or 0.0)


def retry_after_seconds(value: object, *, now: datetime) -> float | None:
    """Read a Retry-After header as seconds from ``now``, or None if unusable.

    Accepts delta-seconds or an HTTP date; a date without a zone is UTC.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    stripped = value.strip()
    try:
        seconds = float(stripped)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(stripped)
        except TypeError, ValueError, OverflowError:
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        seconds = (retry_at - now).total_seconds()
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


def retry_after_from_response(
    headers: dict[str, str] | None,
    body: dict[str, object] | None,
    *,
    now: datetime,
) -> float | None:
    """Extract a retry delay in seconds from response headers or error body.

    Checks, in priority order:
    1. Standard ``Retry-After`` header (case-insensitive).
    2. JSON body ``resets_in_seconds`` or ``resets_at`` (top-level or under ``error``).
    3. Codex rate-limit headers for exhausted windows (``used-percent >= 100``).
    """
    if isinstance(headers, dict):
        for key, value in headers.items():
            if key.lower() == "retry-after":
                parsed = retry_after_seconds(value, now=now)
                if parsed is not None:
                    return parsed
                break

    body_wait = _body_reset_seconds(body, now=now)
    if body_wait is not None:
        return body_wait

    if isinstance(headers, dict):
        return _codex_header_reset_seconds(headers, now=now)
    return None


def has_retry_after_hint(
    headers: dict[str, str] | None,
    body: dict[str, object] | None,
) -> bool:
    """Return whether response headers or body carry a parseable reset delay."""
    return retry_after_from_response(headers, body, now=_EPOCH) is not None


def _parse_finite_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        parsed = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = float(stripped)
        except ValueError:
            return None
    else:
        return None
    return parsed if math.isfinite(parsed) else None


def _iter_body_dicts(body: object) -> tuple[dict[str, object], ...]:
    if not isinstance(body, dict):
        return ()
    nested = body.get("error")
    if isinstance(nested, dict):
        return (body, nested)
    return (body,)


def _body_reset_seconds(body: object, *, now: datetime) -> float | None:
    mappings = _iter_body_dicts(body)
    for mapping in mappings:
        seconds = _parse_finite_float(mapping.get("resets_in_seconds"))
        if seconds is not None:
            return max(0.0, seconds)
    now_epoch = now.timestamp()
    for mapping in mappings:
        reset_at = _parse_finite_float(mapping.get("resets_at"))
        if reset_at is not None and reset_at > 0:
            return max(0.0, reset_at - now_epoch)
    return None


def _codex_header_reset_seconds(
    headers: dict[str, str],
    *,
    now: datetime,
) -> float | None:
    lowered = {key.lower(): value for key, value in headers.items()}

    prefixes = ["x-codex"]
    active_limit = lowered.get("x-codex-active-limit")
    if isinstance(active_limit, str) and active_limit.strip():
        normalized = active_limit.strip().lower().replace("_", "-")
        candidate_prefix = f"x-{normalized}"
        if candidate_prefix not in prefixes:
            prefixes.append(candidate_prefix)

    now_epoch = now.timestamp()
    waits: list[float] = []
    for prefix in prefixes:
        for window in ("primary", "secondary"):
            used_percent = _parse_finite_float(
                lowered.get(f"{prefix}-{window}-used-percent")
            )
            if used_percent is None or used_percent < 100.0:
                continue
            reset_after = _parse_finite_float(
                lowered.get(f"{prefix}-{window}-reset-after-seconds")
            )
            if reset_after is not None:
                waits.append(max(0.0, reset_after))
                continue
            reset_at = _parse_finite_float(lowered.get(f"{prefix}-{window}-reset-at"))
            if reset_at is not None and reset_at > 0:
                waits.append(max(0.0, reset_at - now_epoch))
    return max(waits) if waits else None
