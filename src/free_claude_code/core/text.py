"""Fallbacks for optional text across request and response boundaries."""


def text_or[T](value: str | None, default: T) -> str | T:
    """Treat missing and empty strings alike, preserving whitespace verbatim."""
    return default if value is None or value == "" else value
