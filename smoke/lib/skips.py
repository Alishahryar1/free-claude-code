"""Skip helpers for expected live-smoke environment gaps."""

import shutil

import httpx
import pytest

from free_claude_code.core.anthropic.sse import SSEEvent
from smoke.lib.outcomes import is_upstream_unavailable_text
from tests.stream_contracts import text_content


def require_claude_cli(command: str) -> str:
    executable = shutil.which(command)
    if executable is None:
        pytest.skip(f"missing_env: Claude CLI not found: {command}")
    return executable


def skip_upstream_unavailable(reason: str) -> None:
    pytest.skip(f"upstream_unavailable: {reason}")


def fail_missing_env(reason: str) -> None:
    pytest.fail(f"missing_env: {reason}")


def skip_if_upstream_unavailable_exception(exc: Exception) -> None:
    if isinstance(
        exc,
        (
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.ReadTimeout,
            httpx.RemoteProtocolError,
            httpx.ProxyError,
        ),
    ):
        skip_upstream_unavailable(f"{type(exc).__name__}: {exc}")
    if is_upstream_unavailable_text(f"{type(exc).__name__}: {exc}"):
        skip_upstream_unavailable(f"{type(exc).__name__}: {exc}")


def skip_if_upstream_unavailable_events(events: list[SSEEvent]) -> None:
    text = text_content(events)
    if is_upstream_unavailable_text(text):
        skip_upstream_unavailable(text[:500])

    for event in events:
        if event.event != "error":
            continue
        error = event.data.get("error")
        message = (
            str(error.get("message", ""))
            if isinstance(error, dict)
            else str(event.data)
        )
        if is_upstream_unavailable_text(message):
            skip_upstream_unavailable(message[:500])
