"""HTTP helpers for live smoke requests."""

import uuid
from collections.abc import Mapping

import httpx

from free_claude_code.core.anthropic.sse import SSEEvent, parse_sse_lines
from free_claude_code.core.json_types import JsonObject, JsonValue

from .config import SmokeConfig, auth_headers, redacted
from .server import RunningServer


def conversation_headers(
    headers: dict[str, str] | None = None, *, session_id: str | None = None
) -> dict[str, str]:
    """Identify a smoke conversation while preserving explicit caller headers."""
    result = httpx.Headers(auth_headers() if headers is None else headers)
    _ = result.setdefault("user-agent", "fcc-smoke/1.0")
    _ = result.setdefault(
        "x-opencode-session",
        session_id if session_id not in (None, "") else str(uuid.uuid4()),
    )
    return dict(result)


def message_payload(
    text: str,
    *,
    model: str = "claude-3-5-sonnet-20241022",
    max_tokens: int = 128,
    extra: JsonObject | None = None,
) -> JsonObject:
    payload: JsonObject = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": text}],
    }
    if extra is not None and len(extra) > 0:
        payload.update(extra)
    return payload


def post_json(
    server: RunningServer,
    path: str,
    payload: JsonObject,
    config: SmokeConfig,
    *,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    request_headers = conversation_headers(headers)
    response = httpx.post(
        f"{server.base_url}{path}",
        headers=request_headers,
        json=payload,
        timeout=config.timeout_s,
    )
    return response


def collect_message_stream(
    server: RunningServer,
    payload: Mapping[str, JsonValue],
    config: SmokeConfig,
    *,
    headers: dict[str, str] | None = None,
) -> list[SSEEvent]:
    request_headers = conversation_headers(headers)
    stream_payload = {**payload, "stream": True}
    with httpx.stream(
        "POST",
        f"{server.base_url}/v1/messages",
        headers=request_headers,
        json=stream_payload,
        timeout=config.timeout_s,
    ) as response:
        if response.status_code != 200:
            body = response.read().decode("utf-8", errors="replace")
            raise AssertionError(
                f"stream request failed: HTTP {response.status_code} "
                f"{redacted(body[:1000])}"
            )
        return parse_sse_lines(response.iter_lines())
