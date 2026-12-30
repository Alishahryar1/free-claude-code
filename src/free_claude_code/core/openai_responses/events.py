"""OpenAI Responses SSE event formatting."""

import json
import re
from collections.abc import Mapping
from copy import deepcopy

import simplejson

from free_claude_code.core.diagnostics import safe_exception_message
from free_claude_code.core.failures import find_execution_failure
from free_claude_code.core.json_types import (
    DecimalJsonValue,
    JsonObject,
    JsonValue,
    json_index,
    load_json_value,
)

from .errors import openai_error_from_failure, openai_error_payload

OPENAI_RESPONSES_SSE_HEADERS: dict[str, str] = {
    "X-Accel-Buffering": "no",
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
}


def canonical_position(value: JsonValue) -> int | None:
    if value is None:
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if (
        isinstance(value, str)
        and (match := re.fullmatch(r"([+-]?[0-9]+)(?:\.0+)?", value)) is not None
    ):
        return int(match[1])
    return None


def responses_event_index(value: JsonValue) -> int:
    """Read a Responses position, treating null like an omitted index."""
    return json_index(canonical_position(value))


def format_response_sse_event(
    event_type: str, data: Mapping[str, DecimalJsonValue]
) -> str:
    """Format one OpenAI Responses SSE event."""

    return f"event: {event_type}\ndata: {simplejson.dumps(data, use_decimal=True)}\n\n"


def committed_response_failure_frame(
    first_chunk: str,
    latest_chunk: str,
    exc: BaseException,
) -> str:
    """Close an already-public Responses lifecycle after a boundary failure."""

    failure = find_execution_failure(exc)
    if (
        failure is not None
        and failure.stream_context is not None
        and failure.stream_context.responses_failure_payload is not None
    ):
        return format_response_sse_event(
            "response.failed", failure.stream_context.responses_failure_payload
        )
    created = _response_event_payload(first_chunk)
    response_value = created.get("response") if created is not None else None
    if not isinstance(response_value, Mapping) or not isinstance(
        response_value.get("id"), str
    ):
        raise exc

    response = deepcopy(dict(response_value))
    if failure is not None:
        error = openai_error_from_failure(failure)
    else:
        error = openai_error_payload(
            message=safe_exception_message(exc),
            error_type="api_error",
        )["error"]
    response["status"] = "failed"
    response["error"] = error

    latest = _response_event_payload(latest_chunk)
    sequence_number = latest.get("sequence_number") if latest is not None else None
    next_sequence_number = (
        sequence_number + 1
        if isinstance(sequence_number, int) and not isinstance(sequence_number, bool)
        else 1
    )
    return format_response_sse_event(
        "response.failed",
        {
            "type": "response.failed",
            "sequence_number": next_sequence_number,
            "response": response,
        },
    )


def _response_event_payload(chunk: str) -> JsonObject | None:
    for line in reversed(chunk.splitlines()):
        if not line.startswith("data:"):
            continue
        try:
            raw = load_json_value(line.removeprefix("data:").lstrip())
        except json.JSONDecodeError:
            continue
        if isinstance(raw, dict):
            return raw
    return None
