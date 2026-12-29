"""Neutral SSE parsing for streamed provider and client responses."""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass

from free_claude_code.core.json_types import JsonObject, load_json_value


@dataclass(frozen=True, slots=True)
class SSEEvent:
    event: str
    data: JsonObject
    raw: str


def parse_sse_lines(
    lines: Iterable[str], *, event_names: frozenset[str] | None = None
) -> list[SSEEvent]:
    """Decode selected named events and all unnamed events when a filter is supplied."""
    events: list[SSEEvent] = []
    current_event = ""
    data_parts: list[str] = []
    raw_parts: list[str] = []

    for line in lines:
        stripped = line.rstrip("\r\n")
        if stripped == "":
            _append_event(events, current_event, data_parts, raw_parts, event_names)
            current_event = ""
            data_parts = []
            raw_parts = []
            continue
        raw_parts.append(stripped)
        if stripped.startswith("event:"):
            current_event = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("data:"):
            data_parts.append(stripped.split(":", 1)[1].strip())

    _append_event(events, current_event, data_parts, raw_parts, event_names)
    return events


def parse_sse_text(
    text: str, *, event_names: frozenset[str] | None = None
) -> list[SSEEvent]:
    # SSE uses CR/LF framing; Unicode line separators can occur inside JSON text.
    return parse_sse_lines(re.split(r"\r\n|\r|\n", text), event_names=event_names)


def _append_event(
    events: list[SSEEvent],
    current_event: str,
    data_parts: list[str],
    raw_parts: list[str],
    event_names: frozenset[str] | None,
) -> None:
    if current_event == "" and len(data_parts) == 0:
        return
    if (
        event_names is not None
        and current_event != ""
        and current_event not in event_names
    ):
        return
    data_text = "\n".join(data_parts)
    data: JsonObject
    try:
        parsed = load_json_value(data_text) if data_text != "" else {}
        data = parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        data = {"raw": data_text}
    events.append(SSEEvent(current_event, data, "\n".join(raw_parts)))
