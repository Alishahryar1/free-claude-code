"""Read structured client events and FCC server logs from smoke tests."""

import json
import re

from free_claude_code.core.json_types import JsonObject, JsonValue


def json_object_lines(text: str) -> list[JsonObject]:
    objects: list[JsonObject] = []
    for line in text.splitlines():
        if line.strip() == "":
            continue
        try:
            value: JsonValue = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            objects.append(value)
    return objects


def access_request_count(text: str, method: str, path: str) -> int:
    request = re.compile(
        rf' - "{re.escape(method)} {re.escape(path)} HTTP/\d(?:\.\d)?" \d{{3}}$'
    )
    return sum(
        1
        for row in json_object_lines(text)
        if isinstance(record := row.get("record"), dict)
        and isinstance(message := record.get("message"), str)
        and request.search(message) is not None
    )


def trace_log_events(text: str) -> list[JsonObject]:
    events: list[JsonObject] = []
    for row in json_object_lines(text):
        record = row.get("record")
        if not isinstance(record, dict):
            continue
        extra = record.get("extra")
        if not isinstance(extra, dict):
            continue
        payload = extra.get("trace_payload")
        if isinstance(payload, dict):
            events.append(payload)
    return events
