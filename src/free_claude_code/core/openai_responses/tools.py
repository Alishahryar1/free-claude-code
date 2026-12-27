"""Tool conversion helpers for the OpenAI Responses adapter."""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from free_claude_code.core.json_types import (
    JsonObject,
    JsonValue,
    is_wire_mapping,
    load_json_value,
)
from free_claude_code.core.text import text_or

from .errors import ResponsesConversionError
from .ids import new_call_id

_MAX_TOOL_NAME_LEN = 64
_NAMESPACE_TOOL_SEPARATOR = "__"
_INVALID_TOOL_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass(frozen=True, slots=True)
class ResponsesToolIdentity:
    kind: Literal["function", "custom"]
    name: str
    namespace: str | None = None


def flatten_responses_tool_name(name: str, *, namespace: str | None = None) -> str:
    """Return a deterministic flat tool name for a Responses tool identity."""

    if namespace in (None, ""):
        return name
    combined = (
        f"{_tool_name_part(namespace)}"
        f"{_NAMESPACE_TOOL_SEPARATOR}"
        f"{_tool_name_part(name)}"
    )
    if len(combined) <= _MAX_TOOL_NAME_LEN:
        return combined
    digest = hashlib.sha1(combined.encode("utf-8")).hexdigest()[:8]
    prefix_len = _MAX_TOOL_NAME_LEN - len(digest) - 1
    return f"{combined[:prefix_len]}_{digest}"


def custom_tool_input_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return _json_dumps(value)


def custom_tool_input_text_from_wrapper(value: object) -> str:
    if is_wire_mapping(value):
        raw_input = value.get("input")
        if isinstance(raw_input, str):
            return raw_input
        if raw_input is not None:
            return custom_tool_input_text(raw_input)
        if len(value) == 0:
            return ""
        return _json_dumps(value)
    return custom_tool_input_text(value)


def custom_tool_input_text_from_arguments(arguments: str) -> str:
    if arguments == "":
        return ""
    try:
        parsed = load_json_value(arguments)
    except json.JSONDecodeError:
        return arguments
    return custom_tool_input_text_from_wrapper(parsed)


def call_id_from_item(item: Mapping[str, JsonValue]) -> str:
    for key in ("call_id", "id"):
        if (value := optional_str(item.get(key))) not in (None, ""):
            return value
    return new_call_id()


def required_str(value: object, field_name: str) -> str:
    if isinstance(value, str) and value != "":
        return value
    raise ResponsesConversionError(
        f"Responses field {field_name} must be a non-empty string"
    )


def optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def custom_tool_description(source: Mapping[str, JsonValue]) -> str | None:
    parts: list[str] = []
    if (description := optional_str(source.get("description"))) not in (None, ""):
        parts.append(description)
    format_value = source.get("format")
    if isinstance(format_value, Mapping):
        format_type = optional_str(format_value.get("type"))
        if format_type == "text":
            parts.append("Custom tool input format: unconstrained text.")
        elif format_type == "grammar":
            syntax = optional_str(format_value.get("syntax"))
            definition = optional_str(format_value.get("definition"))
            guidance = "Custom tool input format: grammar"
            if syntax not in (None, ""):
                guidance = f"{guidance} ({syntax})"
            guidance = (
                f"{guidance}: {definition}"
                if definition not in (None, "")
                else f"{guidance}."
            )
            parts.append(guidance)
        elif format_type not in (None, ""):
            parts.append(f"Custom tool input format: {format_type}.")
        else:
            parts.append(f"Custom tool input format: {_json_dumps(format_value)}")
    return "\n\n".join(parts) if len(parts) > 0 else None


def _tool_name_part(value: str) -> str:
    normalized = _INVALID_TOOL_NAME_CHARS.sub("_", value).strip("_")
    return text_or(normalized, "tool")


def _json_dumps(value: object) -> str:
    try:
        return json.dumps(value)
    except TypeError:
        return str(value)


def custom_tool_input_schema(
    *, description: str | None = "Free-form input for the custom tool."
) -> JsonObject:
    input_property: JsonObject = {"type": "string"}
    if description is not None:
        input_property["description"] = description
    return {
        "type": "object",
        "properties": {"input": input_property},
        "required": ["input"],
    }
