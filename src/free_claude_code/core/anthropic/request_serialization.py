"""Shared Anthropic request serialization helpers."""

import json
from collections.abc import Mapping

from ..json_types import JsonObject, is_wire_dict, is_wire_list
from .models import MessagesRequest
from .tool_results import document_text

_MESSAGES_REQUEST_FIELDS = (
    "model",
    "messages",
    "system",
    "max_tokens",
    "stop_sequences",
    "stream",
    "temperature",
    "top_p",
    "top_k",
    "metadata",
    "tools",
    "tool_choice",
    "thinking",
    "context_management",
    "output_config",
    "mcp_servers",
    "extra_body",
)


def dump_messages_request(request: MessagesRequest) -> JsonObject:
    """Return JSON-ready public Messages fields without FCC routing state."""
    raw: JsonObject = request.model_dump(exclude_none=True)
    return {
        field: raw[field]
        for field in _MESSAGES_REQUEST_FIELDS
        if field in raw and raw[field] is not None
    }


def serialize_tool_result_content(content: object) -> str:
    """Serialize Anthropic ``tool_result.content`` into provider-safe text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if is_wire_dict(content) and content.get("type") == "document":
        return document_text(content)
    if is_wire_dict(content):
        return json.dumps(content, ensure_ascii=False)
    if is_wire_list(content):
        parts: list[str] = []
        for item in content:
            if not is_wire_dict(item):
                parts.append(str(item))
            elif item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif item.get("type") == "document":
                parts.append(document_text(item))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(parts)
    return str(content)


def is_noop_context_management(
    context_management: Mapping[str, object] | None,
) -> bool:
    if context_management is None or len(context_management) == 0:
        return True
    if set(context_management) != {"edits"}:
        return False
    edits = context_management["edits"]
    return is_wire_list(edits) and all(
        isinstance(edit, dict)
        and edit
        == {
            "type": "clear_thinking_20251015",
            "keep": "all",
        }
        for edit in edits
    )
