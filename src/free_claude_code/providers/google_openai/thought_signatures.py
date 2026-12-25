"""Google thought-signature replay for OpenAI-compatible tool calls."""

from collections.abc import Mapping, Sequence
from copy import deepcopy

from free_claude_code.core.history_replay import is_replay
from free_claude_code.core.json_types import JsonObject, JsonValue, json_text

GOOGLE_SKIP_THOUGHT_SIGNATURE_VALIDATOR = "skip_thought_signature_validator"


def apply_google_thought_signatures(
    body: JsonObject,
    *,
    tool_call_extra_content_by_id: Mapping[str, JsonObject] | None = None,
) -> None:
    """Restore Google tool-call signatures required for conversation replay."""

    messages = body.get("messages")
    if not isinstance(messages, list):
        return
    apply_native_message_signatures(messages)
    _apply_cached_tool_call_signatures(
        messages,
        tool_call_extra_content_by_id
        if tool_call_extra_content_by_id is not None
        else {},
    )
    _apply_missing_current_turn_signatures(messages)


def _thought_signature_from_extra_content(extra_content: JsonValue) -> str | None:
    if not isinstance(extra_content, dict):
        return None
    google = extra_content.get("google")
    if not isinstance(google, dict):
        return None
    signature = google.get("thought_signature")
    return signature if isinstance(signature, str) and signature != "" else None


def _tool_call_thought_signature(tool_call: JsonObject) -> str | None:
    return _thought_signature_from_extra_content(tool_call.get("extra_content"))


def _set_thought_signature(tool_call: JsonObject, signature: str) -> None:
    extra_content = tool_call.get("extra_content")
    if not isinstance(extra_content, dict):
        extra_content = dict[str, JsonValue]()
        tool_call["extra_content"] = extra_content
    google = extra_content.get("google")
    if not isinstance(google, dict):
        google = dict[str, JsonValue]()
        extra_content["google"] = google
    google["thought_signature"] = signature


def apply_native_message_signatures(messages: Sequence[JsonValue]) -> None:
    """Translate caller-native signatures, leaving FCC provenance carriers intact."""
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        details = message.get("reasoning_details")
        if not isinstance(details, list):
            continue
        opaque = [
            detail
            for detail in details
            if isinstance(detail, dict)
            and detail.get("type") == "reasoning.encrypted"
            and isinstance(detail.get("data"), str)
            and detail["data"] != ""
            and not is_replay(detail["data"])
        ]
        if len(opaque) == 0:
            continue
        if len(opaque) == 1 and _thought_signature_from_extra_content(
            message.get("extra_content")
        ) in (None, ""):
            _set_thought_signature(message, json_text(opaque[0]["data"]))
        retained = [detail for detail in details if detail not in opaque]
        if len(retained) > 0:
            message["reasoning_details"] = retained
        else:
            _ = message.pop("reasoning_details", None)


def _message_has_standard_user_content(message: JsonObject) -> bool:
    if message.get("role") != "user":
        return False
    content = message.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return any(
            isinstance(part, dict)
            and isinstance(text := part.get("text"), str)
            and bool(text.strip())
            for part in content
        )
    return False


def _current_turn_start_index(messages: Sequence[JsonValue]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, dict) and _message_has_standard_user_content(message):
            return index
    return -1


def _apply_cached_tool_call_signatures(
    messages: Sequence[JsonValue],
    tool_call_extra_content_by_id: Mapping[str, JsonObject],
) -> None:
    if len(tool_call_extra_content_by_id) == 0:
        return
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict) or _tool_call_thought_signature(
                tool_call
            ) not in (None, ""):
                continue
            tool_call_id = tool_call.get("id")
            if tool_call_id is None:
                continue
            cached_extra_content = tool_call_extra_content_by_id.get(str(tool_call_id))
            if cached_extra_content is None or len(cached_extra_content) == 0:
                continue
            cached_signature = _thought_signature_from_extra_content(
                cached_extra_content
            )
            if cached_signature not in (None, ""):
                tool_call["extra_content"] = deepcopy(cached_extra_content)


def _apply_missing_current_turn_signatures(messages: Sequence[JsonValue]) -> None:
    start_index = _current_turn_start_index(messages)
    for message in messages[start_index + 1 :]:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list) or len(tool_calls) == 0:
            continue
        first_tool_call = tool_calls[0]
        if not isinstance(first_tool_call, dict):
            continue
        if _tool_call_thought_signature(first_tool_call) not in (None, ""):
            continue
        _set_thought_signature(first_tool_call, GOOGLE_SKIP_THOUGHT_SIGNATURE_VALIDATOR)
