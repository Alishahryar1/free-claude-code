"""Move system turns from Messages ``messages`` to the top-level ``system`` field."""

from collections.abc import MutableMapping

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.core.json_types import is_wire_list, is_wire_mapping

MID_CONVERSATION_SYSTEM_NOT_SUPPORTED = "mid_conversation_system_not_supported"


def _invalid_system_content() -> InvalidRequestError:
    return InvalidRequestError(
        "System turns must contain only text content blocks.",
        error_code=MID_CONVERSATION_SYSTEM_NOT_SUPPORTED,
    )


def move_inline_system_turns_to_top_level(body: MutableMapping[str, object]) -> None:
    """Move system turns from ``messages`` to the top-level ``system`` field.

    Claude Code sends system prompts as messages with ``role: "system"`` inside
    the ``messages`` array. The Anthropic Messages API expects them at the
    top-level ``system`` field instead. This rewrites the request body in place
    so the provider never sees an inline system turn, and Claude Code does not
    need to retry on ``mid_conversation_system_not_supported``.
    """

    messages = body.get("messages")
    if not is_wire_list(messages):
        return

    system_messages = [
        message
        for message in messages
        if is_wire_mapping(message) and message.get("role") == "system"
    ]
    if len(system_messages) == 0:
        return

    # Reject a malformed top-level ``system`` before any early return. A
    # non-finite float such as ``1e400`` cannot be serialized into FastAPI's
    # validation-error response, so it must not reach Pydantic validation.
    existing = body.get("system")
    if (
        existing is not None
        and not isinstance(existing, str)
        and not is_wire_list(existing)
    ):
        raise InvalidRequestError(
            "System must be a string or a list of text blocks.",
            error_code=MID_CONVERSATION_SYSTEM_NOT_SUPPORTED,
        )

    # Extract text from each system turn first; reject anything that cannot be
    # represented as a top-level system prompt instead of silently dropping it.
    parts: list[str] = []
    for message in system_messages:
        content = message.get("content")
        if isinstance(content, str):
            if content != "":
                parts.append(content)
            continue
        if not is_wire_list(content):
            raise _invalid_system_content()
        for block in content:
            if not is_wire_mapping(block) or block.get("type") != "text":
                raise _invalid_system_content()
            text = block.get("text")
            if not isinstance(text, str):
                raise _invalid_system_content()
            if text != "":
                parts.append(text)

    def _remove_system_turns() -> None:
        body["messages"] = [
            message
            for message in messages
            if not (is_wire_mapping(message) and message.get("role") == "system")
        ]

    # Remove the system turns even when they carry no text: empty turns left
    # in ``messages`` would be rejected during validation. Leave any existing
    # top-level ``system`` untouched in that case.
    if len(parts) == 0:
        _remove_system_turns()
        return

    system_text = "\n".join(parts)

    # Merge with any existing top-level ``system`` field. Preserve a list's
    # block structure (including extra fields like ``cache_control``) instead
    # of flattening it, and append the inline text as a new text block.
    if is_wire_list(existing):
        merged: list[object] = list(existing)
        merged.append({"type": "text", "text": system_text})
        body["system"] = merged
    elif isinstance(existing, str):
        body["system"] = (
            existing + "\n" + system_text if existing != "" else system_text
        )
    elif existing is None:
        body["system"] = system_text

    _remove_system_turns()
