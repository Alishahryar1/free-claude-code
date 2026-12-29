"""Detect known Claude auto-mode classifier requests."""

from free_claude_code.core.anthropic import (
    MessagesRequest,
    extract_text_from_content,
)
from free_claude_code.core.anthropic.passthrough import NativeMessagesRequest
from free_claude_code.core.json_types import json_objects


def _request_system_text(
    request_data: MessagesRequest | NativeMessagesRequest,
) -> str:
    """Return the top-level system text for request-shape detection."""
    if isinstance(request_data, NativeMessagesRequest):
        system = request_data.body.get("system")
        return extract_text_from_content(system) if system is not None else ""
    if request_data.system is None or len(request_data.system) == 0:
        return ""
    return extract_text_from_content(request_data.system)


def detect_safety_classifier_stop_sequence(
    request_data: MessagesRequest | NativeMessagesRequest,
) -> str | None:
    """Return the stop hint owned by a known Claude auto-mode classifier."""
    if isinstance(request_data, NativeMessagesRequest):
        body = request_data.body
        tools = body.get("tools")
        if isinstance(tools, list) and len(tools) > 0:
            return None
        messages = body.get("messages")
        messages_text = (
            "\n".join(
                extract_text_from_content(message.get("content"))
                for message in json_objects(messages)
            )
            if isinstance(messages, list)
            else ""
        )
    else:
        if len(request_data.listed_tools) > 0:
            return None
        messages_text = "\n".join(
            extract_text_from_content(message.content)
            for message in request_data.messages
        )
    if "<transcript>" not in messages_text:
        return None

    system_text = _request_system_text(request_data)
    if "Output <severity>N</severity>" in system_text:
        return "</severity>"
    if "yes</block>" in system_text or "no</block>" in system_text:
        return "</block>"
    return None
