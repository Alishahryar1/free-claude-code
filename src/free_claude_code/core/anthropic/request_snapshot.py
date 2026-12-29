"""Trace-safe snapshots of Anthropic protocol requests."""

from free_claude_code.core.trace import sanitize_trace_fields

from .models import MessagesRequest, NativeTokenCountRequest, TokenCountRequest


def anthropic_request_snapshot(
    request: MessagesRequest | TokenCountRequest | NativeTokenCountRequest,
) -> dict[str, object]:
    """Return the traceable public fields of an Anthropic request."""
    data: dict[str, object] = request.model_dump(mode="python")
    snapshot = {
        key: data[key]
        for key in (
            "model",
            "messages",
            "system",
            "tools",
            "tool_choice",
            "max_tokens",
            "thinking",
            "temperature",
            "top_p",
            "top_k",
            "stop_sequences",
            "metadata",
            "stream",
        )
        if key in data and data[key] is not None
    }
    return sanitize_trace_fields(snapshot)
