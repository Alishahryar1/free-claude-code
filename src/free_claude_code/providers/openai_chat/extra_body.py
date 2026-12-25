"""Validation helpers for OpenAI-chat ``extra_body`` passthrough."""

from free_claude_code.core.json_types import JsonObject

CANONICAL_OPENAI_CHAT_BODY_KEYS = frozenset(
    {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "stream",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "metadata",
        "stop",
        "stop_sequences",
        "stream_options",
        "reasoning",
        "reasoning_effort",
        "reasoning_tokens",
        "thinking",
        "thinking_budget_tokens",
        "enable_thinking",
        "thinking_budget",
    }
)

REASONING_OPENAI_CHAT_BODY_KEYS = frozenset(
    {
        "reasoning",
        "reasoning_effort",
        "reasoning_tokens",
        "thinking",
        "thinking_budget_tokens",
        "enable_thinking",
        "thinking_budget",
    }
)


def validate_extra_body_does_not_override_canonical_fields(
    extra: JsonObject,
) -> None:
    """Reject extras that would replace FCC-owned chat-completion fields."""
    bad = CANONICAL_OPENAI_CHAT_BODY_KEYS & extra.keys()
    if len(bad) > 0:
        raise ValueError(
            f"extra_body must not override canonical request fields: {sorted(bad)}"
        )


def validate_extra_body_does_not_override_reasoning_fields(
    extra: JsonObject,
) -> None:
    """Keep provider reasoning translation authoritative over caller extras."""

    bad = REASONING_OPENAI_CHAT_BODY_KEYS & extra.keys()
    if len(bad) > 0:
        raise ValueError(
            f"extra_body must not override reasoning fields: {sorted(bad)}"
        )
