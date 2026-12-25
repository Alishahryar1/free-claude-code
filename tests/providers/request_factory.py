"""Concrete Anthropic request factory for provider tests."""

from free_claude_code.core.anthropic.models import MessagesRequest


def make_messages_request(
    model: str = "test-model", **overrides: object
) -> MessagesRequest:
    """Build a real Messages request with provider-test defaults."""
    data: dict[str, object] = {
        "max_tokens": 100,
        "temperature": 0.5,
        "top_p": 0.9,
        "system": "System prompt",
        "stop_sequences": None,
        "tools": [],
        "extra_body": {},
        "thinking": {"enabled": True},
    }
    data.update(overrides)
    return minimal_messages_request(model, **data)


def minimal_messages_request(model: str, **overrides: object) -> MessagesRequest:
    return MessagesRequest.model_validate(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Hello"}],
            **overrides,
        }
    )
