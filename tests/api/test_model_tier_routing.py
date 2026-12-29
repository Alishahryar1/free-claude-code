from free_claude_code.config.settings import Settings
from tests.api.model_fallback_support import (
    ControlledFallbackProvider,
    fallback_client,
    messages_payload,
)


def test_tier_request_uses_configured_model_without_classifier_call() -> None:
    provider = ControlledFallbackProvider(text="response")
    settings = Settings(
        MODEL="groq/default",
        MODEL_SONNET="nvidia_nim/sonnet",
        PROVIDER_MAX_ATTEMPTS=1,
    )
    payload = messages_payload(stream=True) | {
        "model": "claude-sonnet-4",
        "messages": [{"role": "user", "content": "A test task"}],
    }

    with fallback_client(
        provider, ControlledFallbackProvider(text="unused"), settings=settings
    ) as client:
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    assert provider.stream_models == ["sonnet"]
    assert provider.response_models == ["claude-sonnet-4"]
