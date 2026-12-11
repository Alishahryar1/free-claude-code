"""Prompt-weighted Claude tier selection and safe classifier degradation."""

from collections.abc import AsyncIterator
from typing import override

import pytest

from free_claude_code.application.ports import ProviderCall
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic import MessagesRequest
from free_claude_code.core.reasoning import ReasoningControl, ReasoningEffort
from free_claude_code.core.stream_output import StreamOutput
from tests.api.model_fallback_support import (
    ControlledFallbackProvider,
    fallback_client,
    messages_payload,
)


def _settings() -> Settings:
    return Settings(
        MODEL="groq/default",
        MODEL_FABLE="nvidia_nim/fable",
        MODEL_OPUS="nvidia_nim/opus",
        MODEL_SONNET="nvidia_nim/sonnet",
        MODEL_HAIKU="nvidia_nim/haiku",
        PROMPT_WEIGHTED_ROUTING=True,
        PROMPT_ROUTER_MODEL="nvidia_nim/perplexity-ai/pplx-decider-v1.3",
        REASONING_FABLE="client",
        REASONING_OPUS="client",
        REASONING_SONNET="client",
        REASONING_HAIKU="client",
        PROVIDER_MAX_ATTEMPTS=1,
    )


@pytest.mark.parametrize(
    ("client_effort", "expected_effort"),
    [(None, ReasoningEffort.HIGH), ("low", ReasoningEffort.LOW)],
)
def test_prompt_classifier_selects_tier_effort_and_keeps_public_model(
    client_effort: str | None,
    expected_effort: ReasoningEffort,
) -> None:
    provider = ControlledFallbackProvider(text='{"complexity":"complex"}')
    payload = messages_payload(stream=True) | {
        "model": "claude-sonnet-4",
        "messages": [
            {
                "role": "user",
                "content": f"Implement this unique multi-module feature {client_effort}",
            }
        ],
    }
    if client_effort is not None:
        payload["output_config"] = {"effort": client_effort}

    with fallback_client(
        provider, ControlledFallbackProvider(text="unused"), settings=_settings()
    ) as client:
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    assert provider.stream_models == [
        "perplexity-ai/pplx-decider-v1.3",
        "opus",
    ]
    assert provider.reasoning_policies[0].control is ReasoningControl.OFF
    assert provider.reasoning_policies[1].effort is expected_effort
    assert provider.response_models == ["claude-sonnet-4", "claude-sonnet-4"]


def test_invalid_classifier_response_falls_back_to_client_selected_tier() -> None:
    provider = ControlledFallbackProvider(text="not JSON")
    payload = messages_payload(stream=True) | {
        "model": "claude-sonnet-4",
        "messages": [{"role": "user", "content": "Unique invalid classifier prompt"}],
    }

    with fallback_client(
        provider, ControlledFallbackProvider(text="unused"), settings=_settings()
    ) as client:
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    assert provider.stream_models == [
        "perplexity-ai/pplx-decider-v1.3",
        "sonnet",
    ]
    assert provider.response_models == ["claude-sonnet-4", "claude-sonnet-4"]


def test_classifier_provider_error_retries_with_configured_default_model() -> None:
    class FailFirstClassifierProvider(ControlledFallbackProvider):
        def __init__(self) -> None:
            super().__init__(text="final response")
            self.failed_once = False

        @override
        async def stream_messages(
            self, request: MessagesRequest, call: ProviderCall
        ) -> AsyncIterator[StreamOutput]:
            if not self.failed_once:
                self.failed_once = True
                self.stream_models.append(request.model)
                raise RuntimeError("classifier endpoint unavailable")
            async for chunk in super().stream_messages(request, call):
                yield chunk

    provider = FailFirstClassifierProvider()
    fallback = ControlledFallbackProvider(text='{"complexity":"complex"}')
    payload = messages_payload(stream=True) | {
        "model": "claude-sonnet-4",
        "messages": [
            {"role": "user", "content": "Unique classifier backup test prompt"}
        ],
    }

    with fallback_client(provider, fallback, settings=_settings()) as client:
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    assert provider.stream_models == [
        "perplexity-ai/pplx-decider-v1.3",
        "opus",
    ]
    assert fallback.stream_models == ["default"]


def test_direct_provider_model_bypasses_prompt_classifier() -> None:
    provider = ControlledFallbackProvider(text="direct route")
    payload = messages_payload(stream=True) | {
        "model": "nvidia_nim/direct",
        "messages": [{"role": "user", "content": "Unique direct route prompt"}],
    }

    with fallback_client(
        provider, ControlledFallbackProvider(text="unused"), settings=_settings()
    ) as client:
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    assert provider.stream_models == ["direct"]
