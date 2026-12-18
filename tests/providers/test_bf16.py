"""Tests for the bf16.ai OpenAI-chat profile and model catalog."""

from unittest.mock import AsyncMock

import httpx2 as httpx
import pytest
from openai import AsyncOpenAI

from free_claude_code.application.model_metadata import (
    ModelInputModality,
    ProviderModelInfo,
)
from free_claude_code.config.provider_catalog import BF16_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.reasoning import ReasoningCapability
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.support import (
    REASONING_OFF,
    REASONING_ON,
    immediate_admission,
    make_provider_config,
    profiled_provider,
)

_MODEL = "deepseek/deepseek-v4.1-flash-uncensored-fast"


@pytest.fixture
def bf16_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "bf16",
        make_provider_config(api_key="test-bf16-key", base_url=BF16_DEFAULT_BASE),
        admission=immediate_admission(provider_name="bf16", max_attempts=1),
    )


def test_reasoning_effort_mapping(bf16_provider: OpenAIChatProvider) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": _MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )

    body_on = bf16_provider._chat._build_request_body(
        request,
        reasoning=REASONING_ON,
    )
    body_off = bf16_provider._chat._build_request_body(
        request,
        reasoning=REASONING_OFF,
    )

    assert body_on["reasoning_effort"] == "medium"
    assert body_off["reasoning_effort"] == "none"


@pytest.mark.asyncio
async def test_lists_catalog_metadata_for_text_and_vision_models(
    bf16_provider: OpenAIChatProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        bf16_provider._client,
        "get",
        AsyncMock(
            return_value={
                "data": [
                    {
                        "id": _MODEL,
                        "context_length": 1048576,
                        "max_output_tokens": 130000,
                        "supports_reasoning": True,
                        "supports_vision": True,
                    },
                    {
                        "id": "zai-org/glm-5.3-uncensored",
                        "context_length": 1048576,
                        "max_output_tokens": 131072,
                        "supports_reasoning": True,
                        "supports_vision": False,
                    },
                    {
                        "id": "qwen/qwen4-35b-a3b-uncensored",
                        "context_length": 1048576,
                        "max_output_tokens": 131072,
                        "supports_reasoning": False,
                        "supports_vision": True,
                    },
                ]
            }
        ),
    )

    try:
        infos = {info.model_id: info for info in await bf16_provider.list_model_infos()}
    finally:
        await bf16_provider.cleanup()

    assert infos[_MODEL] == ProviderModelInfo(
        _MODEL,
        supports_thinking=True,
        input_modalities=frozenset({ModelInputModality.TEXT, ModelInputModality.IMAGE}),
        context_window_tokens=1048576,
        max_output_tokens=130000,
    )
    assert infos["zai-org/glm-5.3-uncensored"] == ProviderModelInfo(
        "zai-org/glm-5.3-uncensored",
        supports_thinking=True,
        input_modalities=frozenset({ModelInputModality.TEXT}),
        context_window_tokens=1048576,
        max_output_tokens=131072,
    )
    assert infos["qwen/qwen4-35b-a3b-uncensored"] == ProviderModelInfo(
        "qwen/qwen4-35b-a3b-uncensored",
        supports_thinking=False,
        reasoning_capability=ReasoningCapability.NONE,
        input_modalities=frozenset({ModelInputModality.TEXT, ModelInputModality.IMAGE}),
        context_window_tokens=1048576,
        max_output_tokens=131072,
    )


@pytest.mark.asyncio
async def test_model_catalog_uses_documented_url_and_bearer_auth(
    bf16_provider: OpenAIChatProvider,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": _MODEL,
                        "context_length": 1048576,
                        "max_output_tokens": 130000,
                        "supports_reasoning": True,
                        "supports_vision": True,
                    }
                ]
            },
        )

    await bf16_provider._client.close()
    bf16_provider._client = AsyncOpenAI(
        api_key="wire-bf16-key",
        base_url=BF16_DEFAULT_BASE,
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        infos = await bf16_provider.list_model_infos()
    finally:
        await bf16_provider.cleanup()

    assert len(infos) == 1
    assert len(requests) == 1
    assert str(requests[0].url) == "https://api.bf16.ai/v1/models"
    assert requests[0].headers["authorization"] == "Bearer wire-bf16-key"
