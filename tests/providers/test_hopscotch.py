"""Tests for the Hopscotch OpenAI-chat gateway profile and catalog."""

from unittest.mock import AsyncMock

import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import HOPSCOTCH_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.support import (
    REASONING_DEFAULT,
    REASONING_OFF,
    REASONING_ON,
    immediate_admission,
    make_provider_config,
    profiled_provider,
)
from tests.wire_payload import array_payload, object_payload

_MODEL = "google-aistudio/gemini-4-neon"


@pytest.fixture
def hopscotch_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "hopscotch",
        make_provider_config(
            api_key="test-hopscotch-key",
            base_url=HOPSCOTCH_DEFAULT_BASE,
        ),
        admission=immediate_admission(provider_name="hopscotch", max_attempts=1),
    )


def _request(**overrides: JsonValue) -> MessagesRequest:
    payload: JsonObject = {
        "model": _MODEL,
        "messages": [{"role": "user", "content": "Inspect the file."}],
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ],
    }
    payload.update(overrides)
    return MessagesRequest.model_validate(payload)


def test_constructs_standard_openai_chat_provider(
    hopscotch_provider: OpenAIChatProvider,
) -> None:
    assert isinstance(hopscotch_provider, OpenAIChatProvider)
    assert hopscotch_provider._provider_name == "HOPSCOTCH"
    assert hopscotch_provider._api_key == "test-hopscotch-key"
    assert hopscotch_provider._base_url == HOPSCOTCH_DEFAULT_BASE


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    [
        (REASONING_DEFAULT, None),
        (REASONING_OFF, None),
        (REASONING_ON, "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MINIMAL), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.LOW), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MEDIUM), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.HIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.XHIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MAX), "high"),
    ],
)
def test_encodes_only_efforts_every_model_accepts(
    hopscotch_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: str | None,
) -> None:
    body = hopscotch_provider._chat._build_request_body(
        _request(),
        reasoning=reasoning,
    )

    assert body.get("reasoning_effort") == expected
    assert body["max_tokens"] == ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
    assert body["model"] == _MODEL
    assert (
        object_payload(object_payload(array_payload(body["tools"])[0])["function"])[
            "name"
        ]
        == "read_file"
    )
    assert "thinking" not in body
    assert "extra_body" not in body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"models": []}, "expected top-level data array"),
        ({"data": [{}]}, "include id"),
        ({"data": []}, "did not include any model ids"),
    ],
)
async def test_rejects_malformed_or_empty_catalog_atomically(
    monkeypatch: pytest.MonkeyPatch,
    hopscotch_provider: OpenAIChatProvider,
    payload: object,
    message: str,
) -> None:
    monkeypatch.setattr(
        hopscotch_provider._client, "get", AsyncMock(return_value=payload)
    )

    with pytest.raises(ModelListResponseError, match=message):
        await hopscotch_provider.list_model_infos()


@pytest.mark.asyncio
async def test_model_catalog_uses_documented_url_and_bearer_auth(
    hopscotch_provider: OpenAIChatProvider,
) -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={"data": [{"id": _MODEL}, {"id": "anthropic/claude-sonnet-5-5"}]},
        )

    await hopscotch_provider._client.close()
    hopscotch_provider._client = AsyncOpenAI(
        api_key="wire-hopscotch-key",
        base_url=HOPSCOTCH_DEFAULT_BASE,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    try:
        model_infos = await hopscotch_provider.list_model_infos()
    finally:
        await hopscotch_provider.cleanup()

    assert model_infos == frozenset(
        {ProviderModelInfo(_MODEL), ProviderModelInfo("anthropic/claude-sonnet-5-5")}
    )
    assert len(requests) == 1
    assert str(requests[0].url) == "https://api.hopscotchlabs.ai/v1/models"
    assert requests[0].headers["authorization"] == "Bearer wire-hopscotch-key"
