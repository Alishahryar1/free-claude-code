"""Tests for the Sidehop OpenAI-chat profile and catalog."""

from types import SimpleNamespace

import httpx2
import pytest

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import (
    PROVIDER_CATALOG,
    SIDEHOP_DEFAULT_BASE,
)
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.support import (
    REASONING_DEFAULT,
    REASONING_OFF,
    REASONING_ON,
    assert_chat_client,
    immediate_admission,
    list_models_with_responses,
    list_standard_models,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
)
from tests.wire_payload import array_payload, object_payload

_MODEL = "deepseek-v4.1-flash-1214-uncensored"


@pytest.fixture
def sidehop_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "sidehop",
        make_provider_config(api_key="test-sidehop-key", base_url=SIDEHOP_DEFAULT_BASE),
        admission=immediate_admission(provider_name="sidehop", max_attempts=1),
    )


def _request() -> MessagesRequest:
    return MessagesRequest.model_validate(
        {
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
    )


def _row(model_id: str, *, tool_calls: bool = True, **extra: JsonValue) -> JsonObject:
    return {
        "id": model_id,
        "object": "model",
        "endpoint": "/v1/chat/completions",
        "capabilities": {"tool_calls": tool_calls, "streaming": True},
        **extra,
    }


def test_catalog_entry_and_client(sidehop_provider: OpenAIChatProvider) -> None:
    descriptor = PROVIDER_CATALOG["sidehop"]
    assert descriptor.display_name == "Sidehop"
    assert descriptor.credential_env == "SIDEHOP_API_KEY"
    assert descriptor.credential_url == "https://sidehop.com/dashboard/keys/"
    assert descriptor.proxy_env == "SIDEHOP_PROXY"
    assert sidehop_provider.profile.provider_name == "SIDEHOP"
    assert_chat_client(
        sidehop_provider,
        api_key="test-sidehop-key",
        base_url="https://api.sidehop.com/v1",
    )


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    [
        (REASONING_DEFAULT, None),
        (REASONING_OFF, "none"),
        (REASONING_ON, "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MINIMAL), "minimal"),
        (ReasoningPolicy.on(effort=ReasoningEffort.LOW), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MEDIUM), "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.HIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.XHIGH), "xhigh"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MAX), "max"),
    ],
)
def test_encodes_documented_reasoning_efforts(
    sidehop_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: str | None,
) -> None:
    body = messages_chat_body(sidehop_provider, _request(), reasoning=reasoning)

    assert body.get("reasoning_effort") == expected
    assert body["max_tokens"] == ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
    assert body["model"] == _MODEL
    tool = object_payload(array_payload(body["tools"])[0])
    assert object_payload(tool["function"])["name"] == "read_file"
    assert "thinking" not in body
    assert "extra_body" not in body


@pytest.mark.parametrize(
    "model", ["mistral-5-flash", "muse-glimmer-1.5", "muse-ember-1.1"]
)
def test_thinking_off_uses_lowest_effort_where_none_is_rejected(
    sidehop_provider: OpenAIChatProvider, model: str
) -> None:
    request = _request().model_copy(update={"model": model})

    off = messages_chat_body(sidehop_provider, request, reasoning=REASONING_OFF)
    on = messages_chat_body(sidehop_provider, request, reasoning=REASONING_ON)

    assert off["reasoning_effort"] == "low"
    assert on["reasoning_effort"] == "medium"


def test_reads_reasoning_content(sidehop_provider: OpenAIChatProvider) -> None:
    delta = SimpleNamespace(reasoning_content="next thought")
    assert sidehop_provider.profile.native_reasoning_delta(delta)[1] == "next thought"


@pytest.mark.asyncio
async def test_lists_only_chat_models_with_tool_calling(
    sidehop_provider: OpenAIChatProvider,
) -> None:
    model_infos = await list_standard_models(
        sidehop_provider,
        {
            "data": [
                _row(_MODEL, context_length=1_000_000),
                _row("glm-5.3", context_length=1_048_576),
                _row("venice-uncensored-1.2", tool_calls=False),
                {**_row("jev-1.14"), "endpoint": "/v1/decisions"},
            ]
        },
    )

    assert model_infos == frozenset(
        {
            ProviderModelInfo(_MODEL, context_window_tokens=1_000_000),
            ProviderModelInfo("glm-5.3", context_window_tokens=1_048_576),
        }
    )


@pytest.mark.asyncio
async def test_rejects_malformed_catalog(sidehop_provider: OpenAIChatProvider) -> None:
    with pytest.raises(ModelListResponseError, match="expected top-level data array"):
        await list_standard_models(sidehop_provider, {"models": []})


@pytest.mark.asyncio
async def test_model_catalog_uses_documented_url_and_bearer_auth() -> None:
    provider = profiled_provider(
        "sidehop",
        make_provider_config(api_key="wire-sidehop-key", base_url=SIDEHOP_DEFAULT_BASE),
    )
    response = httpx2.Response(200, json={"data": [_row(_MODEL)]})

    model_infos = await list_models_with_responses(provider, response)

    assert model_infos == frozenset({ProviderModelInfo(_MODEL)})
    assert str(response.request.url) == "https://api.sidehop.com/v1/models"
    assert response.request.headers["authorization"] == "Bearer wire-sidehop-key"
