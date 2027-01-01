"""Tests for the Arka OpenAI-chat provider profile."""

import httpx2
import pytest

from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import ARKA_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.support import (
    assert_chat_client,
    immediate_admission,
    list_models_with_responses,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
)
from tests.wire_payload import array_payload, object_payload

_MODEL = "arka-1.3-max"


@pytest.fixture
def arka_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "arka",
        make_provider_config(
            api_key="test-arka-key",
            base_url=ARKA_DEFAULT_BASE,
        ),
        admission=immediate_admission(provider_name="arka", max_attempts=1),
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
    arka_provider: OpenAIChatProvider,
) -> None:
    assert isinstance(arka_provider, OpenAIChatProvider)
    assert arka_provider.profile.provider_name == "ARKA"
    assert_chat_client(
        arka_provider, api_key="test-arka-key", base_url=ARKA_DEFAULT_BASE
    )


def test_default_reasoning_omits_effort_and_keeps_standard_fields(
    arka_provider: OpenAIChatProvider,
) -> None:
    body = messages_chat_body(
        arka_provider, _request(), reasoning=ReasoningPolicy.provider_default()
    )

    assert body["max_tokens"] == ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
    assert body["model"] == _MODEL
    assert (
        object_payload(object_payload(array_payload(body["tools"])[0])["function"])[
            "name"
        ]
        == "read_file"
    )
    assert "reasoning" not in body
    assert "reasoning_effort" not in body
    assert "thinking" not in body
    assert "extra_body" not in body


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    (
        (ReasoningPolicy.off(), "none"),
        (ReasoningPolicy.on(), "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MINIMAL), "minimal"),
        (ReasoningPolicy.on(effort=ReasoningEffort.LOW), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MEDIUM), "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.HIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.XHIGH), "xhigh"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MAX), "max"),
    ),
)
def test_reasoning_maps_efforts_onto_documented_vocabulary(
    arka_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: str,
) -> None:
    body = messages_chat_body(arka_provider, _request(), reasoning=reasoning)

    assert body["reasoning_effort"] == expected


@pytest.mark.parametrize(
    ("thinking", "reasoning", "expected"),
    (
        (True, ReasoningPolicy.off(), "none"),
        (False, ReasoningPolicy.on(), "medium"),
    ),
)
def test_reasoning_override_replaces_native_thinking_flag(
    arka_provider: OpenAIChatProvider,
    thinking: bool,
    reasoning: ReasoningPolicy,
    expected: str,
) -> None:
    body: JsonObject = {"extra_body": {"thinking": thinking, "top_k": 20}}

    arka_provider.profile.apply_reasoning_to_body(body, reasoning)

    assert body == {"extra_body": {"top_k": 20}, "reasoning_effort": expected}


@pytest.mark.asyncio
async def test_model_catalog_reads_ids_and_input_modalities() -> None:
    provider = profiled_provider(
        "arka",
        make_provider_config(api_key="wire-arka-key", base_url=ARKA_DEFAULT_BASE),
    )
    response = httpx2.Response(
        200,
        json={
            "object": "list",
            "data": [
                {
                    "id": _MODEL,
                    "object": "model",
                    "owned_by": "builditomi",
                    "input_modalities": ["text", "image", "audio"],
                },
                {"id": "arka-1.2-max", "object": "model", "owned_by": "builditomi"},
            ],
        },
    )

    model_infos = await list_models_with_responses(provider, response)

    by_id = {info.model_id: info for info in model_infos}
    assert set(by_id) == {_MODEL, "arka-1.2-max"}
    modalities = by_id[_MODEL].input_modalities
    assert modalities is not None
    assert ModelInputModality.IMAGE in modalities
    assert str(response.request.url) == "https://api.builditomi.com/v1/models"
    assert response.request.headers["authorization"] == "Bearer wire-arka-key"
