"""Tests for the NodeHelix OpenAI-chat gateway profile and catalog."""

from types import SimpleNamespace

import httpx2
import pytest

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.admin.credentials import CredentialSubmission
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.loader import settings_from_env
from free_claude_code.config.provider_catalog import NODEHELIX_DEFAULT_BASE
from free_claude_code.config.settings import env_api_keys
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.credential_validation import (
    CredentialStatus,
    check_credentials,
)
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.support import (
    assert_chat_client,
    immediate_admission,
    list_models_with_responses,
    list_standard_models,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
)
from tests.wire_payload import array_payload, object_payload

_MODEL = "deepseek-v4.1-flash"


@pytest.fixture
def nodehelix_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "nodehelix",
        make_provider_config(
            api_key="nh_sk_test-key",
            base_url=NODEHELIX_DEFAULT_BASE,
        ),
        admission=immediate_admission(provider_name="nodehelix", max_attempts=1),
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
    nodehelix_provider: OpenAIChatProvider,
) -> None:
    assert isinstance(nodehelix_provider, OpenAIChatProvider)
    assert nodehelix_provider.profile.provider_name == "NODEHELIX"
    assert_chat_client(
        nodehelix_provider,
        api_key="nh_sk_test-key",
        base_url=NODEHELIX_DEFAULT_BASE,
    )


@pytest.mark.parametrize(
    "reasoning",
    [ReasoningPolicy.provider_default(), ReasoningPolicy.off()],
)
def test_default_and_off_reasoning_omit_effort_and_keep_standard_fields(
    nodehelix_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
) -> None:
    body = messages_chat_body(nodehelix_provider, _request(), reasoning=reasoning)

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
        (ReasoningPolicy.on(), "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MINIMAL), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.LOW), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MEDIUM), "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.HIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.XHIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MAX), "high"),
    ),
)
def test_reasoning_maps_efforts_onto_documented_vocabulary(
    nodehelix_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: str,
) -> None:
    body = messages_chat_body(nodehelix_provider, _request(), reasoning=reasoning)

    assert body["reasoning_effort"] == expected


def test_replays_reasoning_content_with_tool_history(
    nodehelix_provider: OpenAIChatProvider,
) -> None:
    request = _request(
        messages=[
            {"role": "user", "content": "Inspect the file."},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Read it first."},
                    {"type": "text", "text": "I will inspect it."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "read_file",
                        "input": {"path": "example.py"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": "print('hello')",
                    }
                ],
            },
        ]
    )

    body = messages_chat_body(nodehelix_provider, request)

    assert array_payload(body["messages"])[1] == {
        "role": "assistant",
        "content": "I will inspect it.",
        "reasoning_content": "Read it first.",
        "tool_calls": [
            {
                "id": "toolu_1",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": '{"path": "example.py"}',
                },
            }
        ],
    }
    assert array_payload(body["messages"])[2] == {
        "role": "tool",
        "tool_call_id": "toolu_1",
        "content": "print('hello')",
    }
    assert (
        nodehelix_provider.profile.native_reasoning_delta(
            SimpleNamespace(reasoning_content="next thought")
        )[1]
        == "next thought"
    )


@pytest.mark.asyncio
async def test_model_catalog_returns_discovered_ids(
    nodehelix_provider: OpenAIChatProvider,
) -> None:
    assert await list_standard_models(
        nodehelix_provider,
        {
            "object": "list",
            "data": [
                {"id": _MODEL, "object": "model"},
                {"id": "deepseek-v4-pro", "object": "model"},
                {"id": "glm-5.4", "object": "model"},
            ],
        },
    ) == frozenset(
        {
            ProviderModelInfo(_MODEL),
            ProviderModelInfo("deepseek-v4-pro"),
            ProviderModelInfo("glm-5.4"),
        }
    )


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
    nodehelix_provider: OpenAIChatProvider,
    payload: JsonObject,
    message: str,
) -> None:
    with pytest.raises(ModelListResponseError, match=message):
        await list_standard_models(nodehelix_provider, payload)


@pytest.mark.asyncio
async def test_model_catalog_uses_documented_url_and_bearer_auth() -> None:
    provider = profiled_provider(
        "nodehelix",
        make_provider_config(api_key="nh_sk_wire-key", base_url=NODEHELIX_DEFAULT_BASE),
    )
    response = httpx2.Response(200, json={"data": [{"id": _MODEL}]})

    model_infos = await list_models_with_responses(provider, response)

    assert model_infos == frozenset({ProviderModelInfo(_MODEL)})
    assert str(response.request.url) == "https://nodehelix.io/api/v1/models"
    assert response.request.headers["authorization"] == "Bearer nh_sk_wire-key"


@pytest.mark.asyncio
async def test_credentials_remain_unverified_because_catalog_is_public() -> None:
    settings = settings_from_env({"NODEHELIX_API_KEY": "nh_sk_test-key"})
    checks = await check_credentials(
        settings,
        (
            CredentialSubmission(
                "NODEHELIX_API_KEY", env_api_keys(settings, "NODEHELIX_API_KEY")
            ),
        ),
    )

    assert len(checks) == 1
    assert checks[0].key == "NODEHELIX_API_KEY"
    assert checks[0].status is CredentialStatus.UNVERIFIED
    assert "NodeHelix" in checks[0].message
