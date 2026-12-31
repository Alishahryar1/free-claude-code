"""Tests for the Atlas Cloud OpenAI-chat gateway profile and catalog."""

from types import SimpleNamespace

import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.reasoning import resolve_chat_reasoning_policy
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import ATLASCLOUD_DEFAULT_BASE
from free_claude_code.config.reasoning import ReasoningPreference
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import (
    OPENAI_CHAT_PROFILES,
    OpenAIChatProvider,
)
from tests.provider_calls import provider_call
from tests.providers.gemini_support import chat_response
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
from tests.wire_payload import array_payload, decode_object, object_payload

_MODEL = "deepseek-ai/deepseek-v4-flash"


@pytest.fixture
def atlascloud_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "atlascloud",
        make_provider_config(
            api_key="test-atlascloud-key",
            base_url=ATLASCLOUD_DEFAULT_BASE,
        ),
        admission=immediate_admission(provider_name="atlascloud", max_attempts=1),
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
    atlascloud_provider: OpenAIChatProvider,
) -> None:
    assert isinstance(atlascloud_provider, OpenAIChatProvider)
    assert atlascloud_provider.profile.provider_name == "ATLASCLOUD"
    assert_chat_client(
        atlascloud_provider,
        api_key="test-atlascloud-key",
        base_url=ATLASCLOUD_DEFAULT_BASE,
    )


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    [
        (REASONING_DEFAULT, None),
        (REASONING_OFF, None),
        (REASONING_ON, "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MINIMAL), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.LOW), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MEDIUM), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.HIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.XHIGH), "xhigh"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MAX), "xhigh"),
    ],
)
def test_encodes_only_efforts_every_model_accepts(
    atlascloud_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: str | None,
) -> None:
    body = messages_chat_body(atlascloud_provider, _request(), reasoning=reasoning)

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
    "model",
    [
        "zai-org/glm-5.3",
        "minimax/minimax-m2.7",
        "openai/gpt-5.5",
    ],
)
@pytest.mark.parametrize(
    ("client_effort", "preference"),
    [
        ("none", ReasoningPreference.CLIENT),
        ("none", ReasoningPreference.OFF),
        ("high", ReasoningPreference.OFF),
    ],
    ids=["client-none", "off-none", "off-high"],
)
async def test_chat_reasoning_off_omits_reasoning_effort(
    model: str,
    client_effort: str,
    preference: ReasoningPreference,
) -> None:
    captured: list[JsonObject] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(decode_object(request.content))
        return chat_response([{"content": "ok"}])

    chat_req = ChatRequest.model_validate(
        {
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": client_effort,
            "stream": True,
        }
    )
    policy = resolve_chat_reasoning_policy(chat_req, preference)

    async with AsyncOpenAI(
        api_key="wire-atlascloud-key",
        base_url=ATLASCLOUD_DEFAULT_BASE,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    ) as client:
        provider = OpenAIChatProvider(
            make_provider_config(
                api_key="wire-atlascloud-key",
                base_url=ATLASCLOUD_DEFAULT_BASE,
            ),
            profile=OPENAI_CHAT_PROFILES["atlascloud"],
            admission=immediate_admission(provider_name="atlascloud", max_attempts=1),
            client=client,
        )
        _ = [
            frame
            async for event in provider.stream_chat(
                chat_req, provider_call(model, reasoning=policy)
            )
            for frame in event.frames
        ]

    assert len(captured) == 1
    assert "reasoning_effort" not in captured[0]


def test_replays_reasoning_content_with_tool_history(
    atlascloud_provider: OpenAIChatProvider,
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

    body = messages_chat_body(atlascloud_provider, request)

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
        atlascloud_provider.profile.native_reasoning_delta(
            SimpleNamespace(reasoning_content="next thought")
        )[1]
        == "next thought"
    )


@pytest.mark.asyncio
async def test_model_catalog_maps_context_output_and_input_modalities(
    atlascloud_provider: OpenAIChatProvider,
) -> None:
    model_infos = await list_standard_models(
        atlascloud_provider,
        {
            "data": [
                {
                    "id": _MODEL,
                    "context_length": 1048576,
                    "max_output_length": 65536,
                    "input_modalities": ["text"],
                    # Atlas Cloud lists no "reasoning" here although the model
                    # returns reasoning tokens, so thinking must stay unknown.
                    "supported_features": ["json_mode", "tools"],
                },
                {
                    "id": "moonshotai/kimi-k3",
                    "context_length": 1048576,
                    "input_modalities": ["text", "image", "video"],
                },
            ]
        },
    )

    assert model_infos == frozenset(
        {
            ProviderModelInfo(
                _MODEL,
                input_modalities=frozenset({ModelInputModality.TEXT}),
                context_window_tokens=1048576,
                max_output_tokens=65536,
            ),
            ProviderModelInfo(
                "moonshotai/kimi-k3",
                input_modalities=frozenset(
                    {ModelInputModality.TEXT, ModelInputModality.IMAGE}
                ),
                context_window_tokens=1048576,
            ),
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
    atlascloud_provider: OpenAIChatProvider,
    payload: JsonObject,
    message: str,
) -> None:
    with pytest.raises(ModelListResponseError, match=message):
        await list_standard_models(atlascloud_provider, payload)


@pytest.mark.asyncio
async def test_model_catalog_uses_documented_url_and_bearer_auth() -> None:
    provider = profiled_provider(
        "atlascloud",
        make_provider_config(
            api_key="wire-atlascloud-key", base_url=ATLASCLOUD_DEFAULT_BASE
        ),
    )
    response = httpx2.Response(200, json={"data": [{"id": _MODEL}]})

    model_infos = await list_models_with_responses(provider, response)

    assert model_infos == frozenset({ProviderModelInfo(_MODEL)})
    assert str(response.request.url) == "https://api.atlascloud.ai/v1/models"
    assert response.request.headers["authorization"] == "Bearer wire-atlascloud-key"
