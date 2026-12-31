"""Tests for the bf16.ai OpenAI-chat profile and model catalog."""

from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx2
import pytest
import pytest_asyncio
from openai import AsyncOpenAI

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.reasoning import (
    prepare_fallback_request,
    resolve_chat_reasoning_policy,
)
from free_claude_code.config.provider_catalog import BF16_DEFAULT_BASE
from free_claude_code.config.reasoning import ReasoningPreference
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import (
    ReasoningCapability,
    ReasoningEffort,
    ReasoningPolicy,
)
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import (
    OPENAI_CHAT_PROFILES,
    OpenAIChatBehavior,
    OpenAIChatProvider,
)
from tests.provider_calls import provider_call
from tests.providers.gemini_support import chat_response, gemini_request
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

_MODEL = "deepseek/deepseek-v4.1-flash-uncensored-fast"


@pytest_asyncio.fixture
async def bf16_provider() -> AsyncIterator[OpenAIChatProvider]:
    provider = profiled_provider(
        "bf16",
        make_provider_config(api_key="test-bf16-key", base_url=BF16_DEFAULT_BASE),
        admission=immediate_admission(provider_name="bf16", max_attempts=1),
    )
    try:
        yield provider
    finally:
        await provider.cleanup()


@asynccontextmanager
async def _wire_provider(
    handler: Callable[[httpx2.Request], httpx2.Response],
) -> AsyncGenerator[OpenAIChatProvider]:
    async with AsyncOpenAI(
        api_key="wire-bf16-key",
        base_url=BF16_DEFAULT_BASE,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    ) as client:
        yield OpenAIChatProvider(
            make_provider_config(api_key="wire-bf16-key", base_url=BF16_DEFAULT_BASE),
            profile=OPENAI_CHAT_PROFILES["bf16"],
            admission=immediate_admission(provider_name="bf16", max_attempts=1),
            client=client,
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
    bf16_provider: OpenAIChatProvider,
) -> None:
    behavior = OpenAIChatBehavior(bf16_provider.profile)
    assert isinstance(bf16_provider, OpenAIChatProvider)
    assert bf16_provider.profile.provider_name == "BF16"
    assert bf16_provider.profile.request_policy.default_max_tokens is None
    assert bf16_provider.profile.reasoning.off_field is None
    assert behavior.reasoning_off_fields_for(_MODEL) == (("reasoning_effort",),)
    assert behavior.reasoning_off_fields_for("qwen/qwen4-35b-a3b-uncensored") == (
        ("reasoning_effort",),
    )
    assert behavior.reasoning_off_fields_for("zai-org/glm-5.3-uncensored") == ()
    assert (
        behavior.reasoning_off_fields_for("moonshotai/kimi-k3.1-pro-uncensored") == ()
    )
    assert behavior.reasoning_off_fields_for("bf16/auto") == ()
    assert_chat_client(
        bf16_provider, api_key="test-bf16-key", base_url=BF16_DEFAULT_BASE
    )


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    [
        (REASONING_DEFAULT, None),
        (REASONING_OFF, "none"),
        (ReasoningPolicy.prefer_off(), "none"),
        (REASONING_ON, "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MINIMAL), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.LOW), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MEDIUM), "medium"),
        (ReasoningPolicy.on(effort=ReasoningEffort.HIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.XHIGH), "xhigh"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MAX), "max"),
    ],
)
def test_reasoning_effort_mapping_and_omitted_default_max_tokens(
    bf16_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: str | None,
) -> None:
    body = messages_chat_body(bf16_provider, _request(), reasoning=reasoning)

    assert body.get("reasoning_effort") == expected
    assert "max_tokens" not in body
    assert body["model"] == _MODEL
    assert (
        object_payload(object_payload(array_payload(body["tools"])[0])["function"])[
            "name"
        ]
        == "read_file"
    )
    assert "thinking" not in body
    assert "extra_body" not in body


@pytest.mark.parametrize(
    ("model", "expected_off"),
    [
        ("deepseek/deepseek-v4.1-flash-uncensored", "none"),
        ("deepseek/deepseek-v4.1-flash-uncensored-fast", "none"),
        ("deepseek/deepseek-v4.1-flash-1214-uncensored", "none"),
        ("qwen/qwen4-35b-a3b-uncensored", "none"),
        ("zai-org/glm-5.3-uncensored", None),
        ("zai-org/glm-5.3-flash-uncensored", None),
        ("zai-org/glm-5.4-uncensored", None),
        ("moonshotai/kimi-k3.1-pro-uncensored", None),
        ("bf16/auto", None),
        ("bf16/auto:fast", None),
    ],
)
@pytest.mark.parametrize(
    "policy",
    [REASONING_OFF, ReasoningPolicy.prefer_off()],
    ids=["off", "prefer_off"],
)
def test_disables_reasoning_only_for_models_supporting_none(
    bf16_provider: OpenAIChatProvider,
    model: str,
    expected_off: str | None,
    policy: ReasoningPolicy,
) -> None:
    off_body = messages_chat_body(
        bf16_provider, _request(model=model), reasoning=policy
    )
    xhigh_body = messages_chat_body(
        bf16_provider,
        _request(model=model),
        reasoning=ReasoningPolicy.on(effort=ReasoningEffort.XHIGH),
    )

    assert off_body.get("reasoning_effort") == expected_off
    assert xhigh_body.get("reasoning_effort") == "xhigh"


@pytest.mark.asyncio
async def test_preserves_explicit_max_tokens_and_handles_prefer_off_limits_by_model(
    bf16_provider: OpenAIChatProvider,
) -> None:
    explicit = messages_chat_body(
        bf16_provider, _request(max_tokens=2048), reasoning=REASONING_ON
    )
    deepseek_unknown = messages_chat_body(
        bf16_provider,
        _request(max_tokens=64),
        reasoning=ReasoningPolicy.prefer_off(),
    )
    glm_unknown = messages_chat_body(
        bf16_provider,
        _request(model="zai-org/glm-5.3-uncensored", max_tokens=64),
        reasoning=ReasoningPolicy.prefer_off(),
    )

    assert explicit["max_tokens"] == 2048
    assert deepseek_unknown.get("reasoning_effort") == "none"
    assert "max_tokens" not in deepseek_unknown
    assert "reasoning_effort" not in glm_unknown
    assert "max_tokens" not in glm_unknown

    live_payload: JsonObject = {
        "object": "list",
        "data": [
            {
                "id": "bf16/auto",
                "object": "model",
                "owned_by": "bf16",
                "context_length": 1048576,
                "max_output_tokens": 131072,
                "supports_reasoning": True,
                "supports_tools": True,
                "supports_vision": True,
                "bf16": {"family": "router"},
            },
            {
                "id": "deepseek/deepseek-v4.1-flash-uncensored",
                "object": "model",
                "owned_by": "bf16",
                "context_length": 1048576,
                "max_output_tokens": 131072,
                "supports_reasoning": True,
                "supports_tools": True,
                "supports_vision": True,
                "bf16": {"family": "deepseek"},
            },
            {
                "id": _MODEL,
                "object": "model",
                "owned_by": "bf16",
                "context_length": 1048576,
                "max_output_tokens": 131072,
                "supports_reasoning": True,
                "supports_tools": True,
                "supports_vision": True,
                "bf16": {"family": "deepseek"},
            },
            {
                "id": "qwen/qwen4-35b-a3b-uncensored",
                "object": "model",
                "owned_by": "bf16",
                "context_length": 1048576,
                "max_output_tokens": 131072,
                "supports_reasoning": True,
                "supports_tools": True,
                "supports_vision": True,
                "bf16": {"family": "qwen"},
            },
            {
                "id": "zai-org/glm-5.3-uncensored",
                "object": "model",
                "owned_by": "bf16",
                "context_length": 1048576,
                "max_output_tokens": 131072,
                "supports_reasoning": True,
                "supports_tools": True,
                "supports_vision": False,
                "bf16": {"family": "glm"},
            },
            {
                "id": "moonshotai/kimi-k3.1-pro-uncensored",
                "object": "model",
                "owned_by": "bf16",
                "context_length": 1048576,
                "max_output_tokens": 131072,
                "supports_reasoning": True,
                "supports_tools": True,
                "supports_vision": True,
                "bf16": {"family": "kimi"},
            },
            {
                "id": "test/non-reasoning-vision",
                "object": "model",
                "owned_by": "bf16",
                "context_length": 1048576,
                "max_output_tokens": 131072,
                "supports_reasoning": False,
                "supports_tools": True,
                "supports_vision": True,
            },
        ],
    }
    captured: dict[str, JsonObject] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/models"):
            return httpx2.Response(200, json=live_payload)
        body = decode_object(request.content)
        model = body["model"]
        assert isinstance(model, str)
        captured[model] = body
        return chat_response([{"content": "ok"}])

    async with _wire_provider(handler) as provider:
        infos = {info.model_id: info for info in await provider.list_model_infos()}
        for model in (
            "deepseek/deepseek-v4.1-flash-uncensored",
            _MODEL,
            "qwen/qwen4-35b-a3b-uncensored",
            "zai-org/glm-5.3-uncensored",
            "moonshotai/kimi-k3.1-pro-uncensored",
            "bf16/auto",
            "test/non-reasoning-vision",
        ):
            call = provider_call(
                model,
                reasoning=ReasoningPolicy.prefer_off(),
                model_info=infos[model],
            )
            _ = [
                frame
                async for event in provider.stream_messages(
                    _request(model=model, max_tokens=64), call
                )
                for frame in event.frames
            ]

    for model in (
        "deepseek/deepseek-v4.1-flash-uncensored",
        _MODEL,
        "qwen/qwen4-35b-a3b-uncensored",
    ):
        assert captured[model].get("reasoning_effort") == "none"
        assert captured[model].get("max_tokens") == 64

    for model in (
        "zai-org/glm-5.3-uncensored",
        "moonshotai/kimi-k3.1-pro-uncensored",
        "bf16/auto",
    ):
        assert "reasoning_effort" not in captured[model]
        assert "max_tokens" not in captured[model]

    assert "reasoning_effort" not in captured["test/non-reasoning-vision"]
    assert captured["test/non-reasoning-vision"].get("max_tokens") == 64


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "expected_effort"),
    [
        ("deepseek/deepseek-v4.1-flash-uncensored", "none"),
        ("qwen/qwen4-35b-a3b-uncensored", "none"),
        ("zai-org/glm-5.3-uncensored", None),
        ("moonshotai/kimi-k3.1-pro-uncensored", None),
    ],
)
async def test_off_reasoning_is_model_aware_across_chat_gemini_and_responses(
    model: str,
    expected_effort: str | None,
) -> None:
    captured: list[JsonObject] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(decode_object(request.content))
        return chat_response([{"content": "ok"}])

    chat_high_req = ChatRequest.model_validate(
        {
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "high",
            "stream": True,
        }
    )
    chat_off_req = prepare_fallback_request(
        chat_high_req, model=model, preference=ReasoningPreference.OFF
    )
    chat_none_req = ChatRequest.model_validate(
        {
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            "stream": True,
        }
    )
    chat_client_none_req = prepare_fallback_request(
        chat_none_req, model=model, preference=ReasoningPreference.CLIENT
    )
    gem_req = gemini_request(model=model)
    resp_req = OpenAIResponsesRequest.model_validate(
        {"model": model, "input": "hi", "stream": True}
    )
    off_call = provider_call(model, reasoning=REASONING_OFF)
    client_none_call = provider_call(
        model,
        reasoning=resolve_chat_reasoning_policy(
            chat_client_none_req, ReasoningPreference.CLIENT
        ),
    )

    async with _wire_provider(handler) as provider:
        for stream in (
            provider.stream_chat(chat_off_req, off_call),
            provider.stream_chat(chat_client_none_req, client_none_call),
            provider.stream_gemini(gem_req, off_call),
            provider.stream_responses(resp_req, off_call),
        ):
            _ = [frame async for event in stream for frame in event.frames]

    assert [body.get("reasoning_effort") for body in captured] == [
        expected_effort,
        "none",
        expected_effort,
        expected_effort,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("generation_config", "expected_max_tokens"),
    [
        ({}, None),
        ({"maxOutputTokens": 1024}, 1024),
    ],
)
async def test_gemini_request_omits_default_max_tokens_and_preserves_explicit_limit(
    generation_config: JsonObject,
    expected_max_tokens: int | None,
) -> None:
    captured: list[JsonObject] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(decode_object(request.content))
        return chat_response([{"content": "ok"}])

    req = gemini_request(model=_MODEL, generationConfig=generation_config)
    async with _wire_provider(handler) as provider:
        _ = [
            frame
            async for event in provider.stream_gemini(req, provider_call(_MODEL))
            for frame in event.frames
        ]

    assert len(captured) == 1
    assert captured[0].get("max_tokens") == expected_max_tokens


def test_replays_reasoning_content_with_tool_history(
    bf16_provider: OpenAIChatProvider,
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

    body = messages_chat_body(bf16_provider, request)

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
        bf16_provider.profile.native_reasoning_delta(
            SimpleNamespace(reasoning_content="next thought")
        )[1]
        == "next thought"
    )


@pytest.mark.asyncio
async def test_lists_catalog_metadata_for_text_vision_and_router_models(
    bf16_provider: OpenAIChatProvider,
) -> None:
    models = await list_standard_models(
        bf16_provider,
        {
            "data": [
                {
                    "id": "bf16/auto",
                    "context_length": 1048576,
                    "max_output_tokens": 131072,
                    "supports_reasoning": True,
                    "supports_vision": True,
                },
                {
                    "id": _MODEL,
                    "context_length": 1048576,
                    "max_output_tokens": 131072,
                    "supports_reasoning": True,
                    "supports_vision": True,
                },
                {
                    "id": "qwen/qwen4-35b-a3b-uncensored",
                    "context_length": 1048576,
                    "max_output_tokens": 131072,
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
                    "id": "moonshotai/kimi-k3.1-pro-uncensored",
                    "context_length": 1048576,
                    "max_output_tokens": 131072,
                    "supports_reasoning": True,
                    "supports_vision": True,
                },
                {
                    "id": "test/non-reasoning-vision",
                    "context_length": 1048576,
                    "max_output_tokens": 131072,
                    "supports_reasoning": False,
                    "supports_vision": True,
                },
                {
                    "id": "deepseek/non-reasoning-model",
                    "context_length": 1048576,
                    "max_output_tokens": 131072,
                    "supports_reasoning": False,
                    "supports_vision": False,
                },
            ]
        },
    )
    infos = {info.model_id: info for info in models}

    assert infos["bf16/auto"] == ProviderModelInfo(
        "bf16/auto",
        supports_thinking=True,
        reasoning_capability=ReasoningCapability.UNKNOWN,
        input_modalities=frozenset({ModelInputModality.TEXT, ModelInputModality.IMAGE}),
        context_window_tokens=1048576,
        max_output_tokens=131072,
    )
    assert infos[_MODEL] == ProviderModelInfo(
        _MODEL,
        supports_thinking=True,
        reasoning_capability=ReasoningCapability.OPTIONAL,
        input_modalities=frozenset({ModelInputModality.TEXT, ModelInputModality.IMAGE}),
        context_window_tokens=1048576,
        max_output_tokens=131072,
    )
    assert infos["qwen/qwen4-35b-a3b-uncensored"] == ProviderModelInfo(
        "qwen/qwen4-35b-a3b-uncensored",
        supports_thinking=True,
        reasoning_capability=ReasoningCapability.OPTIONAL,
        input_modalities=frozenset({ModelInputModality.TEXT, ModelInputModality.IMAGE}),
        context_window_tokens=1048576,
        max_output_tokens=131072,
    )
    assert infos["zai-org/glm-5.3-uncensored"] == ProviderModelInfo(
        "zai-org/glm-5.3-uncensored",
        supports_thinking=True,
        reasoning_capability=ReasoningCapability.UNKNOWN,
        input_modalities=frozenset({ModelInputModality.TEXT}),
        context_window_tokens=1048576,
        max_output_tokens=131072,
    )
    assert infos["moonshotai/kimi-k3.1-pro-uncensored"] == ProviderModelInfo(
        "moonshotai/kimi-k3.1-pro-uncensored",
        supports_thinking=True,
        reasoning_capability=ReasoningCapability.UNKNOWN,
        input_modalities=frozenset({ModelInputModality.TEXT, ModelInputModality.IMAGE}),
        context_window_tokens=1048576,
        max_output_tokens=131072,
    )
    assert infos["test/non-reasoning-vision"] == ProviderModelInfo(
        "test/non-reasoning-vision",
        supports_thinking=False,
        reasoning_capability=ReasoningCapability.NONE,
        input_modalities=frozenset({ModelInputModality.TEXT, ModelInputModality.IMAGE}),
        context_window_tokens=1048576,
        max_output_tokens=131072,
    )
    assert infos["deepseek/non-reasoning-model"] == ProviderModelInfo(
        "deepseek/non-reasoning-model",
        supports_thinking=False,
        reasoning_capability=ReasoningCapability.NONE,
        input_modalities=frozenset({ModelInputModality.TEXT}),
        context_window_tokens=1048576,
        max_output_tokens=131072,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"models": []}, "expected top-level data array"),
        ({"data": [{"id": _MODEL}, {}]}, "include id"),
        ({"data": []}, "did not include any model ids"),
    ],
)
async def test_rejects_malformed_or_empty_catalog_atomically(
    bf16_provider: OpenAIChatProvider,
    payload: JsonObject,
    message: str,
) -> None:
    with pytest.raises(ModelListResponseError, match=message):
        await list_standard_models(bf16_provider, payload)


@pytest.mark.asyncio
async def test_model_catalog_uses_documented_url_and_bearer_auth() -> None:
    provider = profiled_provider(
        "bf16",
        make_provider_config(api_key="wire-bf16-key", base_url=BF16_DEFAULT_BASE),
    )
    response = httpx2.Response(
        200,
        json={
            "data": [
                {
                    "id": _MODEL,
                    "context_length": 1048576,
                    "max_output_tokens": 131072,
                    "supports_reasoning": True,
                    "supports_vision": True,
                }
            ]
        },
    )

    infos = await list_models_with_responses(provider, response)

    assert len(infos) == 1
    assert str(response.request.url) == "https://api.bf16.ai/v1/models"
    assert response.request.headers["authorization"] == "Bearer wire-bf16-key"
