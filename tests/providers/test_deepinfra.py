"""Tests for the DeepInfra OpenAI-chat profile and model catalog."""

from functools import partial
from types import SimpleNamespace

import httpx2
import pytest

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import DEEPINFRA_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.reasoning import (
    ReasoningCapability,
    ReasoningEffort,
    ReasoningPolicy,
)
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.request_factory import minimal_messages_request
from tests.providers.support import (
    REASONING_OFF,
    REASONING_ON,
    assert_chat_client,
    immediate_admission,
    list_models_with_responses,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
)
from tests.wire_payload import array_payload, object_payload

_CATALOG_URL = "https://api.deepinfra.com/models/list"
_MODEL = "deepseek-ai/DeepSeek-V4-Flash"


_request = partial(minimal_messages_request, _MODEL)


def _catalog_model(
    model_name: str = "model",
    *,
    reported_type: str | int = "text-generation",
    deprecated: int | None = None,
    tags: JsonValue = (),
) -> JsonObject:
    return {
        "model_name": model_name,
        "reported_type": reported_type,
        "deprecated": deprecated,
        "tags": tags,
    }


@pytest.fixture
def deepinfra_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "deepinfra",
        make_provider_config(
            api_key="test-deepinfra-key",
            base_url=DEEPINFRA_DEFAULT_BASE,
        ),
        admission=immediate_admission(provider_name="deepinfra"),
    )


def test_init_uses_openai_chat_provider(
    deepinfra_provider: OpenAIChatProvider,
) -> None:
    assert_chat_client(
        deepinfra_provider,
        api_key="test-deepinfra-key",
        base_url=DEEPINFRA_DEFAULT_BASE,
    )
    assert deepinfra_provider.profile.provider_name == "DEEPINFRA"


def test_build_request_body_preserves_common_chat_tools_and_images(
    deepinfra_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "deepseek-ai/DeepSeek-V4-Flash",
            "system": "Be concise.",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect this image."},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "aW1hZ2U=",
                            },
                        },
                    ],
                }
            ],
            "tools": [
                {
                    "name": "inspect_image",
                    "description": "Inspect an image",
                    "input_schema": {
                        "type": "object",
                        "properties": {"detail": {"type": "string"}},
                    },
                }
            ],
        }
    )

    body = messages_chat_body(deepinfra_provider, request)

    assert body["model"] == "deepseek-ai/DeepSeek-V4-Flash"
    assert body["max_tokens"] == ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
    assert array_payload(body["messages"])[0] == {
        "role": "system",
        "content": "Be concise.",
    }
    assert object_payload(array_payload(body["messages"])[1])["content"] == [
        {"type": "text", "text": "Inspect this image."},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,aW1hZ2U="},
        },
    ]
    assert (
        object_payload(object_payload(array_payload(body["tools"])[0])["function"])[
            "name"
        ]
        == "inspect_image"
    )


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    [
        (REASONING_OFF, "none"),
        (REASONING_ON, "high"),
        *[
            (ReasoningPolicy.on(effort=effort), effort.value)
            for effort in ReasoningEffort
        ],
    ],
)
def test_build_request_body_encodes_documented_reasoning_effort(
    deepinfra_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: str,
) -> None:
    request = _request()

    body = messages_chat_body(deepinfra_provider, request, reasoning=reasoning)

    assert body["extra_body"] == {"reasoning_effort": expected}


def test_build_request_body_preserves_extra_body_without_reasoning_override(
    deepinfra_provider: OpenAIChatProvider,
) -> None:
    request = _request(extra_body={"service_tier": "priority"})

    body = messages_chat_body(deepinfra_provider, request, reasoning=REASONING_ON)

    assert body["extra_body"] == {
        "service_tier": "priority",
        "reasoning_effort": "high",
    }


@pytest.mark.parametrize("field", ["reasoning", "reasoning_effort"])
def test_build_request_body_rejects_caller_reasoning_override(
    deepinfra_provider: OpenAIChatProvider,
    field: str,
) -> None:
    request = _request(extra_body={field: "caller-owned"})

    with pytest.raises(InvalidRequestError, match="must not override reasoning"):
        _ = messages_chat_body(deepinfra_provider, request, reasoning=REASONING_ON)


def test_build_request_body_replays_documented_reasoning_content(
    deepinfra_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "deepseek-ai/DeepSeek-V4-Flash",
            "messages": [
                {"role": "user", "content": "Solve it."},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Work through it."},
                        {"type": "text", "text": "The answer is 42."},
                    ],
                },
                {"role": "user", "content": "Continue."},
            ],
        }
    )

    body = messages_chat_body(deepinfra_provider, request)

    assert array_payload(body["messages"])[1] == {
        "role": "assistant",
        "content": "The answer is 42.",
        "reasoning_content": "Work through it.",
    }
    assert (
        deepinfra_provider.profile.native_reasoning_delta(
            SimpleNamespace(reasoning_content="next thought")
        )[1]
        == "next thought"
    )


@pytest.mark.asyncio
async def test_lists_only_active_text_models_with_thinking_metadata(
    deepinfra_provider: OpenAIChatProvider,
) -> None:
    response = httpx2.Response(
        200,
        json=[
            _catalog_model("reasoning-model", tags=("openai", "reasoning", "tools")),
            _catalog_model("plain-model", tags=("openai", "non-reasoning", "tools")),
            _catalog_model("hybrid-model", tags=("reasoning", "non-reasoning")),
            _catalog_model("unknown-model", tags=("openai",)),
            _catalog_model(
                "deprecated-model",
                deprecated=1_700_000_000,
                tags=("reasoning",),
            ),
            _catalog_model("image-model", reported_type="text-to-image"),
        ],
    )

    model_infos = await list_models_with_responses(deepinfra_provider, response)

    assert model_infos == frozenset(
        {
            ProviderModelInfo("reasoning-model", supports_thinking=True),
            ProviderModelInfo(
                "plain-model",
                supports_thinking=False,
                reasoning_capability=ReasoningCapability.NONE,
            ),
            ProviderModelInfo("hybrid-model", supports_thinking=True),
            ProviderModelInfo("unknown-model"),
        }
    )
    assert str(response.request.url) == _CATALOG_URL


@pytest.mark.asyncio
async def test_model_catalog_uses_absolute_public_url() -> None:
    provider = profiled_provider(
        "deepinfra",
        make_provider_config(
            api_key="wire-deepinfra-key", base_url=DEEPINFRA_DEFAULT_BASE
        ),
    )
    response = httpx2.Response(
        200,
        json=[_catalog_model(_MODEL, tags=("reasoning", "tools"))],
    )

    model_infos = await list_models_with_responses(provider, response)

    assert model_infos == frozenset(
        {
            ProviderModelInfo(
                "deepseek-ai/DeepSeek-V4-Flash",
                supports_thinking=True,
            )
        }
    )
    assert str(response.request.url) == _CATALOG_URL
    assert response.request.headers["authorization"] == "Bearer wire-deepinfra-key"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"data": []}, "expected root array"),
        (
            [{"reported_type": "text-generation", "deprecated": None, "tags": []}],
            "include model_name",
        ),
        (
            [{"model_name": "model", "deprecated": None, "tags": []}],
            "include reported_type as str",
        ),
        ([_catalog_model(reported_type=7)], "include reported_type as str"),
        (
            [{"model_name": "model", "reported_type": "text-generation", "tags": []}],
            "include deprecated",
        ),
        ([], "did not include any model ids"),
        (
            [_catalog_model("image", reported_type="text-to-image")],
            "did not include any model ids",
        ),
        (
            [_catalog_model("old", deprecated=1)],
            "did not include any model ids",
        ),
    ],
)
@pytest.mark.asyncio
async def test_rejects_malformed_or_unusable_catalog_atomically(
    deepinfra_provider: OpenAIChatProvider,
    payload: JsonValue,
    message: str,
) -> None:
    with pytest.raises(ModelListResponseError, match=message):
        await list_models_with_responses(
            deepinfra_provider, httpx2.Response(200, json=payload)
        )


@pytest.mark.parametrize(
    "model",
    [
        {"model_name": "model", "reported_type": "text-generation", "deprecated": None},
        _catalog_model(tags=None),
        _catalog_model(tags=[7]),
        _catalog_model(tags="reasoning"),
    ],
)
@pytest.mark.asyncio
async def test_malformed_optional_tags_leave_reasoning_unknown(
    deepinfra_provider: OpenAIChatProvider,
    model: JsonObject,
) -> None:
    assert await list_models_with_responses(
        deepinfra_provider, httpx2.Response(200, json=[model])
    ) == frozenset({ProviderModelInfo("model")})


@pytest.mark.asyncio
async def test_model_catalog_uses_shared_retry_admission(
    deepinfra_provider: OpenAIChatProvider,
) -> None:
    model_infos = await list_models_with_responses(
        deepinfra_provider,
        httpx2.Response(429, json={"error": {"message": "rate limited"}}),
        httpx2.Response(
            200, json=[_catalog_model(_MODEL, tags=("reasoning", "tools"))]
        ),
    )

    assert model_infos == frozenset(
        {
            ProviderModelInfo(
                "deepseek-ai/DeepSeek-V4-Flash",
                supports_thinking=True,
            )
        }
    )
