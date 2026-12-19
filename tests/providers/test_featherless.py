"""Tests for the Featherless AI OpenAI-chat provider profile."""

from functools import partial
from unittest.mock import patch

import httpx2
import pytest
from openai import InternalServerError

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import FEATHERLESS_DEFAULT_BASE
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.mock_calls import keyword_arguments
from tests.providers.request_factory import minimal_messages_request
from tests.providers.support import (
    REASONING_OFF,
    REASONING_ON,
    immediate_admission,
    list_models_with_responses,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
)
from tests.wire_payload import array_payload, object_payload, string_payload

_MODEL = "Qwen/Qwen3-32B"


@pytest.fixture
def featherless_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "featherless",
        make_provider_config(
            api_key="test-featherless-key",
            base_url=FEATHERLESS_DEFAULT_BASE,
        ),
        admission=immediate_admission(
            provider_name="featherless",
            max_attempts=1,
        ),
    )


_request = partial(minimal_messages_request, _MODEL)


def _catalog_model(
    model_id: str = _MODEL,
    *,
    tool_use: JsonValue = True,
    gated: JsonValue = False,
    available: JsonValue = True,
    image_input: JsonValue = False,
) -> JsonObject:
    return {
        "id": model_id,
        "features": {
            "tool_use": tool_use,
            "image_input": image_input,
        },
        "is_gated": gated,
        "available_on_current_plan": available,
    }


def _page(
    page: JsonValue,
    total_pages: JsonValue,
    models: list[JsonObject],
) -> JsonObject:
    return {
        "data": models,
        "pagination": {
            "current_page": page,
            "total_pages": total_pages,
        },
    }


def test_build_request_body_preserves_shared_chat_contract(
    featherless_provider: OpenAIChatProvider,
) -> None:
    request = _request(
        system="Be concise.",
        messages=[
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
        tools=[
            {
                "name": "inspect_image",
                "description": "Inspect an image",
                "input_schema": {
                    "type": "object",
                    "properties": {"detail": {"type": "string"}},
                },
            }
        ],
    )

    body = messages_chat_body(featherless_provider, request)

    assert body["model"] == _MODEL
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
    ("reasoning", "enabled"),
    [(REASONING_OFF, False), (REASONING_ON, True)],
)
def test_build_request_body_encodes_documented_thinking_control(
    featherless_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    enabled: bool,
) -> None:
    body = messages_chat_body(featherless_provider, _request(), reasoning=reasoning)

    assert body["extra_body"] == {"chat_template_kwargs": {"enable_thinking": enabled}}


def test_build_request_body_omits_thinking_control_for_provider_default(
    featherless_provider: OpenAIChatProvider,
) -> None:
    body = messages_chat_body(
        featherless_provider, _request(), reasoning=ReasoningPolicy.provider_default()
    )

    assert "extra_body" not in body


@pytest.mark.parametrize(
    "field",
    ["reasoning", "reasoning_effort", "thinking", "enable_thinking"],
)
def test_build_request_body_rejects_caller_reasoning_override(
    featherless_provider: OpenAIChatProvider,
    field: str,
) -> None:
    request = _request(extra_body={field: "caller-owned"})

    with pytest.raises(InvalidRequestError, match="must not override reasoning"):
        _ = messages_chat_body(featherless_provider, request, reasoning=REASONING_ON)


def test_build_request_body_replays_reasoning_and_tool_history(
    featherless_provider: OpenAIChatProvider,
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

    body = messages_chat_body(featherless_provider, request)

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


@pytest.mark.asyncio
async def test_catalog_fetches_all_pages_filters_strictly_and_deduplicates_overlap(
    featherless_provider: OpenAIChatProvider,
) -> None:
    first = httpx2.Response(
        200,
        json=_page(
            1,
            2,
            [
                _catalog_model(image_input=True),
                _catalog_model("gated", gated=True),
                _catalog_model("unavailable", available=False),
            ],
        ),
    )
    second = httpx2.Response(
        200,
        json=_page(
            2,
            2,
            [
                _catalog_model(),
                _catalog_model("plain-agent"),
                _catalog_model("no-tools", tool_use=False),
            ],
        ),
    )

    with patch("free_claude_code.providers.admission.trace_event") as trace:
        model_infos = await list_models_with_responses(
            featherless_provider, first, second
        )

    assert model_infos == frozenset(
        {
            ProviderModelInfo(
                _MODEL,
                input_modalities=frozenset(
                    {ModelInputModality.TEXT, ModelInputModality.IMAGE}
                ),
            ),
            ProviderModelInfo(
                "plain-agent",
                input_modalities=frozenset({ModelInputModality.TEXT}),
            ),
        }
    )
    for index, request in enumerate((first.request, second.request), start=1):
        assert request.url.path == "/v1/models"
        assert dict(request.url.params) == {
            "capabilities": "chat,tool-use",
            "available_on_current_plan": "true",
            "status": "active",
            "per_page": "1000",
            "page": str(index),
        }
    attempt_rows = [
        call.kwargs
        for call in trace.call_args_list
        if string_payload(keyword_arguments(call).get("event", "")).startswith(
            "provider.attempt."
        )
    ]
    assert [row["event"] for row in attempt_rows] == [
        "provider.attempt.started",
        "provider.attempt.resolved",
        "provider.attempt.started",
        "provider.attempt.resolved",
    ]
    assert {row["attempt"] for row in attempt_rows} == {1}
    assert len({row["execution_id"] for row in attempt_rows}) == 2


@pytest.mark.parametrize(
    ("model", "message"),
    [
        ({"id": _MODEL}, "features.tool_use as bool"),
        (_catalog_model(tool_use=1), "features.tool_use as bool"),
        (_catalog_model(gated="false"), "is_gated as bool"),
        (_catalog_model(available=None), "available_on_current_plan as bool"),
        (_catalog_model(""), "include id"),
    ],
)
@pytest.mark.asyncio
async def test_catalog_rejects_missing_or_wrong_typed_metadata_atomically(
    featherless_provider: OpenAIChatProvider,
    model: JsonObject,
    message: str,
) -> None:
    with pytest.raises(ModelListResponseError, match=message):
        await list_models_with_responses(
            featherless_provider, httpx2.Response(200, json=_page(1, 1, [model]))
        )


@pytest.mark.asyncio
async def test_catalog_validates_overlapping_records_before_deduplicating(
    featherless_provider: OpenAIChatProvider,
) -> None:
    with pytest.raises(ModelListResponseError, match=r"features\.tool_use as bool"):
        await list_models_with_responses(
            featherless_provider,
            httpx2.Response(200, json=_page(1, 2, [_catalog_model()])),
            httpx2.Response(200, json=_page(2, 2, [{"id": _MODEL}])),
        )


@pytest.mark.parametrize("image_input", [None, "yes", 1, []])
@pytest.mark.asyncio
async def test_catalog_degrades_invalid_optional_image_capability_to_unknown(
    featherless_provider: OpenAIChatProvider,
    image_input: JsonValue,
) -> None:
    model = _catalog_model(image_input=image_input)
    assert await list_models_with_responses(
        featherless_provider, httpx2.Response(200, json=_page(1, 1, [model]))
    ) == frozenset({ProviderModelInfo(_MODEL)})


@pytest.mark.parametrize(
    ("current_page", "total_pages", "message"),
    [
        (False, 1, "current_page to be an integer"),
        (1, True, "total_pages to be an integer"),
        (1, 0, "total_pages between 1 and 100"),
        (1, 101, "total_pages between 1 and 100"),
    ],
)
@pytest.mark.asyncio
async def test_catalog_rejects_invalid_pagination_metadata(
    featherless_provider: OpenAIChatProvider,
    current_page: JsonValue,
    total_pages: JsonValue,
    message: str,
) -> None:
    with pytest.raises(ModelListResponseError, match=message):
        await list_models_with_responses(
            featherless_provider,
            httpx2.Response(
                200, json=_page(current_page, total_pages, [_catalog_model()])
            ),
        )


@pytest.mark.parametrize(
    ("second_page", "message"),
    [
        (_page(1, 2, [_catalog_model("second")]), "current_page to be 2"),
        (_page(2, 3, [_catalog_model("second")]), "total_pages to remain 2"),
    ],
)
@pytest.mark.asyncio
async def test_catalog_rejects_inconsistent_later_page_metadata(
    featherless_provider: OpenAIChatProvider,
    second_page: JsonObject,
    message: str,
) -> None:
    with pytest.raises(ModelListResponseError, match=message):
        await list_models_with_responses(
            featherless_provider,
            httpx2.Response(200, json=_page(1, 2, [_catalog_model()])),
            httpx2.Response(200, json=second_page),
        )


@pytest.mark.asyncio
async def test_later_page_failure_cannot_return_a_partial_catalog(
    featherless_provider: OpenAIChatProvider,
) -> None:
    with pytest.raises(InternalServerError, match="page two failed"):
        await list_models_with_responses(
            featherless_provider,
            httpx2.Response(200, json=_page(1, 2, [_catalog_model()])),
            httpx2.Response(503, json={"error": {"message": "page two failed"}}),
        )


@pytest.mark.asyncio
async def test_catalog_uses_documented_url_query_and_bearer_auth() -> None:
    provider = profiled_provider(
        "featherless",
        make_provider_config(
            api_key="wire-featherless-key", base_url=FEATHERLESS_DEFAULT_BASE
        ),
    )
    first = httpx2.Response(200, json=_page(1, 2, [_catalog_model()]))
    second = httpx2.Response(200, json=_page(2, 2, [_catalog_model("second-agent")]))

    model_infos = await list_models_with_responses(provider, first, second)

    assert model_infos == frozenset(
        {
            ProviderModelInfo(
                _MODEL,
                input_modalities=frozenset({ModelInputModality.TEXT}),
            ),
            ProviderModelInfo(
                "second-agent",
                input_modalities=frozenset({ModelInputModality.TEXT}),
            ),
        }
    )
    requests = (first.request, second.request)
    assert [request.url.params["page"] for request in requests] == ["1", "2"]
    for request in requests:
        assert str(request.url.copy_remove_param("page")).startswith(
            "https://api.featherless.ai/v1/models?"
        )
        assert request.url.params["capabilities"] == "chat,tool-use"
        assert request.url.params["available_on_current_plan"] == "true"
        assert request.url.params["status"] == "active"
        assert request.url.params["per_page"] == "1000"
        assert "gated" not in request.url.params
        assert request.headers["authorization"] == "Bearer wire-featherless-key"
