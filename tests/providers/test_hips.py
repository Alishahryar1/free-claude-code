"""Tests for the HIPS OpenAI-chat provider profile."""

from types import SimpleNamespace
from unittest.mock import patch

import httpx2
import pytest

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.provider_catalog import HIPS_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.core.reasoning import (
    DEFAULT_REASONING_POLICY,
    ReasoningEffort,
    ReasoningPolicy,
)
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.provider_calls import provider_call
from tests.providers.chat_support import chat_success
from tests.providers.support import (
    assert_chat_client,
    immediate_admission,
    list_standard_models,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
)
from tests.wire_payload import decode_object

_MODEL = "deepseek-v4.1-flash"


@pytest.fixture
def hips_provider() -> OpenAIChatProvider:
    return profiled_provider(
        "hips",
        make_provider_config(api_key="test-hips-key", base_url=HIPS_DEFAULT_BASE),
        admission=immediate_admission(provider_name="hips"),
    )


def _request() -> MessagesRequest:
    return MessagesRequest.model_validate(
        {"model": _MODEL, "messages": [{"role": "user", "content": "Hello."}]}
    )


def test_constructs_standard_openai_chat_provider(
    hips_provider: OpenAIChatProvider,
) -> None:
    assert isinstance(hips_provider, OpenAIChatProvider)
    assert hips_provider.profile.provider_name == "HIPS"
    assert_chat_client(
        hips_provider, api_key="test-hips-key", base_url=HIPS_DEFAULT_BASE
    )


def test_leaves_the_output_cap_to_the_model(
    hips_provider: OpenAIChatProvider,
) -> None:
    body = messages_chat_body(hips_provider, _request())

    assert "max_tokens" not in body
    assert "reasoning_effort" not in body
    assert "extra_body" not in body


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    (
        (ReasoningPolicy.off(), {"enabled": False}),
        (ReasoningPolicy.on(), {"enabled": True}),
        (ReasoningPolicy.on(effort=ReasoningEffort.MINIMAL), {"effort": "minimal"}),
        (ReasoningPolicy.on(effort=ReasoningEffort.XHIGH), {"effort": "xhigh"}),
        (ReasoningPolicy.on(effort=ReasoningEffort.MAX), {"effort": "max"}),
    ),
)
def test_sends_the_reasoning_object(
    hips_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    expected: JsonObject,
) -> None:
    body = messages_chat_body(hips_provider, _request(), reasoning=reasoning)

    assert body["extra_body"] == {"reasoning": expected}


def test_sends_the_clients_thinking_budget(
    hips_provider: OpenAIChatProvider,
) -> None:
    request = MessagesRequest.model_validate(
        {
            "model": _MODEL,
            "messages": [{"role": "user", "content": "Hello."}],
            "thinking": {"type": "enabled", "budget_tokens": 31999},
        }
    )

    body = messages_chat_body(hips_provider, request)

    assert body["extra_body"] == {"reasoning": {"max_tokens": 31999}}


@pytest.mark.parametrize(
    ("reasoning", "client", "sent"),
    (
        # A setting of ours replaces the client's own controls.
        (
            ReasoningPolicy.off(),
            {"thinking": {"type": "enabled"}, "reasoning_effort": "high"},
            {"reasoning": {"enabled": False}},
        ),
        (
            ReasoningPolicy.on(effort=ReasoningEffort.HIGH),
            {"thinking": {"type": "disabled"}, "reasoning_effort": "low"},
            {"reasoning": {"effort": "high"}},
        ),
        # With no setting of ours, the client's fields arrive as written.
        (
            DEFAULT_REASONING_POLICY,
            {"thinking": {"type": "disabled"}},
            {"thinking": {"type": "disabled"}},
        ),
        (
            # The client's own "none" stays, without a field that contradicts it.
            ReasoningPolicy.off(),
            {"thinking": {"type": "enabled"}, "reasoning_effort": "none"},
            {"reasoning_effort": "none", "reasoning": {"enabled": False}},
        ),
        (
            # The policy that a client's own effort resolves to.
            ReasoningPolicy(effort=ReasoningEffort.HIGH),
            {"thinking": {"type": "disabled"}, "reasoning_effort": "high"},
            {
                "thinking": {"type": "disabled"},
                "reasoning_effort": "high",
                "reasoning": {"effort": "high"},
            },
        ),
    ),
)
@pytest.mark.asyncio
async def test_chat_reasoning_setting_replaces_the_clients_controls(
    hips_provider: OpenAIChatProvider,
    reasoning: ReasoningPolicy,
    client: JsonObject,
    sent: JsonObject,
) -> None:
    request = ChatRequest.model_validate(
        {
            "model": _MODEL,
            "messages": [{"role": "user", "content": "Hello."}],
            **client,
        }
    )
    bodies: list[JsonObject] = []

    def reply(wire: httpx2.Request) -> httpx2.Response:
        bodies.append(decode_object(wire.content))
        return chat_success()

    transport = httpx2.MockTransport(reply)
    with patch.object(
        httpx2.AsyncHTTPTransport,
        "handle_async_request",
        transport.handle_async_request,
    ):
        async for _ in hips_provider.stream_chat(
            request, provider_call(_MODEL, reasoning=reasoning)
        ):
            pass
    await hips_provider.cleanup()

    (body,) = bodies
    controls = ("thinking", "reasoning", "reasoning_effort")
    assert {name: body[name] for name in controls if name in body} == sent


@pytest.mark.parametrize("field", ("reasoning", "reasoning_content"))
def test_reads_streamed_reasoning_from_either_field(
    hips_provider: OpenAIChatProvider, field: str
) -> None:
    delta = SimpleNamespace(**{field: "Thinking."})

    assert hips_provider.profile.native_reasoning_delta(delta) == (field, "Thinking.")


@pytest.mark.asyncio
async def test_model_catalog_keeps_chat_models_and_their_limits(
    hips_provider: OpenAIChatProvider,
) -> None:
    payload: JsonObject = {
        "data": [
            {
                "id": _MODEL,
                "hips": {
                    "task": "chat",
                    "context_length": 1048576,
                    "max_output_tokens": 393216,
                },
            },
            {
                "id": "embedding-model",
                "hips": {
                    "task": "embedding",
                    "context_length": 8192,
                    "max_output_tokens": None,
                },
            },
        ]
    }

    assert await list_standard_models(hips_provider, payload) == frozenset(
        {
            ProviderModelInfo(
                _MODEL,
                context_window_tokens=1048576,
                max_output_tokens=393216,
            )
        }
    )


def _entry(model_id: str, **hips: JsonValue) -> JsonObject:
    return {"id": model_id, "hips": {"task": "chat", **hips}}


def _features(*certified: str, community: tuple[str, ...] = ()) -> JsonObject:
    return {"certified": list(certified), "community": list(community)}


@pytest.mark.asyncio
async def test_model_catalog_lists_only_models_a_coding_agent_can_call(
    hips_provider: OpenAIChatProvider,
) -> None:
    payload: JsonObject = {
        "data": [
            _entry(
                "in-one-pool",
                features=_features("streaming", community=("tools", "reasoning")),
                modality={"input": ["text", "image"], "output": ["text"]},
            ),
            _entry(
                "in-no-pool",
                features={},
                now={"features": ["tools"]},
                modality={"input": ["text"], "output": ["text"]},
            ),
            _entry("no-tools", features=_features("streaming", "reasoning")),
            _entry("served-nowhere", features={}),
            _entry("not-allowed", features=_features("tools"), allowed=False),
            _entry("dep_loading", deployment={"state": "loading"}),
            _entry("dep_stopped", deployment={"state": "stopped"}),
            _entry("dep_unpriced", deployment={"state": "tariff_pending"}),
        ]
    }

    assert await list_standard_models(hips_provider, payload) == frozenset(
        {
            ProviderModelInfo(
                "in-one-pool",
                supports_thinking=True,
                input_modalities=frozenset(
                    {ModelInputModality.TEXT, ModelInputModality.IMAGE}
                ),
            ),
            ProviderModelInfo(
                "in-no-pool",
                supports_thinking=False,
                input_modalities=frozenset({ModelInputModality.TEXT}),
            ),
            ProviderModelInfo("dep_loading"),
        }
    )


@pytest.mark.asyncio
async def test_model_catalog_is_empty_for_a_key_that_may_call_none(
    hips_provider: OpenAIChatProvider,
) -> None:
    payload: JsonObject = {
        "data": [
            _entry("not-allowed", features=_features("tools"), allowed=False),
            _entry("dep_stopped", deployment={"state": "stopped"}),
        ]
    }

    assert await list_standard_models(hips_provider, payload) == frozenset()
